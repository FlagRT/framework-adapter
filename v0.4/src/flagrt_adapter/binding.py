"""Scoped, instance-local forward binding for eager unary modules."""
from collections import Counter
from contextlib import contextmanager
import os
import threading

import torch
from torch import nn

from .rules import Config, environment, module_types, resolve


class Session:
    def __init__(self, phase, mode, enabled, provider, backend, device):
        self.info = dict(phase=phase, mode=mode, enabled=enabled, provider=provider,
                         backend=backend, device=device)
        self.modules = Counter()
        self.policy = {}
        self._local = threading.local()
        self._shards = []
        self.failed = False

    def count(self, op, route):
        # One writer per shard. Read the aggregate after joining forward workers.
        shard = getattr(self._local, "counts", None)
        if shard is None:
            self._local.counts = shard = Counter()
            self._shards.append(shard)
        shard[op, route] += 1

    def report(self):
        totals = Counter()
        for shard in self._shards:
            totals.update(shard)
        summary = Counter()
        for (_, route), n in totals.items():
            summary[route] += n
        target = summary.pop("target", 0)
        errors = summary.pop("error", 0)
        native = sum(summary.values())
        return dict(self.info, failed=self.failed, modules=dict(self.modules),
                    policy=dict(self.policy),
                    summary=dict(calls=target + native + errors, target=target, native=native,
                                 errors=errors, native_reasons=dict(summary)), ops={
            op: {"target": totals[op, "target"], "errors": totals[op, "error"],
                 "native": {r: n for (o, r), n in totals.items()
                            if o == op and r not in ("target", "error")}}
            for op in self.modules
        })


class _DenseGradient(torch.autograd.Function):
    """The Ascend provider reads dy as dense, but Q/K supply transposed strides."""
    @staticmethod
    def forward(ctx, output):
        return output

    @staticmethod
    def backward(ctx, dy):
        return dy.contiguous()


def _bind_norm(module, fn, run):
    # Only the frozen-weight, single normalized dimension Qwen3 FP32 contract.
    weight = module.weight
    if (type(weight) is not nn.Parameter or weight.ndim != 1 or weight.requires_grad
            or weight.dtype != torch.float32 or not weight.is_contiguous()
            or module.variance_epsilon != 1e-6):
        return None, "norm_parameters"
    dims, eps = tuple(weight.shape), module.variance_epsilon
    dense_grad = run.info["phase"] == "train" and run.info["provider"] == "flag_gems"

    def norm(x):
        y = fn(x, dims, weight, eps)
        return _DenseGradient.apply(y) if dense_grad and y.requires_grad else y

    return norm, None


def _bind_projection(module, op, fn):
    """ATen control only. Keep the same Parameters, including a tied table."""
    w = module.weight
    if (type(w) is not nn.Parameter or w.ndim != 2 or not w.is_contiguous()
            or w.dtype not in (torch.float32, torch.float64)):
        return None, "parameters"
    if op == "embedding":
        if module.max_norm is not None or module.sparse or module.scale_grad_by_freq:
            return None, "embedding_options"
        pad = -1 if module.padding_idx is None else module.padding_idx
        return lambda x: fn(w, x, pad, False, False), None
    bias = module.bias
    if bias is not None and (type(bias) is not nn.Parameter or bias.dtype != w.dtype
                             or bias.device != w.device or bias.shape != (w.shape[0],)):
        return None, "parameters"
    return lambda x: fn(x, w, bias), None


def _reject(x, rule, device, inference):
    if type(x) is not torch.Tensor or x.device.type != device:
        return "device_or_tensor"
    if inference and torch.is_grad_enabled():
        return "grad_enabled"
    if x.dtype not in rule.dtypes:
        return "dtype"
    if x.layout != torch.strided or x.is_nested:
        return "layout"
    if x.ndim not in rule.ranks or not 0 < x.numel() <= rule.max_elements:
        return "shape"
    width = x.shape[-1]
    if width in rule.blocked_widths:
        return "blacklist"
    if not rule.width[0] <= width <= rule.width[1]:
        return "width"
    if not rule.autocast and torch.is_autocast_enabled(device):
        return "autocast"
    if not rule.contiguous_copy and not x.is_contiguous():
        return "layout"
    return None


def _wrap(module, name, op, decision, run, audit):
    native = module.forward
    target, rule, fixed = decision
    inference = run.info["phase"] == "inference"
    device = run.info["device"]
    if getattr(module, "inplace", False):
        fixed = "inplace"
    norm_weight = None
    if op == "rms_norm" and fixed is None:
        target, fixed = _bind_norm(module, target, run)
        norm_weight = module.weight
    projection = op in ("linear", "embedding")
    if projection and fixed is None:
        target, fixed = _bind_projection(module, op, target)
        weight = module.weight
        bias = getattr(module, "bias", None)

    def call(x):
        if run.failed:
            raise RuntimeError("adapter stopped after a failed call")
        try:
            if audit is not None:
                audit.check(name, x)
            reason = fixed or _reject(x, rule, device, inference)
            if not reason and norm_weight is not None:
                if (x.dtype != norm_weight.dtype or x.device != norm_weight.device
                        or x.shape[-1] != norm_weight.shape[0] or norm_weight.requires_grad):
                    reason = "norm_parameters"
            if not reason and projection:
                if (x.device != weight.device or torch.is_autocast_enabled(device)
                        or (op == "linear" and (x.dtype != weight.dtype or x.shape[-1] != weight.shape[1]))):
                    reason = "parameters"
            if reason:
                y = native(x)
            else:
                y = target(x.contiguous() if rule.contiguous_copy else x)
                shape, dtype, grad = x.shape, x.dtype, x.requires_grad
                if projection:
                    shape = (shape + (weight.shape[1],) if op == "embedding"
                             else shape[:-1] + (weight.shape[0],))
                    dtype = weight.dtype
                    grad = grad or weight.requires_grad or (bias is not None and bias.requires_grad)
                if (not isinstance(y, torch.Tensor) or y.shape != shape
                        or y.device != x.device or y.dtype != dtype
                        or (grad and torch.is_grad_enabled() and not y.requires_grad)):
                    raise RuntimeError(f"{op} violated tensor or autograd contract")
            if audit is not None:
                audit.check(name, x, y)
            run.count(op, reason or "target")
            return y
        except Exception as exc:
            # Non-reentrant checkpoint terminates recomputation by unwinding a
            # partial forward. Always propagate it to PyTorch; it is not a retry.
            if (type(exc).__module__, type(exc).__name__) != (
                    "torch.utils.checkpoint", "_StopRecomputationError"):
                run.failed = True
                run.count(op, "error")
            raise

    # Keep the original keyword contract without signature inspection per call.
    if op == "rms_norm":
        def forward(hidden_states):
            return call(hidden_states)
    else:
        def forward(input):
            return call(input)
    return forward


@contextmanager
def attach(model, *, runtime=None, phase="train", mode="runtime",
           enabled=True, config=None, workload=None):
    """Place after device setup, before DDP; keep open through backward."""
    mode = os.getenv("FLAGRT_ADAPTER_MODE", mode)
    switch = os.getenv("FLAGRT_ADAPTER_ENABLED")
    if switch is not None:
        if switch not in ("0", "1"):
            raise ValueError("FLAGRT_ADAPTER_ENABLED must be 0 or 1")
        enabled = switch == "1"
    if mode not in ("runtime", "audit") or phase not in ("train", "inference"):
        raise ValueError("invalid mode or phase")
    if type(enabled) is not bool or (mode == "audit") != (workload is not None):
        raise ValueError("enabled must be boolean; only audit requires a workload")
    config = Config() if config is None else config
    backend, device = environment(runtime)
    run = Session(phase, mode, enabled, config.provider, backend, device)
    classes = module_types(config)
    selected = []
    for name, module in model.named_modules():
        if (isinstance(module, (nn.parallel.DistributedDataParallel, nn.DataParallel))
                or getattr(module, "_is_fsdp_managed_module", False)
                or type(module).__module__.startswith("torch.distributed.fsdp")):
            raise ValueError("attach before standard DDP; sharding is unsupported")
        op = classes.get(type(module))
        if op is not None:
            if "forward" in vars(module):
                raise RuntimeError(f"conflicting forward on {name}")
            selected.append((name, module, op))
            run.modules[op] += 1
    opt_in = config.requested()
    decisions = resolve(config, backend, device, phase, enabled, run.modules, opt_in)
    for op, (_, rule, reason) in decisions.items():
        run.policy[op] = reason or ("opt_in" if rule.prefer_native else "recommended")
    if workload is not None:
        before = workload.start(run.modules)
    installed = []
    try:
        for name, module, op in selected:
            fn = _wrap(module, name, op, decisions[op], run, workload)
            module.forward = fn
            installed.append((name, module, fn))
        yield run
        if run.failed:
            raise RuntimeError("a module error was caught inside the adapter scope")
    except BaseException:
        run.failed = True
        raise
    finally:
        conflicts = []
        for name, module, fn in reversed(installed):
            if vars(module).get("forward") is fn:
                del module.forward
            else:
                conflicts.append(name)
        if workload is not None:
            try:
                workload.finish(before)
            except BaseException:
                run.failed = True
                raise
        if conflicts:
            run.failed = True
            raise RuntimeError(f"external forward changed: {conflicts}")
