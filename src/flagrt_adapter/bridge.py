"""Experimental F.silu bridge: per-call admission, first-order autograd only.

Dedicated single-thread eager worker only. Temporary FlagGems registration is
process-global; the lock coordinates THIS adapter, not arbitrary other workers.
Environment identity must be measured by the launcher, not copied from a policy.
No compile/export, tensor subclasses, autocast, higher-order grad or fused ops.
No numerical admission is implied by enabling experimental=True.
"""
from collections import Counter, deque
import inspect
import threading

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from .policy import InputSpec
from .startup import TargetBlocked


_lock = threading.Lock()
_active = threading.local()
_signature = inspect.signature(F.silu)
_relu_signature = inspect.signature(F.relu)


class ElementwiseAdapter(TorchFunctionMode):
    """Unary ops share admission, registration lifetime and failure policy.

    Sigmoid/tanh backward take saved OUTPUT; SiLU takes saved INPUT.
    Supports only the explicit eager public entry points below, not all ATen calls.
    """
    def __init__(self, policies, environment, runtime, gems):
        super().__init__()
        if set(policies) - {"silu", "sigmoid", "tanh", "relu"}:
            raise ValueError("Unsupported operator")
        for name, policy in policies.items():
            if getattr(policy, "operator", None) != name:
                raise ValueError("Policy operator mismatch")
        self.policies, self.environment = dict(policies), environment
        self.runtime, self.gems = runtime, gems
        self.events = deque(maxlen=128)
        self.counts = Counter()
        self.operator_counts = Counter()
        self.entered = False
        self.failed = False
        self.owner = None

    def record(self, backend, stage, reason, operator="silu"):
        self.counts[(backend, stage, reason)] += 1
        self.operator_counts[(operator, backend, stage, reason)] += 1
        self.events.append(dict(operator=operator, backend=backend, stage=stage, reason=reason))

    def native_reason(self, reason, operator):
        if getattr(self.policies.get(operator), 'strict', False):
            self.failed = True
            raise TargetBlocked(f'{operator}: {reason}')
        self.record('native', 'forward', reason, operator)

    def check(self, backward_worker=False):
        # Accelerator autograd runs callbacks on its own engine thread. The
        # owning scope must still be alive; concurrent registrations stay locked.
        if not self.entered or (not backward_worker and threading.get_ident() != self.owner):
            raise RuntimeError("Forward and backward must remain in the owning adapter scope")
        if self.failed:
            raise RuntimeError("Adapter failed; abort this training step, do not update parameters")

    def __enter__(self):
        if self.entered or getattr(_active, "scope", False):
            raise RuntimeError("Nested/re-entered adapter is unsupported")
        if self.failed:
            raise RuntimeError("Failed adapter cannot be reused")
        result = super().__enter__()
        self.entered, self.owner = True, threading.get_ident()
        _active.scope = True
        return result

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self.failed = True
        try:
            return super().__exit__(kind, value, traceback)
        finally:
            self.entered = False
            _active.scope = False

    def target(self, stage, x, grad=None, operator="silu"):
        self.check(backward_worker=(stage == "backward"))
        if not _lock.acquire(blocking=False):
            self.failed = True
            raise RuntimeError("Concurrent registration rejected")
        # ATen ReLU's first-order derivative is threshold_backward(..., 0),
        # not a nonexistent relu_backward dispatcher entry.
        backward_op = "threshold_backward" if operator == "relu" else operator + "_backward"
        ops = (operator, backward_op)
        before = {}
        try:
            before = {op: torch._C._dispatch_dump_table("aten::" + op) for op in ops}
            self.runtime.synchronize(x.device.index)
            with self.gems.use_gems(include=list(ops)):
                if stage == "forward":
                    out = getattr(torch.ops.aten, operator).default(x)
                else:
                    args = (grad, x, 0) if operator == "relu" else (grad, x)
                    out = getattr(torch.ops.aten, backward_op).default(*args)
                self.runtime.synchronize(x.device.index)
            if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
                raise RuntimeError("Target output contract violation")
            self.record("flaggems", stage, "completed", operator)
            return out
        except BaseException:
            self.failed = True
            self.record("flaggems", stage, "error_no_retry", operator)
            raise
        finally:
            try:
                restored = all(torch._C._dispatch_dump_table("aten::" + op) == table
                               for op, table in before.items())
                if not restored:
                    self.failed = True
                    raise RuntimeError("Dispatcher not restored; terminate isolated worker")
            finally:
                _lock.release()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operator = {F.silu: "silu", F.sigmoid: "sigmoid", torch.sigmoid: "sigmoid",
                    F.tanh: "tanh", torch.tanh: "tanh", torch.Tensor.tanh: "tanh",
                    torch.Tensor.sigmoid: "sigmoid", F.relu: "relu", torch.relu: "relu",
                    torch.Tensor.relu: "relu"}.get(func)
        if operator is None:
            return func(*args, **kwargs)
        self.check()
        if operator == "silu" or func is F.relu:
            signature = _signature if operator == "silu" else _relu_signature
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            x, inplace = bound.arguments["input"], bound.arguments["inplace"]
        else:
            if len(args) == 1 and not kwargs:
                x = args[0]
            elif not args and set(kwargs) == {"input"}:
                x = kwargs["input"]
            else:
                self.native_reason("signature", operator)
                return func(*args, **kwargs)
            inplace = False
        if type(x) is not torch.Tensor:
            self.native_reason("tensor_subclass", operator)
            return func(*args, **kwargs)
        spec = InputSpec(x.device.type, str(x.dtype), tuple(x.shape), x.is_contiguous(),
                         x.layout == torch.strided, True, inplace,
                         torch.is_autocast_enabled(x.device.type))
        policy = self.policies.get(operator)
        reason = policy.reason(self.environment, spec) if policy is not None else "operator_disabled"
        if reason:
            self.native_reason(reason, operator)
            return func(*args, **kwargs)
        # This provider's ReLU uses x > 0; NaN semantics may differ from native.
        # Keep nonfinite forward inputs native (strict mode rejects instead).
        if operator == "relu" and not bool(torch.isfinite(x).all()):
            self.native_reason("nonfinite_input", operator)
            return func(*args, **kwargs)
        return _Elementwise.apply(x, self, operator)


class _Elementwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, adapter, operator):
        ctx.adapter = adapter
        ctx.operator = operator
        out = adapter.target("forward", x, operator=operator)
        ctx.save_for_backward(out if operator in ("sigmoid", "tanh") else x)
        return out

    @staticmethod
    def backward(ctx, grad):
        adapter = ctx.adapter
        adapter.check(backward_worker=True)
        if torch.is_grad_enabled():
            adapter.failed = True
            raise RuntimeError("Higher-order gradients are not supported")
        x, = ctx.saved_tensors
        # Grad layout may differ from forward; do not silently extend admission.
        if not grad.is_contiguous() or grad.dtype != x.dtype or grad.device != x.device:
            adapter.failed = True
            raise RuntimeError("Unadmitted gradient; abort step without native retry")
        if ctx.operator == "relu" and not bool(torch.isfinite(grad).all()):
            adapter.failed = True
            raise RuntimeError("Nonfinite ReLU gradient; abort step without native retry")
        return adapter.target("backward", x, grad, operator=ctx.operator), None, None


class SiluAdapter(ElementwiseAdapter):
    """Compatibility constructor for existing SiLU probes."""
    def __init__(self, policy, environment, runtime, gems):
        super().__init__({"silu": policy}, environment, runtime, gems)

    @property
    def policy(self):
        return self.policies["silu"]

    @policy.setter
    def policy(self, value):
        if getattr(value, "operator", None) != "silu":
            raise ValueError("Policy operator mismatch")
        self.policies["silu"] = value
