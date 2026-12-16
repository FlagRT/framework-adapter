"""Resolve an explicit allowlist once per scope; nothing is registered globally."""
from dataclasses import dataclass
from importlib import import_module, metadata
import os

import torch
from torch import nn

_WEIGHTED = {nn.Linear: "linear", nn.Embedding: "embedding"}
_OPS = ("silu", "sigmoid", "rms_norm", *_WEIGHTED.values())


@dataclass(frozen=True)
class Stack:
    backend: str
    device: str
    chip: str
    image: str
    torch_version: str
    provider_version: str


@dataclass(frozen=True)
class Capability:
    stack: Stack
    op: str
    dtypes: tuple[torch.dtype, ...]
    ranks: tuple[int, ...]
    width: tuple[int, int]
    max_elements: int
    backward: bool = False
    autocast: bool = False
    contiguous_copy: bool = False
    blocked_widths: tuple[int, ...] = ()
    prefer_native: bool = False
    verified: bool = True

    def __post_init__(self):
        lo, hi = self.width
        flags = (self.backward, self.autocast, self.contiguous_copy, self.prefer_native, self.verified)
        if (self.op not in _OPS or not self.dtypes or
                not self.ranks or min(self.ranks) < 1 or not 0 < lo <= hi or
                self.max_elements < 1 or any(type(v) is not bool for v in flags)):
            raise ValueError("invalid capability")


@dataclass(frozen=True)
class Config:
    # Actual deployment identity supplied by the launcher, not inferred from tensor shapes.
    chip: str = ""
    image: str = ""
    rules: tuple[Capability, ...] = ()
    provider: str = "flag_gems"
    transformers_silu: bool = False
    qwen3_rms_norm: bool = False
    opt_in: tuple[str, ...] = ()

    def requested(self):
        """Only override performance preferences, never grant a capability."""
        env = os.getenv("FLAGRT_ADAPTER_OPT_IN")
        names = self.opt_in if env is None else tuple(s.strip() for s in env.split(",") if s.strip())
        if not isinstance(names, tuple) or any(op not in _OPS for op in names):
            raise ValueError("opt_in must name known operators, not a wildcard")
        return tuple(dict.fromkeys(names))


def cpu_control(*, transformers_silu=False, include_weights=False):
    """An explicit ATen dispatch control, never evidence of FlagGems support."""
    stack = Stack("cpu", "cpu", "cpu", "local", torch.__version__, torch.__version__)
    rules = tuple(Capability(stack, op, (torch.float32, torch.float64, torch.bfloat16),
                             (1, 2, 3, 4), (1, 65536), 2**28, backward=True, autocast=True)
                  for op in ("silu", "sigmoid"))
    if include_weights:
        rules += (
            Capability(stack, "linear", (torch.float32, torch.float64), (1, 2, 3, 4),
                       (1, 65536), 2**28, backward=True),
            Capability(stack, "embedding", (torch.int32, torch.int64), (1, 2, 3),
                       (1, 65536), 2**28, backward=True),
        )
    return Config("cpu", "local", rules, "aten_control", transformers_silu)


def module_types(config):
    classes = {nn.SiLU: "silu", nn.Sigmoid: "sigmoid"}
    requested = {r.op for r in config.rules}
    classes.update({cls: op for cls, op in _WEIGHTED.items() if op in requested})
    if config.transformers_silu:
        classes[import_module("transformers.activations").SiLUActivation] = "silu"
    if config.qwen3_rms_norm:
        qwen = import_module("transformers.models.qwen3.modeling_qwen3")
        classes[qwen.Qwen3RMSNorm] = "rms_norm"
    return classes


def environment(runtime):
    if runtime is None:
        return "cpu", "cpu"
    backend = runtime.current()
    return backend.name, backend.device_type


def resolve(config, backend, device, phase, enabled, ops, opt_in=()):
    """Return (implementation, capability, native reason) for each requested family."""
    def all_native(reason):
        return {op: (None, None, reason) for op in ops}

    if not enabled or not ops:
        return all_native("disabled")
    if not config.rules:
        return all_native("no_capability")
    if config.provider not in ("flag_gems", "aten_control"):
        raise ValueError("unknown provider")
    control = config.provider == "aten_control"
    if control and (backend, device) != ("cpu", "cpu"):
        return all_native("control_cpu_only")
    if not all((backend, device, config.chip, config.image)):
        return all_native("unknown_stack")
    try:
        version = torch.__version__ if control else metadata.version("flag_gems")
    except metadata.PackageNotFoundError:
        return all_native("provider_missing")
    current = Stack(backend, device, config.chip, config.image, str(torch.__version__), str(version))
    result = all_native("no_capability")
    library = None
    for op in ops:
        matches = [r for r in config.rules if r.op == op and r.stack == current]
        if not matches:
            continue
        if len(matches) != 1:
            raise ValueError(f"conflicting rules for {op}")
        rule = matches[0]
        if not rule.verified:
            result[op] = None, None, "unverified"
        elif phase == "train" and not rule.backward:
            result[op] = None, None, "no_backward"
        elif not control and op in _WEIGHTED.values():
            # No reviewed direct FlagGems module contract: mm/addmm are not Linear,
            # and the measured embedding backward failed the reference check.
            result[op] = None, None, "provider_not_adapted"
        elif rule.prefer_native and op not in opt_in:
            result[op] = None, rule, "prefer_native"
        else:
            if library is None:
                try:
                    library = torch.ops.aten if control else import_module("flag_gems")
                except (ImportError, OSError):
                    return all_native("provider_unavailable")
            fn = getattr(library, op, None)
            if not callable(fn):
                result[op] = None, None, "entry_missing"
            else:
                result[op] = fn.default if control else fn, rule, None
    return result
