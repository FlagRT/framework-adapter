"""Optional offline-only assertions. No automatic promotion into the runtime matrix."""
from dataclasses import dataclass
import re

import torch


@dataclass(frozen=True)
class Workload:
    expected_sha256: str
    observed_sha256: str
    # Keys are qualified module paths, values are admitted (shape, dtype) pairs.
    inputs: dict[str, tuple[tuple[tuple[int, ...], torch.dtype], ...]]

    def start(self, ops):
        if (not re.fullmatch("[0-9a-f]{64}", self.expected_sha256)
                or self.observed_sha256 != self.expected_sha256 or not self.inputs):
            raise ValueError("missing or mismatched audit workload")
        return {op: torch._C._dispatch_dump_table("aten::" + op) for op in ops}

    def check(self, path, x, y=None):
        if (tuple(x.shape), x.dtype) not in self.inputs.get(path, ()):
            raise ValueError(f"audit input not admitted: {path}")
        value = x if y is None else y
        if not torch.isfinite(value.detach()).all().item():
            raise FloatingPointError(f"non-finite audit tensor: {path}")

    def finish(self, before):
        if before != self.start(before):
            raise RuntimeError("dispatcher changed during offline audit")
