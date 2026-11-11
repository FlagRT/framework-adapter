"""Dependency-free, fail-closed admission for experimental unary adapters."""
from dataclasses import dataclass


# Observed 2026-10-16: this exact unmodified image fails SiLU compilation
# (missing shmem). Do not let a mistakenly supplied positive record override it.
# An explicitly measured repair is a different environment; qualification is still required.
KNOWN_FAILED_IMAGES = {
    ("silu", "sha256:e13a15d0d02b86e9cd7b1656df3c6b52838c258f270b6b894a91c2b074da5f15")
}


def known_compile_failure(operator, image_id, compiler_build=''):
    from .environment import V3_REPAIRED_BUILD
    return ((operator, image_id) in KNOWN_FAILED_IMAGES
            and compiler_build != V3_REPAIRED_BUILD)


@dataclass(frozen=True)
class Environment:
    chip: str
    torch: str
    backend_version: str
    gems_revision: str
    image_id: str = ""
    triton: str = ""
    compiler_build: str = ""
    # A CUDA-shaped interface alone does not identify a chip vendor. Legacy
    # seven-field records mean Ascend/NPU only, never an implicit XPU approval.
    backend: str = "ascend"
    device_type: str = "npu"

    def complete(self):
        return (all(isinstance(value, str) and value.strip()
                   and value.strip().lower() not in ("unverified", "unknown", "unavailable")
                   for value in self.__dict__.values())
                and (self.backend, self.device_type) in
                {("ascend", "npu"), ("kunlunxin", "cuda"), ("ppu", "cuda")})


@dataclass(frozen=True)
class Capability:
    """Launcher-supplied reviewed evidence, not an automatic trust certificate.

    A record covers an exact environment, operation, dtype and shape. Revoking a
    record or changing the admission revision closes it without executing a kernel.
    Never construct a passing record merely by copying the measured environment.
    """
    environment: Environment
    operator: str
    dtype: str
    shape: tuple
    stages: tuple
    evidence: str
    status: str = "unknown"
    revision: int = 1


@dataclass(frozen=True)
class InputSpec:
    device: str
    dtype: str
    shape: tuple
    contiguous: bool
    strided: bool = True
    exact_tensor: bool = True
    inplace: bool = False
    autocast: bool = False


@dataclass(frozen=True)
class OperatorPolicy:
    # Caller must measure environment identity; values are not auto-detected.
    expected: Environment
    shapes: tuple
    dtypes: tuple = ("torch.float32",)
    experimental: bool = False
    capabilities: tuple = ()
    admission_revision: int = 1
    operator: str = "silu"

    def reason(self, actual, spec):
        if not self.experimental:
            return "experimental_disabled"
        if actual != self.expected:
            return "environment_mismatch"
        if not actual.complete():
            return "environment_unverified"
        if spec.device != actual.device_type:
            return "device"
        if not spec.exact_tensor:
            return "tensor_subclass"
        if spec.inplace:
            return "inplace"
        if spec.autocast:
            return "autocast"
        if spec.dtype not in self.dtypes:
            return "dtype"
        if not spec.strided or not spec.contiguous:
            return "layout"
        if not spec.shape or any(n <= 0 for n in spec.shape):
            return "empty_or_scalar"
        if spec.shape not in self.shapes:
            return "shape"
        if known_compile_failure(self.operator, actual.image_id, actual.compiler_build):
            return "known_compile_failure"
        # Both stages must be qualified before forward: training must not discover
        # an unsupported backward after modifying state or building the graph.
        records = [c for c in self.capabilities
                   if c.environment == actual and c.operator == self.operator
                   and c.dtype == spec.dtype and c.shape == spec.shape]
        if any(c.status in ("failed", "revoked") for c in records):
            return "capability_denied"
        if not any(c.status == "passed" and c.revision == self.admission_revision
                   and isinstance(c.evidence, str) and c.evidence.strip()
                   and {"forward", "backward"}.issubset(c.stages) for c in records):
            return "capability_unverified"
        return None


SiluPolicy = OperatorPolicy
