"""Instance-local PyTorch routing. No kernels or device initialization on import."""
from .binding import attach
from .rules import Capability, Config, Stack, cpu_control

__all__ = ["attach", "Capability", "Config", "Stack", "cpu_control"]
