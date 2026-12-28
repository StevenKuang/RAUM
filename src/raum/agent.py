"""Public factory for the unified sensor-only estimator/R3CON acquisition method.

The factory retains its original minimal causal input declaration and method
identity. Algorithms live in the perception, planning and policy packages.
"""
from .policy.unified import build

__all__ = ['build']
