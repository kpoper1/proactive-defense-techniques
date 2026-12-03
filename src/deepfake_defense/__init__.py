"""Proactive deepfake defense: Lab-space adversarial perturbation (VS Code port).

Importing the package applies the torch.load compatibility patch first.
"""
from . import compat  # noqa: F401  (patches torch.load on import)
from . import config  # noqa: F401

__all__ = ["compat", "config"]
