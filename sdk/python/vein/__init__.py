# SPDX-License-Identifier: MIT OR Apache-2.0
from . import hub
from .bridge import Library, Model, VeinError

__all__ = ["ExportError", "Library", "Model", "VeinError", "export_model", "hub"]


def __getattr__(name):
    # Exporting needs PyTorch; running does not, so import it only when asked for.
    if name in ("ExportError", "export_model"):
        from . import export_fx

        return getattr(export_fx, name)
    raise AttributeError(f"module 'vein' has no attribute {name!r}")
