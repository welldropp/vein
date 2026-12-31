# SPDX-License-Identifier: MIT
from . import hub
from .bridge import Item, Library, Model, Result, VeinError, Video, load
from .data import CocoObjects, DataLoader, ImageFolder
from .train import FineTuner, Trainer, accuracy, convert, reference

__version__ = "0.1.0"
__all__ = [
    "CocoObjects", "DataLoader", "ExportError", "FineTuner", "ImageFolder", "Item", "Library", "Model", "Result",
    "Trainer", "VeinError", "Video", "accuracy", "convert", "export", "export_model", "hub", "load", "reference",
]


def __getattr__(name):
    # Exporting needs PyTorch; running and training do not, so import it only when asked for.
    if name in ("ExportError", "export", "export_model"):
        from . import export_fx

        return getattr(export_fx, name)
    raise AttributeError(f"module 'vein' has no attribute {name!r}")
