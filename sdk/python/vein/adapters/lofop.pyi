# SPDX-License-Identifier: MIT
from os import PathLike
from typing import Literal, overload, Any, Optional, Sequence, Union

from numpy import ndarray
from .pipeline import Pipeline
from ..bridge import Library, Model

class Adapter:
    @staticmethod
    @overload
    def from_lofop(model: Any, input_shape: Sequence[int], *, backend: Literal["vein"],
                   device: str = ..., lib: Optional[Library] = ...) -> Pipeline: ...
    @staticmethod
    @overload
    def from_lofop(model: Any, input_shape: Optional[Sequence[int]] = ..., *,
                   path: Optional[Union[str, PathLike]] = ..., device: str = ...,
                   lib: Optional[Library] = ..., backend: None = ..., **notes: Any) -> Model: ...

def decode_queries(logits: Any, boxes: Any, *, size: tuple[int, int], top_k: int = ...,
                   min_score: float = ..., activation: str = ..., background: Optional[int] = ...) -> ndarray: ...

def decode_instances(logits: Any, boxes: Any, *, size: tuple[int, int], masks: Any = ...,
                     keypoints: Any = ..., top_k: int = ..., min_score: float = ...,
                     activation: str = ..., background: Optional[int] = ...) -> dict[str, ndarray]: ...
