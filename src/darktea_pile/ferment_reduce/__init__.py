"""Deterministic cross-shard and microbatch gradient reduction for dark tea fermentation."""

from .contracts import (
    MicroGradient,
    ReducedPileGradient,
    ShardReduceReport,
)
from .service import FermentReduceService

__all__ = [
    "FermentReduceService",
    "MicroGradient",
    "ReducedPileGradient",
    "ShardReduceReport",
]
