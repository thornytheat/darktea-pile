"""Public data contracts for dark tea heap probe sampling and turn-window slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class SamplerError(ValueError):
    """Raised when heap probe intake or turn-window specification is invalid."""


@dataclass(frozen=True)
class ProbeReading:
    cellar_room: str
    pile_id: str
    turn_cycle: int
    layer_depth_cm: int
    probe_id: str
    sample_seq: int
    timestamp_s: float
    core_temp_c: float
    leaf_moisture: float
    polyphenol_pct: float
    microbial_load: float
    observed_theabrownin: float
    valid_mask: bool = True

    def canonical_key(self) -> tuple[int, str, str, int, str, int]:
        return (
            self.turn_cycle,
            self.cellar_room,
            self.pile_id,
            self.layer_depth_cm,
            self.probe_id,
            self.sample_seq,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ProbeReading:
        return cls(
            cellar_room=str(raw["cellar_room"]),
            pile_id=str(raw["pile_id"]),
            turn_cycle=int(raw["turn_cycle"]),
            layer_depth_cm=int(raw["layer_depth_cm"]),
            probe_id=str(raw["probe_id"]),
            sample_seq=int(raw["sample_seq"]),
            timestamp_s=float(raw["timestamp_s"]),
            core_temp_c=float(raw["core_temp_c"]),
            leaf_moisture=float(raw["leaf_moisture"]),
            polyphenol_pct=float(raw["polyphenol_pct"]),
            microbial_load=float(raw["microbial_load"]),
            observed_theabrownin=float(raw["observed_theabrownin"]),
            valid_mask=bool(raw.get("valid_mask", True)),
        )


@dataclass(frozen=True)
class TurnWindowSpec:
    turn_cycle: int
    start_ts: float
    end_ts: float

    def __post_init__(self) -> None:
        if self.end_ts <= self.start_ts:
            raise SamplerError(
                f"TurnWindowSpec requires end_ts > start_ts, got [{self.start_ts}, {self.end_ts})"
            )

    def contains(self, timestamp_s: float) -> bool:
        return self.start_ts <= timestamp_s < self.end_ts


@dataclass(frozen=True)
class LayerSlice:
    slice_id: str
    cellar_room: str
    pile_id: str
    turn_cycle: int
    shard_index: int
    readings: tuple[ProbeReading, ...]
    valid_slots: int
    padded_slots: int

    def active_readings(self) -> tuple[ProbeReading, ...]:
        return tuple(r for r in self.readings if r.valid_mask)


@dataclass(frozen=True)
class BatchPartition:
    slices: tuple[LayerSlice, ...]
    total_input: int
    in_window_count: int
    dropped_out_of_window: int
    padded_slot_count: int
