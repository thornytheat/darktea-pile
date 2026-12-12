"""Public service facade for heap probe sampling, window slicing, and padded sharding."""

from __future__ import annotations

from typing import Any, Iterable

from .contracts import BatchPartition, LayerSlice, ProbeReading, SamplerError, TurnWindowSpec
from .layer_chunker import make_padding_probe, partition_into_slices, sort_canonical


class HeapSamplerService:
    """Service orchestrating dark tea pile probe intake and deterministic slicing."""

    def parse_readings(self, payloads: Iterable[dict[str, Any]]) -> list[ProbeReading]:
        readings: list[ProbeReading] = []
        for idx, raw in enumerate(payloads):
            try:
                reading = ProbeReading.from_dict(raw)
            except (KeyError, TypeError, ValueError) as exc:
                raise SamplerError(f"Malformed probe reading at index {idx}: {exc}") from exc
            if not reading.pile_id or not reading.cellar_room or not reading.probe_id:
                raise SamplerError(f"Missing identifier in probe reading at index {idx}")
            if reading.turn_cycle < 0:
                raise SamplerError(f"Negative turn_cycle at index {idx}: {reading.turn_cycle}")
            readings.append(reading)
        return readings

    def sample_partition(
        self,
        readings: Iterable[ProbeReading],
        window: TurnWindowSpec | None = None,
        microbatch_size: int = 8,
        pad_to_size: int | None = None,
        shard_count: int = 1,
        poison_pad_value: float = -9999.0,
    ) -> BatchPartition:
        return partition_into_slices(
            readings=readings,
            window=window,
            microbatch_size=microbatch_size,
            pad_to_size=pad_to_size,
            shard_count=shard_count,
            poison_pad_value=poison_pad_value,
        )

    def pad_slice(
        self, layer_slice: LayerSlice, target_slots: int, poison_value: float = -9999.0
    ) -> LayerSlice:
        if target_slots <= len(layer_slice.readings):
            return layer_slice
        extra = target_slots - len(layer_slice.readings)
        pads = tuple(
            make_padding_probe(
                cellar_room=layer_slice.cellar_room,
                pile_id=layer_slice.pile_id,
                turn_cycle=layer_slice.turn_cycle,
                slot_idx=layer_slice.padded_slots + idx,
                poison_value=poison_value,
            )
            for idx in range(extra)
        )
        return LayerSlice(
            slice_id=layer_slice.slice_id,
            cellar_room=layer_slice.cellar_room,
            pile_id=layer_slice.pile_id,
            turn_cycle=layer_slice.turn_cycle,
            shard_index=layer_slice.shard_index,
            readings=layer_slice.readings + pads,
            valid_slots=layer_slice.valid_slots,
            padded_slots=layer_slice.padded_slots + extra,
        )

    def canonical_order(self, readings: Iterable[ProbeReading]) -> list[ProbeReading]:
        return sort_canonical(readings)
