"""Canonical ordering, strict turn-window boundary filtering, and padded sharding kernel."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .contracts import BatchPartition, LayerSlice, ProbeReading, SamplerError, TurnWindowSpec


def make_padding_probe(
    cellar_room: str,
    pile_id: str,
    turn_cycle: int,
    slot_idx: int,
    poison_value: float = -9999.0,
) -> ProbeReading:
    """Create an explicitly masked empty-probe padding slot."""
    return ProbeReading(
        cellar_room=cellar_room,
        pile_id=pile_id,
        turn_cycle=turn_cycle,
        layer_depth_cm=999,
        probe_id=f"__pad_{slot_idx:04d}",
        sample_seq=slot_idx,
        timestamp_s=-1.0,
        core_temp_c=poison_value,
        leaf_moisture=poison_value,
        polyphenol_pct=poison_value,
        microbial_load=poison_value,
        observed_theabrownin=poison_value,
        valid_mask=False,
    )


def filter_turn_window(
    readings: Iterable[ProbeReading],
    window: TurnWindowSpec | None,
) -> tuple[list[ProbeReading], int]:
    """Filter readings using half-open [start_ts, end_ts) and matching turn_cycle."""
    kept: list[ProbeReading] = []
    dropped = 0
    for item in readings:
        if not item.valid_mask:
            continue
        if window is not None:
            if item.turn_cycle != window.turn_cycle or not window.contains(item.timestamp_s):
                dropped += 1
                continue
        kept.append(item)
    return kept, dropped


def sort_canonical(readings: Iterable[ProbeReading]) -> list[ProbeReading]:
    """Sort probe readings by canonical deterministic key."""
    return sorted(readings, key=lambda r: r.canonical_key())


def partition_into_slices(
    readings: Iterable[ProbeReading],
    window: TurnWindowSpec | None = None,
    microbatch_size: int = 8,
    pad_to_size: int | None = None,
    shard_count: int = 1,
    poison_pad_value: float = -9999.0,
) -> BatchPartition:
    """Partition probe readings into canonically ordered, optionally padded layer slices."""
    if microbatch_size < 1:
        raise SamplerError("microbatch_size must be >= 1")
    if shard_count < 1:
        raise SamplerError("shard_count must be >= 1")
    if pad_to_size is not None and pad_to_size < 1:
        raise SamplerError("pad_to_size must be >= 1 when specified")

    raw_list = list(readings)
    in_window, dropped = filter_turn_window(raw_list, window)
    ordered = sort_canonical(in_window)

    grouped: dict[tuple[str, str, int], list[ProbeReading]] = defaultdict(list)
    for item in ordered:
        grouped[(item.cellar_room, item.pile_id, item.turn_cycle)].append(item)

    slices: list[LayerSlice] = []
    total_padded = 0

    for (room, pile_id, turn_cycle) in sorted(grouped.keys()):
        group_items = grouped[(room, pile_id, turn_cycle)]
        if shard_count > 1:
            buckets: list[list[ProbeReading]] = [[] for _ in range(shard_count)]
            for idx, item in enumerate(group_items):
                buckets[idx % shard_count].append(item)
        else:
            buckets = [group_items]

        for shard_idx, bucket in enumerate(buckets):
            if not bucket:
                continue
            for offset in range(0, len(bucket), microbatch_size):
                chunk = list(bucket[offset : offset + microbatch_size])
                valid_count = len(chunk)
                pad_target = pad_to_size if pad_to_size is not None else valid_count
                pad_needed = max(0, pad_target - valid_count)
                for p_idx in range(pad_needed):
                    chunk.append(
                        make_padding_probe(
                            cellar_room=room,
                            pile_id=pile_id,
                            turn_cycle=turn_cycle,
                            slot_idx=p_idx,
                            poison_value=poison_pad_value,
                        )
                    )
                total_padded += pad_needed
                slice_id = f"{room}:{pile_id}:tc{turn_cycle}:s{shard_idx}:b{offset // microbatch_size}"
                slices.append(
                    LayerSlice(
                        slice_id=slice_id,
                        cellar_room=room,
                        pile_id=pile_id,
                        turn_cycle=turn_cycle,
                        shard_index=shard_idx,
                        readings=tuple(chunk),
                        valid_slots=valid_count,
                        padded_slots=pad_needed,
                    )
                )

    return BatchPartition(
        slices=tuple(slices),
        total_input=len(raw_list),
        in_window_count=len(in_window),
        dropped_out_of_window=dropped,
        padded_slot_count=total_padded,
    )
