"""Display-only clustering of Paraver points in logarithmic plot coordinates."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from carm_roofline.paraver.loading import ParaverWindowMode

_ISA_COLUMNS = ("isa_scalar_pct", "isa_sse_pct", "isa_avx2_pct", "isa_avx512_pct")


def _common_value(values: pd.Series[Any]) -> Any:
    """Keep metadata only when every member has the same value, including missingness."""
    if values.nunique(dropna=False) == 1:
        return values.iloc[0]
    return np.nan


def _aggregate(group: pd.DataFrame, window_mode: ParaverWindowMode) -> dict[str, Any]:
    # Preserve metadata only when all bursts agree, then sum additive metrics.
    row = {column: _common_value(group[column]) for column in group.columns}
    for column in ("flops", "bytes", "duration_s", "mem-loads", "mem-stores"):
        if column in group:
            row[column] = group[column].sum(min_count=len(group))

    # Recalculate rates and weight instruction-set shares by FLOPs.
    flops = float(row["flops"])
    byte_count = float(row["bytes"])
    duration = float(row["duration_s"])
    row["ai"] = flops / byte_count if byte_count else 0.0
    row["perf"] = flops / duration if duration else 0.0
    for column in _ISA_COLUMNS:
        if column in group:
            values = group[column].to_numpy(dtype=float)
            weights = group["flops"].to_numpy(dtype=float)
            row[column] = float(np.sum(values * weights) / flops) if flops and np.isfinite(values).all() else np.nan

    # Recover the load share from counts, or retain it only when all bursts agree.
    if "load_share" in group and {"mem-loads", "mem-stores"}.issubset(group.columns):
        loads = float(row["mem-loads"])
        stores = float(row["mem-stores"])
        row["load_share"] = loads / (loads + stores) if loads + stores else np.nan

    # Average gradient values over burst durations.
    if window_mode == ParaverWindowMode.GRADIENT and "state_code" in group:
        values = group["state_code"].to_numpy(dtype=float)
        weights = group["duration_s"].to_numpy(dtype=float)
        if np.isfinite(values).all() and np.isfinite(weights).all() and np.all(weights >= 0) and weights.sum() > 0:
            row["state_code"] = float(np.average(values, weights=weights))

    # Label the cluster with its burst count and shared or mixed threads.
    if "thread_id" in group:
        thread = _common_value(group["thread_id"])
        suffix = f"thread {thread}" if pd.notna(thread) else "multiple threads"
        row["thread_id"] = f"{len(group)} bursts ({suffix})"
    return row


def cluster_paraver_trace(trace: pd.DataFrame, window_mode: ParaverWindowMode, distance: float) -> pd.DataFrame:
    """Coalesce nearby positive finite points, without modifying the input.

    Points join the first cluster whose original representative is within the
    Euclidean distance in log10(AI), log10(performance) coordinates. A spatial
    grid keeps the search local; cluster membership is deterministic in input
    order. Code-mode clusters never mix state codes (missing codes match each
    other). Nonpositive and nonfinite points remain individual rows.

    Counts and durations are summed, AI and performance recomputed from totals,
    and ISA percentages FLOP-weighted. In gradient mode the state value is a
    duration-weighted mean. Other metadata is retained only if common to every
    member; load share is unknown for differing shares unless raw load/store
    counts are available. Cached tooltips are discarded when any rows merge.
    """
    if distance <= 0 or not math.isfinite(distance) or len(trace) < 2:
        return trace

    # Only positive finite coordinates can be compared on logarithmic axes.
    ai = trace["ai"].to_numpy(dtype=float)
    perf = trace["perf"].to_numpy(dtype=float)
    valid = np.isfinite(ai) & np.isfinite(perf) & (ai > 0) & (perf > 0)
    codes = trace["state_code"].to_numpy() if window_mode == ParaverWindowMode.CODE else None

    # Index cluster representatives by code and grid cell.
    cells: dict[tuple[object, int, int], list[int]] = {}
    representatives: list[tuple[float, float]] = []
    groups: list[list[int]] = []
    missing_code = object()
    for position in range(len(trace)):
        # Keep points that cannot be plotted on log axes as individual rows.
        if not valid[position]:
            groups.append([position])
            representatives.append((math.nan, math.nan))
            continue
        x, y = math.log10(ai[position]), math.log10(perf[position])
        code = None
        if codes is not None:
            code = missing_code if pd.isna(codes[position]) else codes[position]
        cell_x, cell_y = math.floor(x / distance), math.floor(y / distance)

        # Search neighboring cells and select the earliest matching cluster.
        candidates = (
            index
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for index in cells.get((code, cell_x + dx, cell_y + dy), ())
            if math.hypot(x - representatives[index][0], y - representatives[index][1]) <= distance
        )
        target = min(candidates, default=None)

        # Start a cluster when no representative is close enough.
        if target is None:
            target = len(groups)
            groups.append([])
            representatives.append((x, y))
            cells.setdefault((code, cell_x, cell_y), []).append(target)
        groups[target].append(position)

    # Rebuild merged rows and discard tooltips so they reflect the new metrics.
    if all(len(group) == 1 for group in groups):
        return trace
    columns = [column for column in trace.columns if column not in ("_tooltip", "_carm_members")]
    rows = []
    for group in groups:
        row = (
            trace.iloc[group[0]][columns].to_dict()
            if len(group) == 1
            else _aggregate(trace.iloc[group][columns], window_mode)
        )
        if "_carm_members" in trace:
            row["_carm_members"] = [member for position in group for member in trace["_carm_members"].iloc[position]]
        rows.append(row)
    return pd.DataFrame(rows)
