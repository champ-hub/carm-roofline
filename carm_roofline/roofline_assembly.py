"""
Reusable roofline model assembly from stored benchmark results.

Provides a pure-function API to load JSONL benchmark records, filter them
by criteria (ISA, threads, data type, load-store ratio, operations), and
assemble a roofline model consisting of memory bandwidth per cache level and
peak performance per arithmetic operation.

Intended to be used by the GUI, CLI, and any future consumer of stored
benchmark results — no CARMContext or GUI dependency.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, TypedDict

from carm_roofline.core import ArithmeticIntensity, Bandwidth, Performance
from carm_roofline.isa import BaseISA
from carm_roofline.output_utils import debug, detail, info, warn


class RecordType(str, Enum):
    ARITHMETIC = "arithmetic"
    MEMORY = "memory"
    MIXED = "mixed"


class MixedBenchmarkPoint(TypedDict, total=False):
    """One point in a grouped mixed benchmark series."""

    name: str
    point_index: int
    requested_arithmetic_intensity: float
    arithmetic_intensity: float
    performance_gops: float
    num_arithmetic_instructions: int
    memory_pattern_repeats: int
    operations_per_thread: int
    time_seconds: float
    repetitions: int
    cycles: int


class BenchmarkRecord(TypedDict, total=False):
    """A single JSONL benchmark record.

    Arithmetic and memory records describe one benchmark. Mixed records
    describe one fixed configuration with a list of measured points.
    """

    type: str
    name: str
    isa: str
    machine: str
    data_type: str
    num_threads: int
    thread_affinity: list[int]
    timestamp: str
    # Arithmetic-specific
    operation: str
    performance_gops: float
    # Memory-specific
    load_store_ratio: str
    num_loads: int
    num_stores: int
    cache_level: str
    memory_level_name: str
    size_per_thread_bytes: int
    working_set_bytes: int
    layout_mode: str
    bandwidth_gbps: float
    # Mixed-specific
    points: list[MixedBenchmarkPoint]
    frequency_hz: float
    actual_frequency_hz: int
    frequency_overridden: bool


class FilterOptions(TypedDict):
    """Sorted unique filter dimension values extracted from records."""

    machine: list[str]
    isa: list[str]
    num_threads: list[int]
    load_store_ratio: list[str]
    data_type: list[str]
    actual_frequency_hz: list[int]


RooflineTuple = tuple[str, str, int, str, str, int]
ALL_TUPLE_FIELDS = ("machine", "isa", "num_threads", "data_type", "load_store_ratio", "actual_frequency_hz")

# ── Filter & model data structures ────────────────────────────────────────────


@dataclass(frozen=True)
class RooflineFilter:
    """Filter criteria for selecting benchmarks to assemble into a roofline.

    Each field is an exact-match criterion except ``operations`` which is
    "any-of" (the record's ``operation`` must be in the set). A field set to
    ``None`` matches every record regardless of that field's value.
    """

    machine: str | None = None
    isa: str | None = None
    num_threads: int | None = None
    data_type: str | None = None
    operations: frozenset[str] | None = None
    load_store_ratio: str | None = None
    actual_frequency_hz: int | None = None


@dataclass(frozen=True)
class AssembledRoofline:
    """A roofline model assembled from filtered benchmark records.

    Contains the memory bandwidth for each cache level and the peak
    performance for each arithmetic operation found in the filtered data.
    """

    filter: RooflineFilter
    bandwidth_by_level: dict[str, Bandwidth] = field(default_factory=dict)
    peak_performance_by_op: dict[str, Performance] = field(default_factory=dict)
    source_timestamps: frozenset[str] = field(default_factory=frozenset)

    def ridge_points(self) -> dict[str, ArithmeticIntensity]:
        """Arithmetic intensity at which each bandwidth ceiling meets the
        highest compute ceiling.

        Returns empty dict when no bandwidth or no performance data is present.
        """
        if not self.peak_performance_by_op or not self.bandwidth_by_level:
            return {}
        peak_perf = max(p.value for p in self.peak_performance_by_op.values())
        return {level: ArithmeticIntensity(peak_perf / bw.value) for level, bw in self.bandwidth_by_level.items()}


@dataclass(frozen=True)
class ApplicationPoint:
    """A single application roofline point from an application run."""

    label: str
    total_flops: float | None
    total_bytes: float | None
    runtime_s: float
    num_ranks: int | None
    num_threads: int
    num_regions: int | None
    arithmetic_intensity: float
    flops_per_second: float
    bandwidth: float
    time_s: float | None = None  # trace timestamp in seconds; None for CARM-benchmarked points
    optional_fractions: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class ApplicationRecord:
    """A single application run record with metadata and one or more points."""

    id: str
    label: str
    aggregation: str
    metadata: dict[str, Any]
    points: list[ApplicationPoint]
    machine: str = ""  # matches load_applications' default; "" never matches a roof machine


# ── JSONL loading ─────────────────────────────────────────────────────────────


def load_benchmarks(path: Path) -> list[BenchmarkRecord]:
    """Read a JSONL file and return each non-empty line as a parsed dict.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of parsed JSON objects (one per line).

    Raises:
        FileNotFoundError: The path does not exist.
    """
    records: list[BenchmarkRecord] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                try:
                    record = json.loads(stripped)
                    isa = record.get("isa")
                    if isinstance(isa, str) and BaseISA.exists(isa):
                        record["isa"] = BaseISA.from_name(isa).name
                    records.append(record)
                except json.JSONDecodeError as e:
                    warn(f"Skipping malformed JSON line in {path.name}: {e}")
                    continue
    if not records:
        warn(f"Empty benchmark file: {path}")
    else:
        info(f"Loaded {len(records)} benchmark records from {path.parent.name}/{path.name}")
    return records


def load_all_benchmarks(results_root: Path) -> list[BenchmarkRecord]:
    """Load benchmark records from all machine subdirectories under *results_root*.

    Each machine directory is expected to contain a ``benchmarks.jsonl``
    file.  All records are merged into a single list.

    Args:
        results_root: Root directory containing machine subdirectories.

    Returns:
        Merged list of benchmark records from every found file.
        Empty list when no data exists (no exception).
    """
    info(f"Loading benchmarks from {results_root}")
    all_records: list[BenchmarkRecord] = []
    found = 0
    if results_root.exists():
        for entry in sorted(results_root.iterdir()):
            if not entry.is_dir():
                continue
            jsonl_path = entry / "benchmarks.jsonl"
            if jsonl_path.exists():
                try:
                    all_records.extend(load_benchmarks(jsonl_path))
                    found += 1
                except Exception as e:
                    warn(f"Failed to load {jsonl_path}: {e}")
                    continue
    if not all_records:
        warn(f"No benchmark data found in {results_root}")
    else:
        info(f"Loaded {len(all_records)} total benchmark records from {found} file(s)")
    return all_records


def load_applications(path: Path, machine: str = "") -> list[ApplicationRecord]:
    """Read a JSONL file of application runs and return one record per line.

    Each line must have ``format_version >= "2.0"``, a ``metadata`` dict with
    ``name``, ``date``, and ``command`` keys, an ``aggregation`` string, and a
    ``points`` list.  Lines that fail validation are logged with ``warn()``
    and skipped.

    Args:
        path: Path to ``applications.jsonl``.
        machine: Machine name associated with this file.

    Returns:
        List of ``ApplicationRecord`` objects.
    """
    records: list[ApplicationRecord] = []
    if not path.exists():
        warn(f"Application file not found: {path}")
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as e:
                warn(f"Skipping malformed JSON line in {path.name}: {e}")
                continue
            fv = raw.get("format_version", "0.0")
            if not isinstance(fv, str) or fv < "2.0":
                warn(f"Skipping application record with format_version < 2.0: {fv}")
                continue
            meta: dict[str, Any] = raw.get("metadata", {})
            isa = meta.get("isa")
            if isinstance(isa, str) and BaseISA.exists(isa):
                meta["isa"] = BaseISA.from_name(isa).name
            name = meta.get("name", "")
            date = meta.get("date", "")
            command = meta.get("command", "")
            aggregation = raw.get("aggregation", "")
            if not name and not date and not aggregation:
                warn(f"Skipping application record with empty metadata: {stripped[:120]}")
                continue
            identity = json.dumps(
                [machine, name, date, aggregation, command],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            id_ = f"{name}_{hashlib.sha1(identity.encode()).hexdigest()[:8]}"
            label = f"{name} \u2014 {date} ({aggregation})"
            raw_points: list[dict[str, Any]] = raw.get("points", []) or []
            points: list[ApplicationPoint] = []
            for p in raw_points:
                points.append(
                    ApplicationPoint(
                        label=p.get("label", ""),
                        total_flops=float(p.get("total_flops", 0)) if p.get("total_flops", 0) is not None else None,
                        total_bytes=float(p.get("total_bytes", 0)) if p.get("total_bytes", 0) is not None else None,
                        runtime_s=float(p.get("runtime_s", 0)),
                        num_ranks=int(p.get("num_ranks", 0)) if p.get("num_ranks", 0) is not None else None,
                        num_threads=int(p.get("num_threads", 0)),
                        num_regions=int(p.get("num_regions", 0)) if p.get("num_regions", 0) is not None else None,
                        arithmetic_intensity=float(p.get("arithmetic_intensity", 0)),
                        flops_per_second=float(p.get("flops_per_second", 0)),
                        bandwidth=float(p.get("bandwidth", 0)),
                        time_s=float(p["time_s"]) if p.get("time_s") is not None else None,
                        optional_fractions=dict(p.get("optional_fractions") or {}),
                    )
                )
            records.append(
                ApplicationRecord(
                    id=id_, label=label, aggregation=aggregation, metadata=meta, points=points, machine=machine
                )
            )
    if not records:
        warn(f"No valid application records in {path}")
    else:
        info(f"Loaded {len(records)} application record(s) from {path.parent.name}/{path.name}")
    return records


def load_all_applications(results_root: Path) -> list[ApplicationRecord]:
    """Load application records from all machine subdirectories under *results_root*.

    Each machine directory is expected to contain an ``applications.jsonl``
    file.  All records are merged into a single list.

    Args:
        results_root: Root directory containing machine subdirectories.

    Returns:
        Merged list of application records from every found file.
        Empty list when no data exists (no exception).
    """
    info(f"Loading applications from {results_root}")
    all_records: list[ApplicationRecord] = []
    found = 0
    if results_root.exists():
        for entry in sorted(results_root.iterdir()):
            if not entry.is_dir():
                continue
            jsonl_path = entry / "applications.jsonl"
            if jsonl_path.exists():
                try:
                    all_records.extend(load_applications(jsonl_path, machine=entry.name))
                    found += 1
                except Exception as e:
                    warn(f"Failed to load {jsonl_path}: {e}")
                    continue
    if not all_records:
        info(f"No application data found in {results_root}")
    else:
        info(f"Loaded {len(all_records)} total application record(s) from {found} file(s)")
    return all_records


# ── Filtering ─────────────────────────────────────────────────────────────────


def _is_roofline_memory_record(record: BenchmarkRecord) -> bool:
    """Return True if this memory record is a standard cache-level benchmark suitable for roofline ceiling construction.

    A memory record is roofline-eligible iff its ``memory_level_name`` agrees with its ``cache_level`` — both name the
    same target cache level. Sweep benchmarks deliberately differ (sweep index vs classified level) and are excluded.
    """
    if record.get("type") != RecordType.MEMORY:
        return False
    mem_level = record.get("memory_level_name")
    cache_lvl = record.get("cache_level")
    # Legacy records without memory_level_name are not sweeps.
    if mem_level is None:
        return cache_lvl is not None
    return mem_level == cache_lvl


def _matches_filter(record: BenchmarkRecord, flt: RooflineFilter) -> bool:
    """Return True when *record* matches all non-None fields of *flt*."""
    if flt.machine is not None and record.get("machine") != flt.machine:
        return False
    if flt.isa is not None and record.get("isa") != flt.isa:
        return False
    if flt.num_threads is not None and record.get("num_threads") != flt.num_threads:
        return False
    if flt.data_type is not None and record.get("data_type") != flt.data_type:
        return False
    if flt.actual_frequency_hz is not None and record.get("actual_frequency_hz") != flt.actual_frequency_hz:
        return False

    if (
        flt.load_store_ratio is not None
        and record.get("type") in {RecordType.MEMORY, RecordType.MIXED}
        and record.get("load_store_ratio") != flt.load_store_ratio
    ):
        return False
    return not (
        flt.operations is not None
        and record.get("type") in {RecordType.ARITHMETIC, RecordType.MIXED}
        and record.get("operation") not in flt.operations
    )


def matching_mixed_records(records: list[BenchmarkRecord], flt: RooflineFilter) -> list[BenchmarkRecord]:
    """Return grouped mixed records that match a roofline filter."""
    return [record for record in records if record.get("type") == RecordType.MIXED and _matches_filter(record, flt)]


# ── Roofline assembly ─────────────────────────────────────────────────────────


def assemble_roofline(
    records: list[BenchmarkRecord],
    flt: RooflineFilter,
) -> AssembledRoofline:
    """Filter *records* by *flt* and assemble a roofline model.

    For each cache level the *latest* timestamped bandwidth measurement is
    used; for each arithmetic operation the *latest* timestamped performance
    measurement is used.  This allows aggregation across independent runs
    where, e.g., memory benchmarks were run separately from arithmetic ones.

    When no records match the filter the returned
    ``AssembledRoofline`` carries empty dicts — no exception is raised.
    """
    matched = [r for r in records if _matches_filter(r, flt)]
    if not matched:
        detail(
            f"No benchmark records match filter (isa={flt.isa}, threads={flt.num_threads}, data_type={flt.data_type})"
        )

    bandwidth_by_level: dict[str, Bandwidth] = {}
    peak_performance_by_op: dict[str, Performance] = {}
    timestamps: set[str] = set()

    mem_by_level: dict[str, BenchmarkRecord] = {}
    for rec in matched:
        if not _is_roofline_memory_record(rec):
            continue
        level = rec.get("cache_level")
        if not level:
            continue
        ts = rec.get("timestamp", "")
        if level not in mem_by_level or ts > mem_by_level[level].get("timestamp", ""):
            mem_by_level[level] = rec

    for level, rec in mem_by_level.items():
        gbps = rec.get("bandwidth_gbps")
        if gbps is not None:
            bandwidth_by_level[level] = Bandwidth(float(gbps) * 1e9)
            timestamps.add(rec.get("timestamp", ""))

    # Arithmetic: group by operation → latest timestamp
    arith_by_op: dict[str, BenchmarkRecord] = {}
    for rec in matched:
        if rec.get("type") != RecordType.ARITHMETIC:
            continue
        op = rec.get("operation")
        if not op:
            continue
        ts = rec.get("timestamp", "")
        if op not in arith_by_op or ts > arith_by_op[op].get("timestamp", ""):
            arith_by_op[op] = rec

    for op, rec in arith_by_op.items():
        gops = rec.get("performance_gops")
        if gops is not None:
            peak_performance_by_op[op] = Performance(float(gops) * 1e9)
            timestamps.add(rec.get("timestamp", ""))

    if bandwidth_by_level:
        levels_str = ", ".join(f"{k}={v}" for k, v in bandwidth_by_level.items())
        debug(f"Bandwidth per level: {levels_str}")
    if peak_performance_by_op:
        ops_str = ", ".join(f"{k}={v}" for k, v in peak_performance_by_op.items())
        debug(f"Peak performance per op: {ops_str}")
    debug(f"Source timestamps: {len(timestamps)} run(s)")

    return AssembledRoofline(
        filter=flt,
        bandwidth_by_level=bandwidth_by_level,
        peak_performance_by_op=peak_performance_by_op,
        source_timestamps=frozenset(timestamps),
    )


def assemble_roofline_from_file(
    path: Path,
    flt: RooflineFilter,
) -> AssembledRoofline:
    """Convenience: load benchmarks then assemble roofline in one call."""
    records = load_benchmarks(path)
    return assemble_roofline(records, flt)


def _compute_valid_tuples(records: list[BenchmarkRecord]) -> frozenset[RooflineTuple]:
    """Return frozenset of (machine, isa, num_threads, data_type, load_store_ratio, actual_frequency_hz) tuples where
    both arithmetic and roofline-eligible memory records exist for the same
    (machine, isa, num_threads, data_type, actual_frequency_hz) 5-tuple key — the precondition for assembling a
    complete roofline.  Records without ``actual_frequency_hz`` get frequency ``0`` so they pair up with each other.
    """
    arith_5tuples = {
        (r["machine"], r["isa"], r["num_threads"], r["data_type"], r.get("actual_frequency_hz", 0))
        for r in records
        if r.get("type") == RecordType.ARITHMETIC
        and r.get("machine")
        and r.get("isa")
        and r.get("num_threads")
        and r.get("data_type")
    }
    return frozenset(
        (
            r["machine"],
            r["isa"],
            r["num_threads"],
            r["data_type"],
            str(r["load_store_ratio"]),
            r.get("actual_frequency_hz", 0),
        )
        for r in records
        if _is_roofline_memory_record(r)
        and "load_store_ratio" in r
        and (r.get("machine"), r.get("isa"), r.get("num_threads"), r.get("data_type"), r.get("actual_frequency_hz", 0))
        in arith_5tuples
    )


def _sort_field(values: set[Any], field: str) -> list[Any]:
    """Sort unique values for a filter dimension."""
    if field == "actual_frequency_hz":
        # 0 is a sentinel for records without actual_frequency_hz; never offer it as an option.
        return sorted((v for v in values if v != 0), reverse=True)
    if field == "load_store_ratio":
        priority = ["2:1"]
        known = [v for v in priority if v in values]
        rest = sorted(v for v in values if v not in known)
        return known + rest
    return sorted(values)


def discover_filter_options(
    records: list[BenchmarkRecord],
    flt: RooflineFilter | None = None,
) -> FilterOptions:
    """Extract sorted unique filter dimension values from benchmark records.

    When *flt* is provided, each field's returned values are constrained to those appearing in valid roofline tuples
    that match ALL OTHER (non-None) fields of the filter. A field's own lock never constrains its own options — this
    lets every dropdown always show the full set of viable alternatives given the other selections.

    Every returned value comes from a tuple that has both arithmetic and memory records, so every option can form a
    complete roofline.
    """
    valid = _compute_valid_tuples(records)
    if flt is None:
        flt = RooflineFilter()
    sel = (flt.machine, flt.isa, flt.num_threads, flt.data_type, flt.load_store_ratio, flt.actual_frequency_hz)
    result: dict[str, list[Any]] = {}
    for i, f in enumerate(ALL_TUPLE_FIELDS):
        filtered = valid
        for j, _ in enumerate(ALL_TUPLE_FIELDS):
            if j != i and sel[j] is not None:
                filtered = frozenset(t for t in filtered if t[j] == sel[j])
        result[f] = _sort_field({t[i] for t in filtered}, f)
    debug(
        f"Available options: {len(result['machine'])} machine(s), {len(result['isa'])} ISA(s), "
        f"{len(result['num_threads'])} thread count(s), {len(result['load_store_ratio'])} ratio(s), "
        f"{len(result['data_type'])} data type(s), "
        f"{len(result['actual_frequency_hz'])} frequency(ies)"
    )
    return FilterOptions(
        machine=result["machine"],
        isa=result["isa"],
        num_threads=result["num_threads"],
        data_type=result["data_type"],
        load_store_ratio=result["load_store_ratio"],
        actual_frequency_hz=result["actual_frequency_hz"],
    )


__all__ = [
    "ApplicationPoint",
    "ApplicationRecord",
    "AssembledRoofline",
    "BenchmarkRecord",
    "MixedBenchmarkPoint",
    "RecordType",
    "RooflineFilter",
    "assemble_roofline",
    "assemble_roofline_from_file",
    "discover_filter_options",
    "load_all_applications",
    "load_all_benchmarks",
    "load_applications",
    "load_benchmarks",
    "matching_mixed_records",
]
