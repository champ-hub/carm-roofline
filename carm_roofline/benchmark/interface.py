"""High-level benchmark orchestration and generation interface.

This module coordinates the entire benchmark pipeline:
- Generating microbenchmark specifications
- Compiling benchmark binaries
- Running benchmarks and collecting results
- Aggregating results into BenchmarkResult objects
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from carm_roofline.architecture.memory import DarwinMemoryTopology
from carm_roofline.core import UserError
from carm_roofline.output_utils import Verbosity, debug, detail, get_console, warn
from carm_roofline.test_bench.builder import (
    MicrobenchmarkFunctionSpec,
    compile_test_bench,
    create_microbenchmark_header,
    run_microbenchmarks,
)
from carm_roofline.workspace import workspace_context

from .benchmark import BaseBenchmark
from .result import parse_benchmark_output
from .suites import (
    ArithmeticBenchmarkSuite,
    ISABenchmarkSuite,
    MemoryBenchmarkSuite,
    MemorySweepBenchmarkSuite,
    MixedBenchmarkSuite,
    RooflineBenchmarkSuite,
)

if TYPE_CHECKING:
    from carm_roofline.context import CARMContext


def generate_microbenchmarks(context: CARMContext, isa_name: str) -> ISABenchmarkSuite:
    """Generate microbenchmarks for a single ISA, returning specification.

    Delegates to the appropriate suite class based on TestType.
    Does not write files or compile binaries.

    Args:
        context: Full CARM context with benchmark configuration.
        isa_name: Name of the ISA to generate benchmarks for (e.g., "avx2").

    Returns:

        ISABenchmarkSuite subclass instance for the specified ISA and test type.

    Raises:
        NotImplementedError: If test type is not yet implemented.
        ValueError: If ISA name is unknown or test type is invalid.
    """
    from carm_roofline.benchmark.benchmarking import TestType

    test_type: TestType = context.benchmarking.test

    # Factory dispatch: map TestType to suite class
    suite_class_map = {
        TestType.ARITHMETIC: ArithmeticBenchmarkSuite,
        TestType.MEMORY: MemoryBenchmarkSuite,
        TestType.ROOFLINE: RooflineBenchmarkSuite,
        TestType.MIXED: MixedBenchmarkSuite,
        TestType.MEMORY_SWEEP: MemorySweepBenchmarkSuite,
    }

    suite_class = suite_class_map.get(test_type)
    if suite_class is None:
        raise ValueError(f"Unknown test type: {test_type}")

    # Delegate to suite class's generate() method
    return suite_class.generate(context, isa_name)


def _group_duplicates(
    flat_benchmarks: dict[str, BaseBenchmark],
) -> dict[tuple[object, ...], list[BaseBenchmark]]:
    """Group benchmarks whose specs perform the identical experiment."""
    groups: dict[tuple[object, ...], list[BaseBenchmark]] = {}
    for benchmark in flat_benchmarks.values():
        groups.setdefault(benchmark.spec.measurement_key(), []).append(benchmark)
    return groups


def _propagate_results(groups: dict[tuple[object, ...], list[BaseBenchmark]]) -> None:
    """Copy each measured canonical result onto its duplicate records."""
    for group in groups.values():
        canonical = group[0]
        if canonical.results is None:
            continue
        for alias in group[1:]:
            alias.process_results(canonical.results.time_taken, canonical.results.num_repetitions)


def _run_microbenchmarks_with_progress(
    context: CARMContext,
    binary_path: Path,
    canonical_benchmarks: list[BaseBenchmark],
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> str:
    """Run canonical benchmarks and report either structured or Rich progress."""
    specs = (benchmark.spec for benchmark in canonical_benchmarks)
    if progress_callback is not None:
        completed = 0

        def update_json_progress(count: int) -> None:
            nonlocal completed
            completed += count
            progress_callback({"event": "measurement", "completed": completed, "total": len(canonical_benchmarks)})

        return run_microbenchmarks(context, binary_path, specs, on_benchmarks_complete=update_json_progress)

    if context.run_config.verbose < Verbosity.CONFIG:
        return run_microbenchmarks(context, binary_path, specs)

    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=get_console(),
        auto_refresh=False,
        transient=False,
    ) as progress:
        task_id = progress.add_task("Running benchmarks", total=len(canonical_benchmarks))

        def update_progress(count: int) -> None:
            progress.advance(task_id, count)
            progress.refresh()

        return run_microbenchmarks(context, binary_path, specs, on_benchmarks_complete=update_progress)


def run_full_benchmark(
    context: CARMContext,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, ISABenchmarkSuite]:
    """Execute complete benchmark pipeline: generate → compile → run → aggregate.

    `progress_callback` optionally receives structured stage and measurement events.
    """
    if progress_callback is not None:
        progress_callback({"event": "stage", "stage": "generating"})

    # Step 1: Generate microbenchmarks for all ISAs (loop over ISAs)
    isa_suites: dict[str, ISABenchmarkSuite] = {}

    for isa_class in context.architecture.isa:
        isa_name = isa_class.name
        debug(f"Generating benchmarks for {isa_name}...")
        suite = generate_microbenchmarks(context, isa_name)
        if not suite.benchmarks:
            supported = "; ".join(
                f"{data_type.name}: {', '.join(sorted(operation.name for operation in operations))}"
                for data_type, operations in isa_class.bench_instructions.formats.items()
                if operations
            )
            warn(
                f"Skipping ISA '{isa_name}': no requested data type and instruction combination is available. "
                f"Supported operations by data type: {supported or 'none'}. "
                "Choose a supported --data-type and arithmetic --instruction."
            )
            continue
        isa_suites[isa_name] = suite
        debug(f"  Generated {len(suite.benchmarks)} benchmark(s)")

    if not isa_suites:
        raise UserError("No benchmarks can be generated for the requested ISAs, data types, and instructions")

    total_benchmarks = sum(len(suite.benchmarks) for suite in isa_suites.values())
    detail(f"Generated {total_benchmarks} benchmark(s) across {len(isa_suites)} ISA(s)")

    # Step 2: Flatten all ISA suites into a single dict (for compilation)
    flat_benchmarks: dict[str, BaseBenchmark] = {}
    for _isa_name, suite in isa_suites.items():
        for bench_name, benchmark in suite.benchmarks.items():
            flat_benchmarks[bench_name] = benchmark

    debug(f"Flattened benchmarks for compilation: {list(flat_benchmarks.keys())}")

    # Group benchmarks that perform the identical physical experiment and run
    # only one canonical representative per group; results are fanned back out
    # to every duplicate record after parsing.
    groups = _group_duplicates(flat_benchmarks)
    canonical_benchmarks = [group[0] for group in groups.values()]
    num_suppressed = len(flat_benchmarks) - len(canonical_benchmarks)
    if num_suppressed:
        detail(
            f"Suppressed {num_suppressed} duplicate benchmark(s): "
            f"running {len(canonical_benchmarks)} unique measurement(s)"
        )

    keep_workspace = context.run_config.dry_run or context.run_config.keep_artifacts
    with workspace_context(keep=keep_workspace, prefix="carm-benchmark-") as workspace_dir:
        workspace = Path(workspace_dir)

        if keep_workspace:
            detail(f"Artifacts will be kept in: {workspace}")

        generated_header = workspace / "microbenchmarks.h"
        generated_binary = workspace / "benchmark"

        placement = context.architecture.core_placement
        darwin_qos = (
            (placement.core_type, placement.capacity)
            if placement is not None and isinstance(placement.topology, DarwinMemoryTopology)
            else None
        )
        create_microbenchmark_header(canonical_benchmarks, generated_header, darwin_qos=darwin_qos)

        if context.run_config.dry_run:
            if progress_callback is not None:
                progress_callback({"event": "stage", "stage": "writing"})
            detail(f"Dry run: wrote generated header to {generated_header}; skipping compilation and execution.")
            return isa_suites

        if sys.platform == "darwin" and context.exec_interface.sim_cmd is None:
            if darwin_qos is None:
                warn("CPU pinning is unavailable on macOS; benchmark threads run unpinned and may be rescheduled.")
            else:
                warn("macOS uses QoS hints, not CPU pinning; benchmark threads may run on either core type.")

        if progress_callback is not None:
            progress_callback({"event": "stage", "stage": "compiling"})
        detail("Compiling benchmark...")
        binary_path = compile_test_bench(
            context,
            output_path=generated_binary,
            include_dirs=(workspace,),
        )
        debug(f"Compiled binary: {binary_path}")

        if progress_callback is not None:
            progress_callback({"event": "stage", "stage": "running"})
        expected_runtime = context.benchmarking.test_time * len(canonical_benchmarks)
        detail(f"Running benchmark. Expected runtime: >{expected_runtime:.0f} seconds...")
        raw_output = _run_microbenchmarks_with_progress(context, binary_path, canonical_benchmarks, progress_callback)

        if progress_callback is not None:
            progress_callback({"event": "stage", "stage": "parsing"})
        parse_benchmark_output({b.name: b for b in canonical_benchmarks}, raw_output)
        _propagate_results(groups)

    return isa_suites


__all__ = [
    "MicrobenchmarkFunctionSpec",
    "generate_microbenchmarks",
    "run_full_benchmark",
]
