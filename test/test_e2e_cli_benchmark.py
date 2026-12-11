from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path

from PIL import Image
from rich.console import Console

import pytest

import carm_roofline.architecture.architecture as architecture_module
import carm_roofline.architecture.detect as detect_module
import carm_roofline.carm as carm_module
import carm_roofline.benchmark.interface as benchmark_interface
import carm_roofline.output_utils as output_utils
from carm_roofline.architecture.detect import DetectedArchitecture
from carm_roofline.architecture.memory import (
    CacheDescriptor,
    CacheType,
    CoreType,
    LogicalCPU,
    MemoryTopology,
    SimpleMemoryTopology,
)
from carm_roofline.carm import main
from carm_roofline.core import AutoMemoryLayout, Bytes, Frequency
from carm_roofline.test_bench.builder import MicrobenchmarkFunctionSpec, render_microbenchmark_header

pytestmark = pytest.mark.e2e


def _detected_architecture() -> DetectedArchitecture:
    return DetectedArchitecture(
        isa=["x86_sse"],
        arch="x86_64",
        vendor="test-vendor",
        model_name="test-cpu",
        memory_topology=SimpleMemoryTopology(
            [Bytes.from_string("32KiB"), Bytes.from_string("256KiB"), Bytes.from_string("8MiB")],
            [1, 1, 1],
            total_cpus=2,
        ),
        frequency=Frequency(2_000_000_000),
        frequency_nominal=Frequency(2_000_000_000),
    )


def _fake_compile(
    _context: object, output_path: Path, include_dirs: Iterable[Path] | None = None
) -> Path:
    assert include_dirs is not None
    assert (next(iter(include_dirs)) / "microbenchmarks.h").is_file()
    output_path.touch()
    return output_path


def _fake_measure(
    _context: object,
    _binary_path: Path,
    specs: Iterable[MicrobenchmarkFunctionSpec],
    on_benchmarks_complete: Callable[[int], None] | None = None,
) -> str:
    names = [spec.function_name for spec in specs]
    if on_benchmarks_complete is not None:
        on_benchmarks_complete(len(names))
    return "".join(f"{name}, 2.5, 100\n" for name in names)


def test_cli_benchmark_runs_generated_matrix_and_roundtrips_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    generated_headers: list[Path] = []
    request.addfinalizer(
        lambda: shutil.rmtree(generated_headers[0].parent, ignore_errors=True) if generated_headers else None
    )

    def compile_generated_header(
        context: object, output_path: Path, include_dirs: Iterable[Path] | None = None
    ) -> Path:
        assert include_dirs is not None
        header = next(iter(include_dirs)) / "microbenchmarks.h"
        assert header.is_file()
        generated_headers.append(header)
        return _fake_compile(context, output_path, include_dirs)

    monkeypatch.setattr(benchmark_interface, "compile_test_bench", compile_generated_header)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)

    output_dir = tmp_path / "results"
    assert main(
        [
            "benchmark",
            "--isa",
            "x86_sse",
            "--test",
            "arithmetic",
            "--instruction",
            "add",
            "--data-type",
            "f32",
            "f64",
            "--threads",
            "1",
            "2",
            "--num-ops",
            "128",
            "--frequency",
            "2GHz",
            "--name",
            "e2e-arithmetic",
            "--output-dir",
            str(output_dir),
            "--output-fmt",
            "jsonl",
            "--progress-format",
            "jsonl",
            "--keep-artifacts",
        ]
    ) == 0

    assert len(generated_headers) == 1
    assert generated_headers[0].is_file()
    result_path = output_dir / "e2e-arithmetic" / "benchmarks.jsonl"
    records = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 4
    assert {(record["data_type"], record["num_threads"]) for record in records} == {
        ("f32", 1),
        ("f32", 2),
        ("f64", 1),
        ("f64", 2),
    }
    for record in records:
        assert record["isa"] == "sse"
        assert record["operation"] == "add"
        assert record["repetitions"] == 100
        assert record["time_seconds"] == pytest.approx(0.0025)
        expected_performance = (
            record["num_ops"] * record["repetitions"] * record["num_threads"] / record["time_seconds"] / 1e9
        )
        assert record["performance_gops"] == pytest.approx(expected_performance)

    captured_stderr = capsys.readouterr().err
    progress_lines = [
        line.removeprefix("CARM_PROGRESS ")
        for line in captured_stderr.splitlines()
        if line.startswith("CARM_PROGRESS ")
    ]
    progress_events = [json.loads(line) for line in progress_lines]
    stage_events = [event["stage"] for event in progress_events if event.get("event") == "stage"]
    assert stage_events == ["initializing", "generating", "compiling", "running", "parsing", "writing"]
    measurements = [event for event in progress_events if event.get("event") == "measurement"]
    assert measurements == [{"event": "measurement", "completed": 4, "total": 4}]
    assert progress_events[-1] == {"event": "complete"}

@pytest.mark.parametrize(
    ("data_type", "requested", "instruction", "count", "operations"),
    [
        ("bf16", 32768, "tdpbf16ps", 32, 524288),
        ("i8", 32768, "tdpbssd", 32, 1048576),
        ("bf16", 600000, "tdpbf16ps", 36, 589824),
    ],
)
def test_cli_amx_arithmetic_counts_generated_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, data_type: str, requested: int,
    instruction: str, count: int, operations: int,
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    def check_header(context: object, output_path: Path, include_dirs: Iterable[Path] | None = None) -> Path:
        assert include_dirs is not None
        header = (next(iter(include_dirs)) / "microbenchmarks.h").read_text(encoding="utf-8")
        assert header.count(instruction) == count
        return _fake_compile(context, output_path, include_dirs)

    monkeypatch.setattr(benchmark_interface, "compile_test_bench", check_header)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    assert main([
        "benchmark", "--isa", "x86_amx", "--test", "arithmetic", "--data-type", data_type,
        "--instruction", "fma", "--num-ops", str(requested), "--frequency", "2GHz",
        "--name", "arithmetic", "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
    ]) == 0
    records = [json.loads(line) for line in (tmp_path / "arithmetic" / "benchmarks.jsonl").read_text().splitlines()]
    assert records[0]["num_ops"] == operations
    assert records[0]["performance_gops"] == pytest.approx(operations * 100 / 0.0025 / 1e9)


@pytest.mark.parametrize("test_type", ["arithmetic", "memory", "roofline", "mixed", "memory_sweep"])
def test_cli_skips_incompatible_isa_and_generates_supported_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_type: str
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    monkeypatch.setattr("carm_roofline.benchmark.suites.memory_sweep.NUM_SWEEP_POINTS", 2)

    assert main(
        [
            "benchmark", "--isa", "x86_amx", "x86_avx512", "--test", test_type,
            "--data-type", "f32", "--instruction", "fma", "--mem-target", "L1",
            "--ai-range", "4", "4", "--ai-points", "1",
            "--frequency", "2GHz", "--name", "compatibility",
            "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
        ]
    ) == 0
    records = [
        json.loads(line)
        for line in (tmp_path / "compatibility" / "benchmarks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert records
    assert {record["isa"] for record in records} == {"avx512"}


@pytest.mark.parametrize("test_type", ["arithmetic", "memory", "roofline", "mixed", "memory_sweep"])
def test_cli_reports_when_no_isa_supports_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_type: str
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    error_output = io.StringIO()
    monkeypatch.setattr(output_utils, "_console_err", Console(file=error_output, width=160, theme=output_utils._theme))
    monkeypatch.setattr("carm_roofline.benchmark.suites.memory_sweep.NUM_SWEEP_POINTS", 2)
    assert main(
        [
            "benchmark", "--isa", "x86_amx", "--test", test_type, "--data-type", "f32",
            "--instruction", "fma", "--mem-target", "L1", "--frequency", "2GHz",
            "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
        ]
    ) == 1
    assert "No benchmarks can be generated" in error_output.getvalue()
    assert "bf16: fma, ld, st" in error_output.getvalue()
    assert "i8: fma, ld, st" in error_output.getvalue()
    assert "--data-type" in error_output.getvalue()
    assert "--instruction" in error_output.getvalue()


def test_cli_default_amx_request_reports_supported_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    error_output = io.StringIO()
    monkeypatch.setattr(output_utils, "_console_err", Console(file=error_output, width=160, theme=output_utils._theme))
    assert main(["benchmark", "--isa", "x86_amx"]) == 1
    message = error_output.getvalue()
    assert "bf16: fma, ld, st" in message
    assert "i8: fma, ld, st" in message
    assert "--data-type" in message
    assert "--instruction" in message


@pytest.mark.parametrize(
    ("isa", "data_type", "expected", "absent"),
    [
        ("x86_amx", "bf16", "CARM_BENCH_AMX_BASE", "CARM_BENCH_AMX_FP16"),
        ("x86_amx_fp16", "f16", "CARM_BENCH_AMX_FP16", "CARM_BENCH_AMX_BASE"),
    ],
)
@pytest.mark.parametrize("test_type", ["arithmetic", "memory", "mixed"])
def test_cli_amx_runtime_requirements_follow_generated_specs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isa: str, data_type: str, expected: str, absent: str, test_type: str
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)

    def measure(context, binary_path, specs, on_benchmarks_complete=None):
        specs = list(specs)
        renamed = [replace(spec, function_name=f"renamed_{index}") for index, spec in enumerate(specs)]
        header = render_microbenchmark_header(renamed)
        assert f"#define {expected} 1" in header
        assert f"#define {absent} 1" not in header
        return _fake_measure(context, binary_path, specs, on_benchmarks_complete)

    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", measure)
    assert main([
        "benchmark", "--isa", isa, "--test", test_type, "--data-type", data_type,
        "--instruction", "fma", "--mem-target", "L1", "--frequency", "2GHz",
        "--ai-range", "4", "4", "--ai-points", "1",
        "--name", "requirements", "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
    ]) == 0


@pytest.mark.parametrize(("ratio", "first_size"), [("2:1", 3072), ("4:1", None)])
def test_cli_amx_sweep_uses_actual_size_and_skips_small_points(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ratio: str, first_size: int | None
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    monkeypatch.setattr("carm_roofline.benchmark.suites.memory_sweep.NUM_SWEEP_POINTS", 2)
    warnings: list[str] = []
    monkeypatch.setattr("carm_roofline.benchmark.suites.memory_sweep.warn", warnings.append)
    assert main([
        "benchmark", "--isa", "x86_amx", "x86_avx512", "--test", "memory_sweep",
        "--data-type", "bf16", "f32", "--ld-st-ratio", ratio, "--frequency", "2GHz",
        "--name", "sweep-sizes", "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
    ]) == 0
    records = [
        json.loads(line)
        for line in (tmp_path / "sweep-sizes" / "benchmarks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    amx = [record for record in records if record["isa"] == "amx"]
    assert any(record["isa"] == "avx512" for record in records)
    if first_size is None:
        assert len(amx) == 1
        assert any("Skipping memory sweep point 0" in warning for warning in warnings)
    else:
        assert len(amx) == 2
        assert amx[0]["working_set_bytes"] == first_size
        assert amx[0]["bandwidth_gbps"] == pytest.approx(first_size * 100 / 0.0025 / 1e9)


def test_cli_memory_sweep_skips_unsupported_data_types(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    monkeypatch.setattr("carm_roofline.benchmark.suites.memory_sweep.NUM_SWEEP_POINTS", 2)
    assert main(
        [
            "benchmark", "--isa", "x86_amx", "--test", "memory_sweep", "--data-type", "f32", "bf16",
            "--frequency", "2GHz", "--name", "sweep", "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
        ]
    ) == 0
    records = [json.loads(line) for line in (tmp_path / "sweep" / "benchmarks.jsonl").read_text().splitlines()]
    assert records
    assert {record["data_type"] for record in records} == {"bf16"}



def test_cli_mixed_skips_working_set_smaller_than_one_pattern(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    warnings: list[str] = []
    monkeypatch.setattr("carm_roofline.benchmark.suites.mixed.warn", warnings.append)
    assert main([
        "benchmark", "--isa", "x86_amx", "--test", "mixed", "--data-type", "bf16",
        "--instruction", "fma", "--mem-target", "L1", "L2", "--mem-test-sizes", "1KiB", "6KiB",
        "--ai-range", "1", "1", "--ai-points", "1", "--frequency", "2GHz",
        "--name", "mixed-sizes", "--output-dir", str(tmp_path), "--output-fmt", "jsonl",
    ]) == 0
    records = [
        json.loads(line)
        for line in (tmp_path / "mixed-sizes" / "benchmarks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {record["memory_level_name"] for record in records} == {"L2"}
    assert any("Skipping mixed operation" in warning and "cannot generate mixed benchmark" in warning for warning in warnings)


def test_cli_memory_benchmark_uses_topology_and_computes_bandwidth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    topology_config = tmp_path / "topology.toml"
    topology_config.write_text(
        'total_cpus = 2\nsmt_degree = 1\ncpu_offset = 0\n'
        '[[cache_levels]]\nlevel = 1\ninstances = 2\nsize = "32KiB"\nlayout = "single"\n'
        '[[cache_levels]]\nlevel = 2\ninstances = 1\nsize = "8MiB"\nlayout = "auto"\n',
        encoding="utf-8",
    )
    output_dir = tmp_path / "results"

    assert main(
        [
            "benchmark",
            "--isa",
            "x86_sse",
            "--test",
            "memory",
            "--mem-target",
            "L1",
            "--mem-test-sizes",
            "16KiB",
            "--mem-layouts",
            "split",
            "auto",
            "--ld-st-ratio",
            "1:0",
            "--topology-config",
            str(topology_config),
            "--frequency",
            "2GHz",
            "--name",
            "e2e-memory",
            "--output-dir",
            str(output_dir),
            "--output-fmt",
            "jsonl",
        ]
    ) == 0

    path = output_dir / "e2e-memory" / "benchmarks.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    record = records[0]
    assert record["memory_level_name"] == "L1"
    assert record["load_store_ratio"] == "1:0"
    assert record["size_per_thread_bytes"] == 16 * 1024
    assert record["layout_mode"] == "split"
    assert record["repetitions"] == 100
    expected_bandwidth_gbps = 16 * 1024 * 100 / 0.0025 / 1e9
    assert record["bandwidth_gbps"] == pytest.approx(expected_bandwidth_gbps)


@pytest.fixture
def linux_hybrid_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> io.StringIO:
    """A hybrid machine whose inherited mask excludes one P-core sibling."""
    topology = MemoryTopology(tmp_path)
    all_cpus = frozenset({0, 1, 2, 3, 5, 7})
    for core_id, siblings, size in (
        (0, frozenset({0, 5}), 48),
        (1, frozenset({2, 7}), 48),
        (2, frozenset({1}), 32),
        (3, frozenset({3}), 32),
    ):
        cache = CacheDescriptor(1, CacheType.DATA, Bytes(size * 1024), 8, 64, Bytes(64), siblings)
        for cpu in siblings:
            topology.cpus[cpu] = LogicalCPU(cpu, 0, core_id, siblings, all_cpus, [cache])
    topology.packages = {0: sorted(all_cpus)}
    topology._levels = []
    topology._finalize()
    topology.memory_layouts = (AutoMemoryLayout.auto,) * len(topology._levels)
    detected = replace(_detected_architecture(), memory_topology=topology)
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: detected)
    monkeypatch.setattr(
        detect_module,
        "detect_linux_core_types",
        lambda: {1: CoreType.EFFICIENCY, 2: CoreType.PERFORMANCE, 3: CoreType.EFFICIENCY,
                 5: CoreType.PERFORMANCE, 7: CoreType.PERFORMANCE},
    )
    monkeypatch.setattr(carm_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(carm_module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    errors = io.StringIO()
    monkeypatch.setattr(output_utils, "_console_err", Console(file=errors, width=200, theme=output_utils._theme))
    return errors


def _hybrid_memory_args(output_dir: Path, preference: str, *threads: str) -> list[str]:
    return [
        "benchmark", "--isa", "x86_sse", "--test", "memory", "--data-type", "f32", "f64",
        "--ld-st-ratio", "1:0", "--mem-target", "L1", "--threads", *threads,
        "--core-preference", preference, "--frequency", "2GHz", "--name", preference,
        "--output-dir", str(output_dir), "--output-fmt", "jsonl",
    ]


@pytest.mark.parametrize(
    ("preference", "threads", "expected"),
    [
        ("performance", ("2", "3", "5"), {
            2: ([2, 5], 36 * 1024),
            3: ([1, 2, 5], 24 * 1024),
            5: ([1, 2, 3, 5, 7], 18 * 1024),
        }),
        ("efficiency", ("2",), {2: ([1, 3], 24 * 1024)}),
    ],
)
def test_cli_linux_core_preference_affinity_and_memory(
    linux_hybrid_cli: io.StringIO, tmp_path: Path, preference: str,
    threads: tuple[str, ...], expected: dict[int, tuple[list[int], int]],
) -> None:
    output_dir = tmp_path / preference
    assert main(_hybrid_memory_args(output_dir, preference, *threads)) == 0, linux_hybrid_cli.getvalue()
    path = output_dir / preference / "benchmarks.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {(record["num_threads"], record["data_type"]) for record in records} == {
        (count, data_type) for count in expected for data_type in ("f32", "f64")
    }
    for record in records:
        affinity, size = expected[record["num_threads"]]
        assert record["thread_affinity"] == affinity
        assert record["size_per_thread_bytes"] == size
    warnings = linux_hybrid_cli.getvalue()
    for count in expected:
        prefix = f"Requested {count} benchmark threads exceed the 2 available {preference} cores."
        assert warnings.count(prefix) == (1 if count > 2 else 0)
    if preference == "performance":
        assert "The 1 excess threads will use other cores first, then available SMT siblings." in warnings
        assert "The 3 excess threads will use other cores first, then available SMT siblings." in warnings

def test_cli_reports_available_physical_core_counts_only_for_preference(
    linux_hybrid_cli: io.StringIO, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(architecture_module, "detail", messages.append)
    args = _hybrid_memory_args(tmp_path / "with-preference", "performance", "1")
    assert main(args) == 0, linux_hybrid_cli.getvalue()
    report = next(message for message in messages if "Auto-detected architecture parameters" in message)
    assert "available_physical_cores_by_type" in report
    assert "performance: 2" in report
    assert "efficiency: 2" in report

    messages.clear()
    monkeypatch.setattr(detect_module, "detect_linux_core_types", lambda: pytest.fail("unexpected core probe"))
    args = _hybrid_memory_args(tmp_path / "without-preference", "performance", "1")
    preference_index = args.index("--core-preference")
    del args[preference_index : preference_index + 2]
    assert main(args) == 0, linux_hybrid_cli.getvalue()
    report = next(message for message in messages if "Auto-detected architecture parameters" in message)
    assert "available_physical_cores_by_type" not in report



@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unknown", "No available performance cores for --core-preference"),
        ("too-many", "Requested 6 benchmark threads, but only 5 logical CPUs are available with --core-preference"),
        ("simulator", "--core-preference cannot be used with --sim-cmd"),
    ],
)
def test_cli_linux_core_preference_errors(
    linux_hybrid_cli: io.StringIO, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, message: str,
) -> None:
    if case == "unknown":
        monkeypatch.setattr(detect_module, "detect_linux_core_types", lambda: {})
    args = _hybrid_memory_args(tmp_path / case, "performance", *("3", "6") if case == "too-many" else ("1",))
    if case == "simulator":
        args += ["--sim-cmd", "echo {binary}"]
    assert main(args) == 1
    output = linux_hybrid_cli.getvalue()
    assert message in output
    if case == "too-many":
        assert "benchmark threads exceed" not in output


@pytest.mark.parametrize(
    ("test_type", "extra_args"),
    [
        ("arithmetic", ["--instruction", "add", "--num-ops", "128"]),
        ("mixed", ["--ai-range", "1", "4", "--ai-points", "2", "--arith-mem-ratio", "1:2"]),
    ],
)
def test_cli_benchmark_dry_run_retains_artifacts_without_execution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    test_type: str,
    extra_args: list[str],
) -> None:
    retained_workspaces: list[Path] = []
    request.addfinalizer(
        lambda: shutil.rmtree(retained_workspaces[0], ignore_errors=True) if retained_workspaces else None
    )
    original_mkdtemp = tempfile.mkdtemp

    def retain_workspace(prefix: str) -> str:
        workspace = original_mkdtemp(prefix=prefix)
        retained_workspaces.append(Path(workspace))
        return workspace

    monkeypatch.setattr(tempfile, "mkdtemp", retain_workspace)
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(
        benchmark_interface,
        "compile_test_bench",
        lambda *_args, **_kwargs: pytest.fail("dry-run must not compile"),
    )
    monkeypatch.setattr(
        benchmark_interface,
        "run_microbenchmarks",
        lambda *_args, **_kwargs: pytest.fail("dry-run must not execute benchmarks"),
    )

    assert main(
        [
            "benchmark",
            "--isa",
            "x86_sse",
            "--test",
            test_type,
            "--verbose",
            "3",
            "--frequency",
            "2GHz",
            "--name",
            f"dry-run-{test_type}",
            "--dry-run",
            "--keep-artifacts",
            "--output-dir",
            str(tmp_path),
            *extra_args,
        ]
    ) == 0
    assert len(retained_workspaces) == 1
    assert retained_workspaces[0].is_dir()
    assert (retained_workspaces[0] / "microbenchmarks.h").is_file()
    assert not (retained_workspaces[0] / "benchmark").exists()
    assert not (tmp_path / f"dry-run-{test_type}" / "benchmarks.jsonl").exists()


def test_cli_compiler_and_simulator_execute_generated_benchmark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    compiler = tmp_path / "test-compiler"
    compiler.write_text(
        "#!/bin/sh\n"
        "while [ \"$1\" != \"-o\" ]; do shift; done\n"
        "shift\n"
        "cat > \"$1\" <<'EOF'\n"
        "#!/bin/sh\n"
        "printf '%s\\n' 'sse_arith_add_f32_t1, 2.5, 100'\n"
        "EOF\n"
        "chmod +x \"$1\"\n",
        encoding="utf-8",
    )
    compiler.chmod(0o755)
    simulator = tmp_path / "test-simulator"
    simulator.write_text("#!/bin/sh\nexec \"$@\"\n", encoding="utf-8")
    simulator.chmod(0o755)
    output_dir = tmp_path / "simulated-results"

    assert main(
        [
            "benchmark",
            "--isa",
            "x86_sse",
            "--test",
            "arithmetic",
            "--instruction",
            "add",
            "--data-type",
            "f32",
            "--threads",
            "1",
            "--num-ops",
            "128",
            "--frequency",
            "2GHz",
            "--compiler",
            str(compiler),
            "--sim-cmd",
            f"{simulator} {{binary}}",
            "--name",
            "simulated-arithmetic",
            "--output-dir",
            str(output_dir),
            "--output-fmt",
            "jsonl",
        ]
    ) == 0

    result_path = output_dir / "simulated-arithmetic" / "benchmarks.jsonl"
    records = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["name"] == "sse_arith_add_f32_t1"
    assert records[0]["repetitions"] == 100

def test_cli_memory_sweep_emits_ordered_measurements(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    output_dir = tmp_path / "results"

    assert main(
        [
            "benchmark",
            "--isa",
            "x86_sse",
            "--test",
            "memory_sweep",
            "--ld-st-ratio",
            "1:0",
            "--data-type",
            "f32",
            "--frequency",
            "2GHz",
            "--name",
            "e2e-memory-sweep",
            "--output-dir",
            str(output_dir),
            "--output-fmt",
            "jsonl",
        ]
    ) == 0

    result_path = output_dir / "e2e-memory-sweep" / "benchmarks.jsonl"
    records = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) > 1
    working_sets = [record["working_set_bytes"] for record in records]
    assert working_sets == sorted(set(working_sets))
    assert working_sets[0] == pytest.approx(0.1 * 32 * 1024, rel=0.01)
    assert working_sets[-1] == pytest.approx(32 * 256 * 1024, rel=1e-6)
    for record in records:
        expected_bandwidth = (
            record["working_set_bytes"] * record["repetitions"] / record["time_seconds"] / 1e9
        )
        assert record["bandwidth_gbps"] == pytest.approx(expected_bandwidth)

def test_cli_roofline_writes_all_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(architecture_module, "detect_for_isa", lambda _isa, threads: _detected_architecture())
    monkeypatch.setattr(benchmark_interface, "compile_test_bench", _fake_compile)
    monkeypatch.setattr(benchmark_interface, "run_microbenchmarks", _fake_measure)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    table_output = io.StringIO()
    monkeypatch.setattr(
        output_utils, "_console_out", Console(file=table_output, theme=output_utils._theme, width=160, markup=False)
    )
    output_dir = tmp_path / "results"
    assert main(
        [
            "benchmark",
            "--isa",
            "x86_sse",
            "--test",
            "roofline",
            "--mem-target",
            "L1",
            "--mem-test-sizes",
            "16KiB",
            "--instruction",
            "add",
            "--ai-range",
            "1",
            "1",
            "--ai-points",
            "1",
            "--frequency",
            "2GHz",
            "--verbose",
            "2",
            "--name",
            "e2e-roofline",
            "--output-dir",
            str(output_dir),
            "--output-fmt",
            "jsonl",
            "csv",
            "table",
            "plot",
        ]
    ) == 0
    rendered_table = table_output.getvalue()
    assert "sse" in rendered_table
    assert "L1" in rendered_table
    assert "MB/s" in rendered_table

    jsonl_path = output_dir / "e2e-roofline" / "benchmarks.jsonl"
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert records
    assert {record["type"] for record in records} == {"arithmetic", "memory"}
    csv_path = output_dir / "roofline" / "e2e-roofline_roofline.csv"
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        csv_rows = list(csv.reader(csv_file))
    assert csv_rows[1][0] == "Date"
    assert any(row and row[0] for row in csv_rows[2:])
    plot_path = output_dir / "roofline" / "roofline.png"
    assert plot_path.is_file()
    with Image.open(plot_path) as image:
        assert image.width > 1 and image.height > 1
        colors = image.convert("RGB").getcolors(maxcolors=1_000_000)
        assert colors is not None
        assert len(colors) > 1
