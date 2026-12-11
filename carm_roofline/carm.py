#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
from __future__ import annotations

import argparse
import platform
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import argcomplete
from rich_argparse import RichHelpFormatter

from carm_roofline.architecture.architecture import Architecture
from carm_roofline.arguments import InsertsArguments, TopLevelHelpFormatter
from carm_roofline.benchmark.benchmarking import Benchmarking
from carm_roofline.core import UserError
from carm_roofline.exec_interface import ExecutionInterface
from carm_roofline.gui.config import GUIConfig
from carm_roofline.output_utils import configure_verbosity, debug, detail, error, info, warn
from carm_roofline.profiling.config import ProfileConfig
from carm_roofline.results_paths import default_results_root
from carm_roofline.run_config import RunConfig

RichHelpFormatter.styles.update(
    {
        "argparse.args": "bold cyan",
        "argparse.prog": "bold cyan",
        "argparse.argument": "bold yellow",
        "argparse.groups": "bold green",
        "argparse.metavar": "cyan",
    }
)


def _handle_benchmark(args: argparse.Namespace) -> int:
    from carm_roofline.architecture import (
        generate_run_name,
        set_execution_interface,
        signature_from_architecture,
        write_machine_json,
    )
    from carm_roofline.architecture.frequency import maybe_set_cpu_frequency
    from carm_roofline.benchmark.interface import run_full_benchmark
    from carm_roofline.benchmark.output import output_benchmark_results
    from carm_roofline.context import CARMContext

    progress = _progress_emitter(args.progress_format)
    if progress is not None:
        progress({"event": "stage", "stage": "initializing"})

    configure_verbosity(args.verbose)
    args_str = ", ".join(f"{k}={v}" for k, v in vars(args).items() if v is not None)
    debug(f"parsed benchmark arguments: {args_str}")

    # Handle --emit-config early (before expensive benchmark initialization)
    if args.emit_config:
        from carm_roofline.architecture.config import emit_template_toml

        try:
            emit_template_toml(Path(args.emit_config))
            info(f"Generated template TOML configuration: {args.emit_config}")
            if progress is not None:
                progress({"event": "complete"})
            return 0
        except OSError as e:
            raise OSError(f"Failed to write template config: {e}") from e

    # --set-frequency requires --frequency; warn and disable when missing
    if args.set_frequency and args.frequency is None:
        warn("--set-frequency requires --frequency <value>; no frequency specified, skipping frequency set.")
        args.set_frequency = False
    exec_iface = ExecutionInterface(args)
    benchmarking = Benchmarking(args)
    if benchmarking.core_preference is not None:
        if not exec_iface.is_native():
            raise UserError("--core-preference cannot be used with --sim-cmd")
        system, machine = platform.system(), platform.machine().lower()
        if not (
            (system == "Darwin" and machine in ("arm64", "aarch64"))
            or (system == "Linux" and machine in ("x86_64", "amd64"))
        ):
            raise UserError("--core-preference requires Apple Silicon macOS or hybrid Intel x86-64 Linux")
    # Make exec_iface globally available for architecture feature detection
    set_execution_interface(exec_iface)
    architecture = Architecture(args)
    if benchmarking.core_preference is not None:
        from carm_roofline.benchmark.core_placement import resolve_core_placement

        architecture.core_placement = resolve_core_placement(
            benchmarking.core_preference, architecture, benchmarking.threads
        )
    signature = signature_from_architecture(architecture)
    if args.name is None:
        args.name = generate_run_name(signature)
    run_config = RunConfig(args)

    context = CARMContext(
        architecture=architecture,
        benchmarking=benchmarking,
        run_config=run_config,
        exec_interface=exec_iface,
    )
    with maybe_set_cpu_frequency(context):
        if progress is None:
            benchmark_suites = run_full_benchmark(context)
        else:
            benchmark_suites = run_full_benchmark(context, progress_callback=progress)

    if run_config.dry_run:
        detail("Dry run finished: benchmark code generated successfully.")
    else:
        if progress is not None:
            progress({"event": "stage", "stage": "writing"})
        write_machine_json(signature, run_config.output_dir / run_config.name)
        output_benchmark_results(context, benchmark_suites)
    if progress is not None:
        progress({"event": "complete"})
    return 0


def _progress_emitter(progress_format: str) -> Callable[[dict[str, object]], None] | None:
    """Return the JSONL progress writer when structured progress is selected."""
    if progress_format != "jsonl":
        return None

    import json

    def emit(event: dict[str, object]) -> None:
        sys.stderr.write(f"CARM_PROGRESS {json.dumps(event, separators=(',', ':'))}\n")
        sys.stderr.flush()

    return emit


def _handle_gui(args: argparse.Namespace) -> int:
    configure_verbosity(args.verbose)
    gui_config = GUIConfig(args)

    try:
        from carm_roofline.gui import run_app

        return run_app(gui_config)
    except ImportError:
        error('Failed to import GUI dependencies. Install optional GUI extras with: pip install "carm-roofline[gui]"')
        debug(str(traceback.format_exc()))
        return 1


def _handle_profile(args: argparse.Namespace) -> int:
    configure_verbosity(args.verbose)
    args_str = ", ".join(f"{k}={v}" for k, v in vars(args).items() if v is not None)
    debug(f"parsed profile arguments: {args_str}")

    from carm_roofline.profiling import profile_main

    config = ProfileConfig(args)
    return profile_main(config)


def _handle_convert(args: argparse.Namespace) -> int:
    from carm_roofline.conversion import ConversionOptions, convert

    summary = convert(
        ConversionOptions(
            input_path=args.input,
            from_format=args.from_format,
            to_format=args.to_format,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            allow_lossy=args.allow_lossy,
        )
    )
    for line in summary:
        sys.stdout.write(f"{line}\n")
    return 0


@dataclass
class SubParserInfo:
    name: str
    help_short: str
    help_long: str
    handler: Callable[[argparse.Namespace], int]
    arg_inserting_modules: Sequence[type[InsertsArguments]] = ()


SUBPARSERS = (
    SubParserInfo(
        name="benchmark",
        help_short="Run CARM benchmarks",
        help_long="Run benchmarks to construct the CARM or related metrics",
        handler=_handle_benchmark,
        arg_inserting_modules=(Architecture, Benchmarking, RunConfig, ExecutionInterface),
    ),
    SubParserInfo(
        name="gui",
        help_short="Launch GUI mode",
        help_long="Launch the interactive CARM GUI to plot rooflines and applications",
        handler=_handle_gui,
        arg_inserting_modules=(GUIConfig,),
    ),
    SubParserInfo(
        name="profile",
        help_short="Profile applications for CARM analysis",
        help_long="Profile instrumented applications to compute roofline metrics (AI, GFLOP/s, bandwidth). "
        "Supports MPI, threaded, and hybrid applications. "
        "Usage: carm profile [options] -- <command>",
        handler=_handle_profile,
        arg_inserting_modules=(ProfileConfig,),
    ),
    SubParserInfo(
        name="convert",
        help_short="Convert legacy CSV and CARM JSONL results",
        help_long="Convert result datasets between legacy CSV and GUI-visible JSONL",
        handler=_handle_convert,
    ),
)


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="carm",
        description="CARM: Cache-Aware Roofline Model benchmarking and visualization toolkit",
        formatter_class=TopLevelHelpFormatter,
        epilog="Run 'carm <command> --help' for command-specific options.",
    )

    subparsers = parser.add_subparsers(
        dest="mode",
        title="Commands",
        metavar="<COMMAND>",
    )

    for subparser in SUBPARSERS:
        sp = subparsers.add_parser(
            subparser.name,
            help=subparser.help_short,
            description=subparser.help_long,
            formatter_class=RichHelpFormatter,
        )
        sp.set_defaults(handler=subparser.handler)
        for module in subparser.arg_inserting_modules:
            module.insert_arguments(sp)
        if subparser.name == "benchmark":
            sp.add_argument(
                "--progress-format",
                choices=("rich", "jsonl"),
                default="rich",
                help="Progress display format (default: rich)",
            )

        if subparser.name == "convert":
            sp.add_argument("input", type=Path, help="Input CSV/JSONL file or directory")
            sp.add_argument("--from", dest="from_format", choices=("legacy-csv", "jsonl"), required=True)
            sp.add_argument("--to", dest="to_format", choices=("legacy-csv", "jsonl"), required=True)
            sp.add_argument(
                "--output-dir",
                type=Path,
                default=default_results_root(),
                help="Output directory (default: CARM user data directory)",
            )
            sp.add_argument("--overwrite", action="store_true", help="Replace existing output files")
            sp.add_argument("--dry-run", action="store_true", help="Validate and report output without writing")
            sp.add_argument("--allow-lossy", action="store_true", help="Allow supported lossy JSONL-to-CSV projections")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _create_parser()
    argcomplete.autocomplete(parser)

    if argv is None:
        argv = sys.argv[1:]

    if len(argv) == 0:
        parser.print_help()
        return 0

    args = parser.parse_args(args=argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 2

    handler = cast(Callable[[argparse.Namespace], int], args.handler)

    try:
        return handler(args)
    except UserError as e:
        progress = _progress_emitter(getattr(args, "progress_format", "rich"))
        if progress is not None and args.mode == "benchmark":
            progress({"event": "error", "message": str(e)})
        error(str(e))
        debug(str(traceback.format_exc()))
        return 1
    except Exception as e:
        progress = _progress_emitter(getattr(args, "progress_format", "rich"))
        if progress is not None and args.mode == "benchmark":
            progress({"event": "error", "message": f"{e.__class__.__name__}: {e}"})
        error(f"Unexpected error: {e.__class__.__name__}: {e}")
        debug(str(traceback.format_exc()))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
