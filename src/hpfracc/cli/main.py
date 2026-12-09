"""Command-line interface for HPFRACC provenance, experiments, and validation."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hpfracc.config import (
    ExperimentConfig,
    current_provenance,
    run_experiment,
    verify_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``hpfracc`` CLI argument parser without importing JAX."""

    parser = argparse.ArgumentParser(
        prog="hpfracc",
        description=(
            "HPFRACC research software CLI for runtime provenance, "
            "reproducible experiments, manifest verification, and validation."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "info",
        help="Print JSON runtime provenance (package version, JAX backend, devices).",
    )

    run_parser = subparsers.add_parser(
        "run-experiment",
        help="Run a typed ExperimentConfig JSON specification and emit a manifest.",
    )
    run_parser.add_argument("config_path", help="Path to ExperimentConfig JSON file.")
    run_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for generated reports, plots, and default manifest.",
    )
    run_parser.add_argument(
        "--manifest-path",
        default=None,
        help="Optional explicit output path for the generated manifest JSON.",
    )
    run_parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating SVG plot artifacts alongside report outputs.",
    )

    verify_parser = subparsers.add_parser(
        "verify-manifest",
        help="Verify manifest config hash, provenance metadata, and artifact SHA-256.",
    )
    verify_parser.add_argument("manifest_path", help="Path to ExperimentManifest JSON.")
    verify_parser.add_argument(
        "--base-dir",
        default=None,
        help="Optional base directory for resolving relative artifact paths.",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Run built-in benchmark validation checks.",
    )
    validate_parser.add_argument(
        "--suite",
        choices=("numerical", "criticality", "inference", "scaling", "all"),
        default="all",
        help="Validation benchmark suite to execute (default: all).",
    )

    return parser


def _cmd_info() -> int:
    print(json.dumps(current_provenance().to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_run_experiment(args: argparse.Namespace) -> int:
    try:
        config = ExperimentConfig.load(args.config_path)
    except (OSError, ValueError, TypeError) as exc:
        print(
            json.dumps({"error": str(exc)}, indent=2),
            file=sys.stderr,
        )
        return 2

    resolved_manifest: str | None = args.manifest_path
    if resolved_manifest is None and args.output_dir is not None:
        resolved_manifest = str(Path(args.output_dir) / "manifest.json")

    try:
        manifest = run_experiment(
            config,
            output_dir=args.output_dir,
            manifest_path=resolved_manifest,
            write_plots=not bool(args.no_plots),
        )
    except (OSError, ValueError, TypeError) as exc:
        print(
            json.dumps({"error": str(exc)}, indent=2),
            file=sys.stderr,
        )
        return 2

    payload: dict[str, Any] = {
        "name": config.name,
        "workflow": config.workflow,
        "config_sha256": manifest.config_sha256,
        "manifest_path": resolved_manifest,
        "artifacts": manifest.artifacts,
        "summary": manifest.summary,
    }
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _cmd_verify_manifest(args: argparse.Namespace) -> int:
    try:
        report = verify_manifest(args.manifest_path, base_dir=args.base_dir)
    except (OSError, ValueError, TypeError) as exc:
        print(
            json.dumps({"valid": False, "error": str(exc)}, indent=2),
            file=sys.stderr,
        )
        return 2

    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["valid"] else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    suites = (
        ("numerical", "criticality", "inference", "scaling")
        if args.suite == "all"
        else (args.suite,)
    )
    overall_rc = 0
    for suite in suites:
        try:
            if suite == "numerical":
                from benchmarks.numerical.validation_summary import main as suite_main
            elif suite == "criticality":
                from benchmarks.criticality.regime_control import main as suite_main
            elif suite == "inference":
                from benchmarks.inference.suite import main as suite_main
            else:
                from benchmarks.scaling.suite import main as suite_main
        except ModuleNotFoundError as exc:
            print(
                f"Benchmark suite {suite!r} unavailable in this environment: {exc}",
                file=sys.stderr,
            )
            return 2
        rc = int(suite_main(["--check"]))
        if rc != 0:
            overall_rc = 1
    return overall_rc


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m hpfracc.cli`` and ``hp.cli.main``."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "run-experiment":
        return _cmd_run_experiment(args)
    if args.command == "verify-manifest":
        return _cmd_verify_manifest(args)
    if args.command == "validate":
        return _cmd_validate(args)
    parser.error(f"Unknown command: {args.command}")
    return 2
