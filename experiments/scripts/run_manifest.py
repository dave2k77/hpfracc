"""Run an ExperimentConfig JSON and write its report bundle and manifest."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from hpfracc.cli import main as cli_main

_EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path", help="Path to an ExperimentConfig JSON file.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Optional output directory (defaults to experiments/reports/<config_stem>)."
        ),
    )
    parser.add_argument(
        "--manifest-path",
        default=None,
        help=(
            "Optional manifest JSON path "
            "(defaults to experiments/manifests/<config_stem>.manifest.json)."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable SVG plot generation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config_path)
    stem = cfg_path.stem
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else str(_EXPERIMENTS_DIR / "reports" / stem)
    )
    manifest_path = (
        args.manifest_path
        if args.manifest_path is not None
        else str(_EXPERIMENTS_DIR / "manifests" / f"{stem}.manifest.json")
    )
    cli_args = [
        "run-experiment",
        str(cfg_path),
        "--output-dir",
        output_dir,
        "--manifest-path",
        manifest_path,
    ]
    if args.no_plots:
        cli_args.append("--no-plots")
    return cli_main(cli_args)


if __name__ == "__main__":
    raise SystemExit(main())
