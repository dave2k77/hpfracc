"""Capture copied-input STATIC checks; never executes a numerical worker."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PACKET = HERE.parent
PLAN = REPO / "docs/developer/a2-fit-stacked-representability-plan.md"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def capture(name, entry, arguments):
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise ValueError("unsafe run name")
    run = HERE / "runs" / name
    before = run / "before"
    before.mkdir(parents=True, exist_ok=False)
    inputs = before / "inputs"
    inputs.mkdir()
    pins = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", PLAN.read_text())
    assert len(pins) == 7
    for short, expected in pins:
        original = PACKET / short[7:] if short.startswith("packet/") else REPO / short
        assert digest(original) == expected, short
        shutil.copyfile(original, inputs / original.name)
    # Additional normative reading, not an eighth approval pin.
    shutil.copyfile(PACKET / "packet-notes.md", inputs / "packet-notes.md")
    shutil.copyfile(PLAN, inputs / PLAN.name)
    for filename in (
        "capture.py",
        "test_gate.py",
        "builder.py",
        "reader.py",
        "exercise.py",
        "schema_check.py",
    ):
        if (HERE / filename).exists():
            shutil.copyfile(HERE / filename, before / filename)
    if entry == "schema_check.py":
        assert len(arguments) == 1 and re.fullmatch(r"[a-z0-9-]+", arguments[0])
        source = HERE / "runs" / arguments[0] / "outputs"
        (before / "witnesses").mkdir()
        for filename in (
            "agreeing.json",
            "nonwinner-discordant.json",
            "agreeing-result-shape-probe.json",
            "inconsistent-result-shape-control.json",
            "resigned-intermediate-bound-control.json",
        ):
            shutil.copyfile(source / filename, before / "witnesses" / filename)
        arguments = []
    paths = sorted(p for p in before.rglob("*") if p.is_file())
    hashes = {str(p.relative_to(before)): digest(p) for p in paths}
    interpreter = os.environ.get("HPFRACC_STATIC_PYTHON", "python")
    command = [
        "uv",
        "run",
        "--frozen",
        interpreter,
        "-B",
        str(before / entry),
        *arguments,
    ]
    save(
        run / "start.json",
        {
            "label": "ACTUAL HOST STATIC-CHECK PROCESS; NOT FITTER/JAX/AD",
            "command": command,
            "cwd": str(REPO),
            "inputs": hashes,
            "captured_before_spawn": True,
            "head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip(),
            "git_index_sha256": hashlib.sha256(
                subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=REPO)
            ).hexdigest(),
        },
    )
    begin = time.monotonic_ns()
    with (run / "stdout.txt").open("xb") as out, (run / "stderr.txt").open("xb") as err:
        child = subprocess.run(
            command,
            cwd=REPO,
            stdout=out,
            stderr=err,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            timeout=180,
        )
    after = {str(p.relative_to(before)): digest(p) for p in paths}
    save(
        run / "exit.json",
        {
            "returncode": child.returncode,
            "elapsed_ns": time.monotonic_ns() - begin,
            "inputs_unchanged": after == hashes,
            "stdout_sha256": digest(run / "stdout.txt"),
            "stderr_sha256": digest(run / "stderr.txt"),
        },
    )
    print(
        json.dumps(
            {
                "run": str(run.relative_to(REPO)),
                "returncode": child.returncode,
                "inputs_unchanged": after == hashes,
            },
            sort_keys=True,
        )
    )
    print((run / "stdout.txt").read_text())
    print((run / "stderr.txt").read_text())
    assert after == hashes
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(capture(sys.argv[1], sys.argv[2], sys.argv[3:]))
