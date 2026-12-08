"""Preserve this author's run closure and verify an isolated static replay."""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    checks = HERE / "checks"
    checks.mkdir(exist_ok=False)
    summaries = []
    for run in sorted((HERE / "runs").iterdir()):
        before = run / "before"
        start = json.loads((run / "start.json").read_text())
        end = json.loads((run / "exit.json").read_text())
        for relative, expected in start["inputs"].items():
            assert digest(before / relative) == expected, (run.name, relative)
        assert digest(run / "stdout.txt") == end["stdout_sha256"]
        assert digest(run / "stderr.txt") == end["stderr_sha256"]
        assert end["inputs_unchanged"] is True
        summaries.append(
            {
                "run": run.name,
                "exit_code": end["returncode"],
                "pinned_files_verified": len(start["inputs"]),
            }
        )
    expected_exits = [1, 0, 1, 0, 0, 0, 0]
    assert [s["exit_code"] for s in summaries] == expected_exits
    save(HERE / "run-summary.json", summaries)
    scratch = Path(
        tempfile.mkdtemp(prefix="hpfracc-representability-", dir=os.environ["TMPDIR"])
    )
    before = scratch / "before"
    shutil.copytree(HERE / "runs/06-author-exercise/before", before)
    commands = []
    for name, filename, args in (
        ("portable-tests", "test_gate.py", ["-v"]),
        ("portable-exercise", "exercise.py", []),
    ):
        command = [
            "uv",
            "run",
            "--frozen",
            "python",
            "-B",
            str(before / filename),
            *args,
        ]
        with (
            (checks / (name + ".stdout")).open("xb") as out,
            (checks / (name + ".stderr")).open("xb") as err,
        ):
            child = subprocess.run(
                command,
                cwd=REPO,
                stdout=out,
                stderr=err,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                timeout=180,
            )
        commands.append({"command": command, "returncode": child.returncode})
        assert child.returncode == 0, name
    outputs = HERE / "runs/06-author-exercise/outputs"
    equality = {}
    for original in sorted(outputs.glob("*.json")):
        repeated = scratch / "outputs" / original.name
        assert original.read_bytes() == repeated.read_bytes(), original.name
        equality[original.name] = digest(original)
    assert len(equality) == 6
    source_match = {}
    for original in sorted((HERE / "runs/06-author-exercise/before").rglob("*")):
        if original.is_file():
            relative = original.relative_to(HERE / "runs/06-author-exercise/before")
            assert digest(original) == digest(before / relative)
            source_match[str(relative)] = digest(original)
    save(
        checks / "portable-replay.json",
        {
            "commands": commands,
            "exact_output_equality": equality,
            "source_readback": source_match,
            "scratch": str(scratch),
            "independent_review": False,
        },
    )
    files = sorted(p for p in (HERE / "runs").rglob("*") if p.is_file())
    assert not any(p.is_symlink() for p in (HERE / "runs").rglob("*"))
    inventory = {
        str(p.relative_to(HERE)): {"sha256": digest(p), "bytes": p.stat().st_size}
        for p in files
    }
    archive = HERE / "author-runs.tar.gz"
    with tarfile.open(archive, "x:gz") as stream:
        for path in files:
            stream.add(path, arcname=str(path.relative_to(HERE)), recursive=False)
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        assert {m.name for m in members} == set(inventory)
        assert len(members) == len(inventory)
        for member in members:
            assert member.isfile() and not Path(member.name).is_absolute()
            assert ".." not in Path(member.name).parts
            data = stream.extractfile(member).read()
            assert len(data) == inventory[member.name]["bytes"]
            assert hashlib.sha256(data).hexdigest() == inventory[member.name]["sha256"]
    save(
        HERE / "archive-manifest.json",
        {"archive": archive.name, "sha256": digest(archive), "members": inventory},
    )
    # Verified byte-preserving archival, not loss/removal of rejected evidence.
    # Keep prose snapshots inside the archive so MkDocs will not treat their
    # historical relative links as newly authored site pages.
    shutil.rmtree(HERE / "runs")
    print(
        json.dumps(
            {
                "verified_archive_members": len(inventory),
                "archive_sha256": digest(archive),
                "portable_outputs_identical": len(equality),
                "runs": summaries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
