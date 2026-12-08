"""Read-only author verification; write only independent reviewer evidence."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
OUTPUT = HERE
AUTHOR = HERE.parent
REPO = AUTHOR.parents[4]
PIN = "485185d749c951c0359593086f1cef518791a56e29979b8d716668296b902152"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def loads(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key: " + key)
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=pairs)


def save(name, obj):
    with (OUTPUT / name).open("x") as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def capture(name, command, cwd, input_paths):
    original = {str(p): digest(p.read_bytes()) for p in input_paths}
    plan = {
        "command": command,
        "cwd": str(cwd),
        "input_sha256": original,
        "scope": "actual host static verification, not a fitter/JAX/AD process",
    }
    save(name + "-start.json", plan)
    start = time.monotonic_ns()
    with (
        (OUTPUT / (name + ".stdout")).open("xb") as out,
        (OUTPUT / (name + ".stderr")).open("xb") as err,
    ):
        child = subprocess.run(
            command,
            cwd=cwd,
            stdout=out,
            stderr=err,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            timeout=180,
        )
    result = {
        "returncode": child.returncode,
        "elapsed_ns": time.monotonic_ns() - start,
        "inputs_unchanged": all(
            digest(Path(p).read_bytes()) == h for p, h in original.items()
        ),
        "stdout_sha256": digest((OUTPUT / (name + ".stdout")).read_bytes()),
        "stderr_sha256": digest((OUTPUT / (name + ".stderr")).read_bytes()),
    }
    save(name + "-exit.json", result)
    assert result["inputs_unchanged"]
    assert child.returncode == 0, name
    return result


def main():
    manifest_bytes = (AUTHOR / "author-manifest.json").read_bytes()
    assert digest(manifest_bytes) == PIN
    manifest = loads(manifest_bytes)
    actual_author_paths = {
        str(p.relative_to(AUTHOR))
        for p in AUTHOR.rglob("*")
        if p.is_file()
        and not p.is_relative_to(HERE)
        and p.name != "author-manifest.json"
    }
    assert actual_author_paths == set(manifest["files"])
    for name, desc in manifest["files"].items():
        p = AUTHOR / name
        assert not p.is_symlink()
        data = p.read_bytes()
        assert len(data) == desc["bytes"] and digest(data) == desc["sha256"], name
    for name, sha in manifest["protected_contract_inputs"].items():
        assert digest((REPO / name).read_bytes()) == sha, name
    archive = loads((AUTHOR / "archive-manifest.json").read_bytes())
    with tarfile.open(AUTHOR / "author-runs.tar.gz", "r:gz") as tf:
        entries = tf.getmembers()
        assert all(
            m.isfile()
            and not PurePosixPath(m.name).is_absolute()
            and ".." not in PurePosixPath(m.name).parts
            for m in entries
        )
        assert len({m.name for m in entries}) == len(entries)
        assert {m.name for m in entries} == set(archive["members"])
        members = {}
        for m in entries:
            stream = tf.extractfile(m)
            assert stream is not None
            data = stream.read()
            desc = archive["members"][m.name]
            assert len(data) == desc["bytes"] and digest(data) == desc["sha256"], m.name
            members[m.name] = data
    runs = sorted({name.split("/")[1] for name in members})
    history = []
    for run in runs:
        prefix = "runs/" + run + "/"
        start = loads(members[prefix + "start.json"])
        end = loads(members[prefix + "exit.json"])
        for name, sha in start["inputs"].items():
            assert digest(members[prefix + "before/" + name]) == sha
        assert end["inputs_unchanged"] is True
        for stream in ("stdout", "stderr"):
            assert digest(members[prefix + stream + ".txt"]) == end[stream + "_sha256"]
        history.append(
            {
                "run": run,
                "returncode": end["returncode"],
                "input_count": len(start["inputs"]),
                "record_bindings_verified": True,
            }
        )
    assert [r["returncode"] for r in history] == [1, 0, 1, 0, 0, 0, 0]
    sandbox = Path(
        tempfile.mkdtemp(
            prefix="a2-representability-independent-", dir=os.environ["TMPDIR"]
        )
    )
    before = sandbox / "before"
    before.mkdir()
    source_prefix = "runs/06-author-exercise/before/"
    paths = []
    for name, data in members.items():
        if name.startswith(source_prefix):
            path = before / name[len(source_prefix) :]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            paths.append(path)
    for filename in ("builder.py", "reader.py", "test_gate.py", "exercise.py"):
        assert (before / filename).read_bytes() == (AUTHOR / filename).read_bytes(), (
            filename
        )
    baseline = {
        "author_manifest_sha256": PIN,
        "author_files_verified": len(manifest["files"]),
        "archive_members_verified": len(entries),
        "contract_pins_verified": len(manifest["protected_contract_inputs"]),
        "historical_runs": history,
        "sandbox": str(sandbox),
        "additional_normative_inputs": {
            "packet-notes.md": digest((before / "inputs/packet-notes.md").read_bytes()),
            "approved_plan": digest(
                (before / "inputs/a2-fit-stacked-representability-plan.md").read_bytes()
            ),
        },
    }
    save("initial-integrity.json", baseline)
    tests = capture(
        "author-tests-replay",
        [
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "--extra",
            "dev",
            "python",
            "-B",
            str(before / "test_gate.py"),
            "-v",
        ],
        REPO,
        paths,
    )
    exercise = capture(
        "author-exercise-replay",
        [
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "--extra",
            "dev",
            "python",
            "-B",
            str(before / "exercise.py"),
        ],
        REPO,
        paths,
    )
    outputs = {}
    prefix = "runs/06-author-exercise/outputs/"
    expected = {
        name[len(prefix) :]: data
        for name, data in members.items()
        if name.startswith(prefix)
    }
    assert {p.name for p in (sandbox / "outputs").iterdir()} == set(expected)
    for name, old in expected.items():
        actual = (sandbox / "outputs" / name).read_bytes()
        assert actual == old, name
        outputs[name] = {
            "bytes": len(actual),
            "sha256": digest(actual),
            "exact_replay": True,
        }
    assert len(outputs) == 6
    # The author archive already durably retains identical replay inputs/outputs.
    save(
        "replay-results.json",
        {
            "tests": tests,
            "exercise": exercise,
            "outputs": outputs,
            "durable_replay_source": "author-runs.tar.gz#runs/06-author-exercise/",
            "sandbox_is_disposable": True,
        },
    )
    for name, desc in manifest["files"].items():
        assert digest((AUTHOR / name).read_bytes()) == desc["sha256"]
    print(json.dumps({"integrity": baseline, "replayed_outputs": outputs}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        name = sys.argv[1]
        assert name and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name)
        OUTPUT = HERE / name
        OUTPUT.mkdir(exist_ok=False)
    main()
