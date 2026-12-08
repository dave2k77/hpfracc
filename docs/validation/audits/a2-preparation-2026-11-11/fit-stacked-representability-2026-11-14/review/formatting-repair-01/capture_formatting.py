"""Preserve and verify the single authorized formatting-only correction."""

import ast
import difflib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
AUTHOR = REVIEW.parent
PACKET = AUTHOR.parent
REPO = AUTHOR.parents[4]
LIVE = REVIEW / "review_structure.py"
APPROVAL = REPO / "docs/developer/a2-fit-stacked-correction-01.md"
APPROVAL_SHA = "ad54c47ffc2969ccda73dc546c8512098b4eb548fc5d02d3f8f4635c5d54949d"
OLD_SHA = "3438bc6bd5e111251e684478dc9cd96e26b3b07784aeb7f35bd8f40d9267758b"
BASELINES = {
    "fit-stacked-representability-2026-11-14/review/review_structure.py": OLD_SHA,
    "fit-stacked-representability-2026-11-14/review/"
    "resumption-delivery-manifest.json": (
        "9b58fd2b05d19c47674e3bcb571544ec76b61a641b63216ba33790b859c7cf02"
    ),
    "fit-stacked-semantics-proposal-2026-11-14/proposal-manifest.json": (
        "b3924455b32ba7e31d9d79c3ee0ae494ee8caf2914d224a808c39f687fc754e3"
    ),
    "fit-stacked-semantics-proposal-2026-11-14/review/review-manifest.json": (
        "d8c969574c4c6b736c2836cd62546ec68c893c3f95610d50dd57b37f5240f5e9"
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": digest(data)}


def load(path):
    return json.loads(path.read_bytes())


def save(name, obj):
    with (HERE / name).open("x") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def preserve():
    assert identity(APPROVAL)["sha256"] == APPROVAL_SHA
    for name, sha in BASELINES.items():
        assert identity(PACKET / name)["sha256"] == sha, name
    assert identity(AUTHOR / "author-manifest.json")["sha256"] == (
        "485185d749c951c0359593086f1cef518791a56e29979b8d716668296b902152"
    )
    manifest = load(AUTHOR / "author-manifest.json")
    for name, desc in manifest["files"].items():
        assert identity(AUTHOR / name) == desc, name
    for name, sha in manifest["protected_contract_inputs"].items():
        assert identity(REPO / name)["sha256"] == sha, name
    members = {}
    source_paths = {}
    for path in sorted(AUTHOR.rglob("*")):
        if path.is_relative_to(HERE):
            continue
        assert not path.is_symlink(), path
        if path.is_file():
            name = "AUTHOR/" + str(path.relative_to(AUTHOR))
            members[name] = path.read_bytes()
            source_paths[str(path.relative_to(REPO))] = identity(path)
    for name in manifest["protected_contract_inputs"]:
        path = REPO / name
        members["CONTRACTS/" + name] = path.read_bytes()
        source_paths[name] = identity(path)
    members["APPROVAL/a2-fit-stacked-correction-01.md"] = APPROVAL.read_bytes()
    for relative in BASELINES:
        path = PACKET / relative
        source_paths[str(path.relative_to(REPO))] = identity(path)
    archive = HERE / "pre-repair-evidence.tar.gz"
    with tarfile.open(archive, "x:gz") as tf:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            tf.addfile(info, io.BytesIO(data))
    preserved = {
        name: {"bytes": len(data), "sha256": digest(data)}
        for name, data in members.items()
    }
    with tarfile.open(archive) as tf:
        entries = tf.getmembers()
        assert len(entries) == len(members)
        assert {m.name for m in entries} == set(members)
        for member in entries:
            assert member.isfile()
            stream = tf.extractfile(member)
            assert stream is not None
            assert stream.read() == members[member.name]
    with (HERE / "review_structure.before.py.txt").open("xb") as stream:
        stream.write(LIVE.read_bytes())
    save(
        "pre-repair-snapshot.json",
        {
            "approval_sha256": APPROVAL_SHA,
            "archive": {"path": archive.name, **identity(archive)},
            "members": preserved,
            "protected_live_before": source_paths,
            "sole_allowed_live_delta": str(LIVE.relative_to(REPO)),
            "snapshot_verified_before_edit": True,
            "historical_manifest_policy": (
                "Resolve pre-repair helper references to archived old bytes. "
                "Do not rewrite old manifests or attach them to new live bytes."
            ),
        },
    )
    print(json.dumps({"preserved_members": len(members), "old_sha256": OLD_SHA}))


def capture(name, command, inputs):
    before = {str(p): identity(p) for p in inputs}
    save(
        name + "-plan.json",
        {
            "command": command,
            "cwd": str(REPO),
            "inputs": before,
            "approval_sha256": APPROVAL_SHA,
        },
    )
    begin = time.monotonic_ns()
    with (HERE / (name + ".stdout")).open("xb") as out:
        with (HERE / (name + ".stderr")).open("xb") as err:
            child = subprocess.run(
                command,
                cwd=REPO,
                stdout=out,
                stderr=err,
                timeout=180,
            )
    result = {
        "returncode": child.returncode,
        "elapsed_ns": time.monotonic_ns() - begin,
        "inputs_unchanged": all(identity(Path(p)) == d for p, d in before.items()),
        "stdout": identity(HERE / (name + ".stdout")),
        "stderr": identity(HERE / (name + ".stderr")),
    }
    save(name + "-result.json", result)
    assert result["inputs_unchanged"]
    return result


def verify():
    snapshot = load(HERE / "pre-repair-snapshot.json")
    assert identity(APPROVAL)["sha256"] == APPROVAL_SHA
    assert identity(HERE / snapshot["archive"]["path"]) == {
        k: snapshot["archive"][k] for k in ("bytes", "sha256")
    }
    before = (HERE / "review_structure.before.py.txt").read_bytes()
    after = LIVE.read_bytes()
    assert digest(before) == OLD_SHA
    old_line = (
        b'                {"filename": filename, "root_and_route_bodies": '
        b'len(witness["artifacts"])}\n'
    )
    new_lines = (
        b"                {\n"
        b'                    "filename": filename,\n'
        b'                    "root_and_route_bodies": len(witness["artifacts"]),\n'
        b"                }\n"
    )
    assert before.count(old_line) == 1
    assert after == before.replace(old_line, new_lines, 1)
    old_ast = ast.dump(ast.parse(before), include_attributes=False)
    new_ast = ast.dump(ast.parse(after), include_attributes=False)
    assert old_ast == new_ast
    with (HERE / "review_structure.after.py.txt").open("xb") as stream:
        stream.write(after)
    delta = "".join(
        difflib.unified_diff(
            before.decode().splitlines(keepends=True),
            after.decode().splitlines(keepends=True),
            fromfile="review_structure.before.py",
            tofile="review_structure.after.py",
        )
    )
    with (HERE / "formatting-only.diff").open("x") as stream:
        stream.write(delta)
    save(
        "ast-comparison.json",
        {
            "old_sha256": digest(before),
            "new_sha256": digest(after),
            "ast_equal_without_locations": True,
            "exact_authorized_replacement_only": True,
            "ast_dump_sha256": digest(old_ast.encode()),
        },
    )
    sandbox = Path(
        tempfile.mkdtemp(prefix="hpfracc-formatting-01-", dir=os.environ["TMPDIR"])
    )
    assert sandbox.stat().st_mode & 0o777 == 0o700
    copied = sandbox / "AUTHOR/review"
    copied.mkdir(parents=True)
    shutil.copyfile(LIVE, copied / "review_structure.py")
    shutil.copyfile(AUTHOR / "author-runs.tar.gz", copied.parent / "author-runs.tar.gz")
    original_report = REVIEW / "independent-structure-results.json"
    interpreter = load(original_report)["interpreter"]
    inputs = [
        copied / "review_structure.py",
        copied.parent / "author-runs.tar.gz",
        original_report,
    ]
    replay = capture(
        "corrected-structural-replay",
        [interpreter, "-B", str(copied / "review_structure.py")],
        inputs,
    )
    if replay["returncode"] != 0:
        raise SystemExit("STOP: structural replay failed; preserve for owner decision")
    result_path = copied / "independent-structure-results.json"
    assert result_path.read_bytes() == original_report.read_bytes()
    with (HERE / "corrected-structure-report.json").open("xb") as stream:
        stream.write(result_path.read_bytes())
    uv = ["uv", "run", "--frozen", "--no-sync", "--extra", "dev"]
    results = {"corrected-structural-replay": replay}
    checks = [
        ("scoped-lint", [*uv, "ruff", "check", str(LIVE), str(Path(__file__))]),
        ("repository-lint", [*uv, "ruff", "check", "."]),
        ("whitespace", ["git", "diff", "--check"]),
    ]
    for name, command in checks:
        results[name] = capture(name, command, [LIVE, Path(__file__)])
    changed = []
    for name, expected in snapshot["protected_live_before"].items():
        if identity(REPO / name) != expected:
            changed.append(name)
    assert changed == [snapshot["sole_allowed_live_delta"]]
    success = all(r["returncode"] == 0 for r in results.values())
    save(
        "author-verification.json",
        {
            "approval_sha256": APPROVAL_SHA,
            "old_sha256": digest(before),
            "new_sha256": digest(after),
            "ast_equal": True,
            "exact_report_bytes_unchanged": True,
            "actual_exits": {k: v["returncode"] for k, v in results.items()},
            "only_allowed_live_delta": changed,
            "all_scoped_checks_passed": success,
            "independent_review": "pending",
            "full_representability_gate_passed": False,
            "policy_adopted": False,
        },
    )
    print(json.dumps(load(HERE / "author-verification.json"), indent=2))
    if not success:
        raise SystemExit("STOP: verification failure; no further correction authorized")


if __name__ == "__main__":
    if sys.argv[1:] == ["preserve"]:
        preserve()
    elif sys.argv[1:] == ["verify"]:
        verify()
    else:
        raise SystemExit("expected preserve or verify")
