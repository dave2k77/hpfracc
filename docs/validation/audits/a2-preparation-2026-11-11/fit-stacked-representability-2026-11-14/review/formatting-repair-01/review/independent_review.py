"""Independently verify the approved formatting-only repair; no numerical claims."""

import ast
import difflib
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

OUT = Path(__file__).resolve().parent
REPAIR = OUT.parent
PRIOR_REVIEW = REPAIR.parent
AUTHOR = PRIOR_REVIEW.parent
REPO = next(p for p in AUTHOR.parents if (p / ".git").exists())
EXPECTED_MANIFEST = "808dbe54b5fd104c9e50018b93aef7f11efb0414935377c11f239b6d9127ab19"
EXPECTED_AUTHOR = "485185d749c951c0359593086f1cef518791a56e29979b8d716668296b902152"
EXPECTED_OLD = "3438bc6bd5e111251e684478dc9cd96e26b3b07784aeb7f35bd8f40d9267758b"
EXPECTED_NEW = "c215d77b0ce8b9c7df5420bedac6b92337d978a3527a3e99f4953058e354b859"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(data):
    return {"bytes": len(data), "sha256": sha(data)}


def load(path):
    return json.loads(path.read_bytes())


def save(name, data):
    with (OUT / name).open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def safe_name(name):
    path = PurePosixPath(name)
    assert not path.is_absolute() and ".." not in path.parts, name
    assert "\\" not in name and str(path) == name, name


def archive_bytes(data, expected):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        entries = archive.getmembers()
        assert len(entries) == len(expected)
        assert len({m.name for m in entries}) == len(entries)
        assert {m.name for m in entries} == set(expected)
        result = {}
        for member in entries:
            safe_name(member.name)
            assert member.isfile(), member.name
            stream = archive.extractfile(member)
            assert stream is not None
            body = stream.read()
            assert identity(body) == expected[member.name], member.name
            result[member.name] = body
    return result


def command(name, argv, expected_exit, inputs):
    before = {str(p): identity(p.read_bytes()) for p in inputs}
    save(name + "-plan.json", {"argv": argv, "cwd": str(REPO), "inputs": before})
    start = time.monotonic_ns()
    with (OUT / (name + ".stdout")).open("xb") as stdout:
        with (OUT / (name + ".stderr")).open("xb") as stderr:
            child = subprocess.run(
                argv,
                cwd=REPO,
                stdout=stdout,
                stderr=stderr,
                timeout=180,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
    result = {
        "returncode": child.returncode,
        "expected_returncode": expected_exit,
        "elapsed_ns": time.monotonic_ns() - start,
        "inputs_unchanged": all(
            identity(Path(p).read_bytes()) == d for p, d in before.items()
        ),
        "stdout": identity((OUT / (name + ".stdout")).read_bytes()),
        "stderr": identity((OUT / (name + ".stderr")).read_bytes()),
    }
    save(name + "-result.json", result)
    assert result["inputs_unchanged"], name
    assert child.returncode == expected_exit, (name, child.returncode)
    return result


def main():
    repair_manifest_bytes = (REPAIR / "repair-manifest.json").read_bytes()
    assert sha(repair_manifest_bytes) == EXPECTED_MANIFEST
    repair_manifest = json.loads(repair_manifest_bytes)
    protected = {REPAIR / "repair-manifest.json": identity(repair_manifest_bytes)}
    for name, desc in repair_manifest["files"].items():
        safe_name(name)
        path = REPAIR / name
        assert not path.is_symlink() and identity(path.read_bytes()) == desc, name
        protected[path] = desc
    snapshot = load(REPAIR / "pre-repair-snapshot.json")
    saved_archive = (REPAIR / snapshot["archive"]["path"]).read_bytes()
    assert identity(saved_archive) == {
        k: snapshot["archive"][k] for k in ("bytes", "sha256")
    }
    members = archive_bytes(saved_archive, snapshot["members"])
    author_manifest_bytes = members["AUTHOR/author-manifest.json"]
    assert sha(author_manifest_bytes) == EXPECTED_AUTHOR
    author_manifest = json.loads(author_manifest_bytes)
    for name, desc in author_manifest["files"].items():
        assert identity(members["AUTHOR/" + name]) == desc, name
        assert identity((AUTHOR / name).read_bytes()) == desc, name
    assert (AUTHOR / "author-manifest.json").read_bytes() == author_manifest_bytes
    for name, expected in author_manifest["protected_contract_inputs"].items():
        assert sha(members["CONTRACTS/" + name]) == expected, name
        assert sha((REPO / name).read_bytes()) == expected, name
    archive_manifest = json.loads(members["AUTHOR/archive-manifest.json"])
    author_archive = members["AUTHOR/author-runs.tar.gz"]
    assert sha(author_archive) == archive_manifest["sha256"]
    nested = archive_bytes(author_archive, archive_manifest["members"])
    live_delta = []
    for name, desc in snapshot["protected_live_before"].items():
        path = REPO / name
        current = identity(path.read_bytes())
        if current != desc:
            live_delta.append(name)
        protected[path] = current
    assert live_delta == [snapshot["sole_allowed_live_delta"]]
    approval = members["APPROVAL/a2-fit-stacked-correction-01.md"]
    assert sha(approval) == snapshot["approval_sha256"]
    approval_live = REPO / "docs/developer/a2-fit-stacked-correction-01.md"
    assert approval_live.read_bytes() == approval
    protected[approval_live] = identity(approval)

    historical = json.loads(members["AUTHOR/review/resumption-delivery-manifest.json"])
    for name, desc in historical["files"].items():
        assert identity(members["AUTHOR/review/" + name]) == desc, name
    old = members["AUTHOR/review/review_structure.py"]
    new = (PRIOR_REVIEW / "review_structure.py").read_bytes()
    assert sha(old) == EXPECTED_OLD and sha(new) == EXPECTED_NEW
    assert old == (REPAIR / "review_structure.before.py.txt").read_bytes()
    assert new == (REPAIR / "review_structure.after.py.txt").read_bytes()
    old_lines = old.splitlines(keepends=True)
    replacement = (
        b"                {\n"
        b'                    "filename": filename,\n'
        b'                    "root_and_route_bodies": len(witness["artifacts"]),\n'
        b"                }\n"
    )
    assert len(old_lines[50].rstrip(b"\r\n")) == 90
    assert new == b"".join(old_lines[:50]) + replacement + b"".join(old_lines[51:])
    assert ast.dump(ast.parse(old), include_attributes=False) == ast.dump(
        ast.parse(new), include_attributes=False
    )
    diff = "".join(
        difflib.unified_diff(
            old.decode().splitlines(keepends=True),
            new.decode().splitlines(keepends=True),
            fromfile="review_structure.before.py",
            tofile="review_structure.after.py",
        )
    )
    assert diff.encode() == (REPAIR / "formatting-only.diff").read_bytes()

    previous_report = members["AUTHOR/review/independent-structure-results.json"]
    assert (
        previous_report
        == (PRIOR_REVIEW / "independent-structure-results.json").read_bytes()
    )
    assert previous_report == (REPAIR / "corrected-structure-report.json").read_bytes()
    for name in (
        "corrected-structural-replay",
        "scoped-lint",
        "repository-lint",
        "whitespace",
    ):
        plan = load(REPAIR / (name + "-plan.json"))
        result = load(REPAIR / (name + "-result.json"))
        assert result["returncode"] == 0 and result["inputs_unchanged"] is True
        assert result["elapsed_ns"] >= 0 and plan["approval_sha256"] == sha(approval)
        for stream in ("stdout", "stderr"):
            assert (
                identity((REPAIR / (name + "." + stream)).read_bytes())
                == result[stream]
            )
    whitespace_plan = load(REPAIR / "whitespace-plan.json")
    assert whitespace_plan["command"] == ["git", "diff", "--check"]

    save(
        "integrity.json",
        {
            "repair_manifest_sha256": EXPECTED_MANIFEST,
            "repair_files_verified": len(repair_manifest["files"]),
            "pre_repair_members_verified": len(members),
            "nested_author_members_verified": len(nested),
            "author_files_verified": len(author_manifest["files"]),
            "contract_pins_verified": len(author_manifest["protected_contract_inputs"]),
            "historical_resumption_files_verified": len(historical["files"]),
            "only_pre_repair_live_delta": live_delta,
            "old_sha256": sha(old),
            "new_sha256": sha(new),
            "exact_line_wrap_only": True,
            "ast_equal_without_locations": True,
            "author_receipts_match_raw_streams": True,
            "full_representability_gate_passed": False,
        },
    )
    save(
        "protected-inputs.json",
        {str(p.relative_to(REPO)): d for p, d in protected.items()},
    )
    scratch = Path(
        tempfile.mkdtemp(
            prefix="hpfracc-formatting-independent-", dir=os.environ["TMPDIR"]
        )
    )
    assert scratch.stat().st_mode & 0o777 == 0o700
    interpreter = json.loads(previous_report)["interpreter"]
    checks = {}
    for version, source in (("before", old), ("after", new)):
        here = scratch / version / "AUTHOR/review"
        here.mkdir(parents=True)
        helper = here / "review_structure.py"
        helper.write_bytes(source)
        archive = here.parent / "author-runs.tar.gz"
        archive.write_bytes(author_archive)
        checks[version + "-structural-replay"] = command(
            version + "-structural-replay",
            [interpreter, "-B", str(helper)],
            0,
            [helper, archive],
        )
        report = (here / "independent-structure-results.json").read_bytes()
        assert report == previous_report, version
        with (OUT / (version + "-structure-report.json")).open("xb") as stream:
            stream.write(report)
    uv = ["uv", "run", "--frozen", "--no-sync", "--extra", "dev", "ruff", "check"]
    old_helper = scratch / "before/AUTHOR/review/review_structure.py"
    checks["before-lint"] = command(
        "before-lint", [*uv, str(old_helper)], 1, [old_helper]
    )
    old_lint = (OUT / "before-lint.stdout").read_text()
    assert "E501" in old_lint and "Found 1 error." in old_lint
    checks["scoped-lint"] = command(
        "scoped-lint",
        [
            *uv,
            str(PRIOR_REVIEW / "review_structure.py"),
            str(REPAIR / "capture_formatting.py"),
            str(Path(__file__)),
        ],
        0,
        [
            PRIOR_REVIEW / "review_structure.py",
            REPAIR / "capture_formatting.py",
            Path(__file__),
        ],
    )
    checks["repository-lint"] = command(
        "repository-lint", [*uv, "."], 0, list(protected)
    )
    checks["whitespace"] = command(
        "whitespace", ["git", "diff", "--check"], 0, list(protected)
    )
    assert all(identity(p.read_bytes()) == desc for p, desc in protected.items())
    save(
        "execution.json",
        {
            "actual_exits": {name: data["returncode"] for name, data in checks.items()},
            "before_lint_expected_failure_reproduced": True,
            "both_reports_byte_identical_to_preserved_report": True,
            "report_identity": identity(previous_report),
            "protected_inputs_unchanged": True,
            "scope": (
                "Formatting repair only; not full representability "
                "or scientific acceptance"
            ),
            "no_dependency_installation": True,
        },
    )
    print(json.dumps(load(OUT / "execution.json"), indent=2))


if __name__ == "__main__":
    main()
