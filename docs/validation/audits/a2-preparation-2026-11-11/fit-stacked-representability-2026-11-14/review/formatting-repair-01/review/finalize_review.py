"""Seal the scoped independent review without altering reviewed inputs."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPAIR = OUT.parent
AUTHOR = REPAIR.parent.parent
REPO = next(p for p in AUTHOR.parents if (p / ".git").exists())
SENSITIVE = {
    "api_key",
    "bot_token",
    "access_token",
    "refresh_token",
    "password",
    "private_key",
    "telegram_chat_id",
    "telegram_user_id",
    "chat_id",
    "phone_number",
}


def desc(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    protected = json.loads((OUT / "protected-inputs.json").read_bytes())
    for name, expected in protected.items():
        assert desc((REPO / name).read_bytes()) == expected, name
    for name, argv in (
        (
            "final-lint",
            [
                "uv",
                "run",
                "--frozen",
                "--no-sync",
                "--extra",
                "dev",
                "ruff",
                "check",
                ".",
            ],
        ),
        ("final-whitespace", ["git", "diff", "--check"]),
    ):
        save(name + "-plan.json", {"argv": argv, "cwd": str(REPO)})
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
        save(name + "-result.json", {"returncode": child.returncode})
        assert child.returncode == 0, name

    seen = set()
    findings = []
    counts = {"unique_bodies": 0, "json_bodies": 0, "archive_members": 0}

    def keys(value, label):
        if isinstance(value, dict):
            for key, entry in value.items():
                if key.lower() in SENSITIVE and entry not in (None, "", [], {}):
                    findings.append({"file": label, "field": key})
                keys(entry, label)
        elif isinstance(value, list):
            for entry in value:
                keys(entry, label)

    def inspect(data, label):
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            return
        seen.add(digest)
        counts["unique_bodies"] += 1
        if label.endswith(".tar.gz"):
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                for member in archive.getmembers():
                    assert member.isfile(), member.name
                    counts["archive_members"] += 1
                    stream = archive.extractfile(member)
                    assert stream is not None
                    inspect(stream.read(), label + "#" + member.name)
        elif label.endswith(".json"):
            counts["json_bodies"] += 1
            keys(json.loads(data), label)

    for name in ("pre-repair-evidence.tar.gz", "repair-manifest.json"):
        inspect((REPAIR / name).read_bytes(), name)
    for path in sorted(OUT.rglob("*")):
        assert not path.is_symlink(), path
        if path.is_file():
            inspect(path.read_bytes(), str(path.relative_to(OUT)))
    save(
        "targeted-sensitive-fields-scan.json",
        {
            "scope": "Declared repair archives and this independent review only",
            "field_allowlist": sorted(SENSITIVE),
            "counts": counts,
            "findings": findings,
            "exhaustive_privacy_clearance": False,
        },
    )
    assert not findings, findings
    for name, expected in protected.items():
        assert desc((REPO / name).read_bytes()) == expected, name
    entries = {
        str(path.relative_to(OUT)): desc(path.read_bytes())
        for path in sorted(OUT.rglob("*"))
        if path.is_file()
    }
    save(
        "review-manifest.json",
        {
            "files": entries,
            "exclusions": [
                "review-manifest.json (self)",
                "manifest-readback.json (later readback)",
                "finalization-result.json (later tool result)",
            ],
            "scope": "Independent formatting-repair review; no broader acceptance",
        },
    )
    manifest_bytes = (OUT / "review-manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    for name, expected in manifest["files"].items():
        assert desc((OUT / name).read_bytes()) == expected, name
    readback = {
        "manifest": desc(manifest_bytes),
        "files_verified": len(manifest["files"]),
        "protected_inputs_unchanged": True,
        "formatting_repair_independently_approved": True,
        "full_representability_gate_passed": False,
        "parent_readback_required": True,
    }
    save("manifest-readback.json", readback)
    print(json.dumps(readback, indent=2))


if __name__ == "__main__":
    main()
