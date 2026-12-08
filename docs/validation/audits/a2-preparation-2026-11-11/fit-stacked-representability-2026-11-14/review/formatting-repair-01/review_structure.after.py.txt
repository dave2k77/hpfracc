"""Independently replay root/route structure; no semantic acceptance implied."""
import hashlib
import importlib.metadata
import json
import re
import sys
import tarfile
from pathlib import Path

from jsonschema import Draft202012Validator

HERE = Path(__file__).resolve().parent
AUTHOR = HERE.parent
ARCHIVE_SHA = "d7e818c8ec4ff212e6125c8c779f1192a0add59608f0ee5e29f19d5a2e96efd1"


def main():
    archive = AUTHOR / "author-runs.tar.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA
    with tarfile.open(archive) as tf:
        def read(name):
            stream = tf.extractfile(name)
            assert stream is not None
            return json.loads(stream.read())

        prefix = "runs/06-author-exercise/"
        schema = read(prefix + "before/inputs/record-schemas.json")
        Draft202012Validator.check_schema(schema)
        root = Draft202012Validator(schema)
        results = []
        for filename in (
            "agreeing.json",
            "nonwinner-discordant.json",
            "agreeing-result-shape-probe.json",
            "inconsistent-result-shape-control.json",
            "resigned-intermediate-bound-control.json",
        ):
            witness = read(prefix + "outputs/" + filename)
            for path, body in witness["artifacts"].items():
                root.validate(body)
                definitions = []
                for route, definition in schema["x-artifact-routing"].items():
                    keys = re.findall(r"\{([^}]+)\}", route)
                    if all(k in body for k in keys) and route.format(**body) == path:
                        definitions.append(definition)
                assert len(definitions) == 1
                Draft202012Validator(
                    {"$defs": schema["$defs"], "$ref": definitions[0]}
                ).validate(body)
            results.append(
                {
                    "filename": filename,
                    "root_and_route_bodies": len(witness["artifacts"]),
                }
            )
    report = {
        "scope": "root/route structure only; negative semantic controls also pass",
        "interpreter": sys.executable,
        "python_version": sys.version,
        "jsonschema_version": importlib.metadata.version("jsonschema"),
        "results": results,
        "full_gate_passed": False,
        "no_dependency_installed": True,
    }
    with (HERE / "independent-structure-results.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
