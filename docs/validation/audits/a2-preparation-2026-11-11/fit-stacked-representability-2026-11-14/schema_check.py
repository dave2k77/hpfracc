"""Independent installed-jsonschema structural/route check, not A2 acceptance.

Uses an existing auxiliary interpreter; no dependency is added to HPFRACC.
Canonical math and record links are checked separately by reader.py.
"""

import hashlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

HERE = Path(__file__).resolve().parent


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def main():
    schema = json.loads((HERE / "inputs/record-schemas.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    summaries = []
    for path in sorted((HERE / "witnesses").glob("*.json")):
        witness = json.loads(path.read_text())
        count = 0
        for route, record in witness["artifacts"].items():
            assert (
                hashlib.sha256(canonical(record)).hexdigest()
                == witness["artifact_sha256"][route]
            )
            validator.validate(record)
            candidates = []
            for template, definition in schema["x-artifact-routing"].items():
                if not definition.startswith("#/$defs/"):
                    continue
                variables = re.findall(r"\{([^}]+)\}", template)
                if any(v not in record for v in variables):
                    continue
                concrete = template.format(**record)
                if concrete == route:
                    candidates.append(definition)
            assert len(candidates) == 1, route
            Draft202012Validator(
                {"$defs": schema["$defs"], "$ref": candidates[0]}
            ).validate(record)
            count += 1
        summaries.append(
            {"witness": path.name, "root_and_route_records_checked": count}
        )
    assert len(summaries) == 5
    report = {
        "interpreter": sys.executable,
        "python": sys.version,
        "jsonschema_version": importlib.metadata.version("jsonschema"),
        "scope": (
            "STRUCTURE/ROUTE ONLY; invalid semantic controls "
            "intentionally also pass schema"
        ),
        "records": summaries,
        "semantic_or_resource_acceptance": False,
    }
    destination = HERE.parent / "schema-result.json"
    with destination.open("xb") as stream:
        stream.write(canonical(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
