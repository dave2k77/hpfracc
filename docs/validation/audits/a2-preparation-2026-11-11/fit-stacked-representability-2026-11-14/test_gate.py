"""Bounded author checks, not a numerical acceptance suite."""

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class GateTests(unittest.TestCase):
    def test_resigned_wrong_intermediate_bound_is_rejected(self):
        import copy

        from builder import build_pair, descriptor, sha
        from reader import recover

        schema = json.loads((HERE / "inputs/record-schemas.json").read_text())
        witness = build_pair(HERE / "inputs")[1]
        artifacts = copy.deepcopy(witness["artifacts"])
        sid = "jit-2-exact-B"
        slot = artifacts[f"arrays/{sid}.json"]
        # Preserve shape and final row; change an intermediate mathematical value.
        slot["exact_array"]["values"][3] = {"num": "1", "den": "1"}
        binding = artifacts["records/binding-jit-2-exact.json"]
        for returned in binding["returned"]:
            if returned["slot_id"] == sid:
                returned["descriptor"] = descriptor(slot["exact_array"])
        before = slot["producer_binding_sha256"]
        for body in artifacts.values():
            if body.get("producer_binding_sha256") == before:
                body["producer_binding_sha256"] = sha(binding)
        with self.assertRaisesRegex(
            ValueError, "exact arithmetic mismatch: jit-2-exact-B"
        ):
            recover(artifacts, schema)

    def test_inconsistent_qualification_is_rejected(self):
        from builder import build_pair
        from reader import check_agreeing_assessment, recover

        schema = json.loads((HERE / "inputs/record-schemas.json").read_text())
        artifacts = build_pair(HERE / "inputs")[0]["artifacts"]
        decoded = recover(artifacts, schema)
        assessment = {
            "candidate_id": "fit4-f32-GL",
            "candidate_index": 2,
            "status": "known_rejected_by_bound",
            "reasons": ["none"],
            "qualifies": False,
            "slots": [
                artifacts[f"arrays/{mode}-2-exact-B.json"] for mode in ("eager", "jit")
            ],
        }
        check_agreeing_assessment(assessment, decoded)
        assessment["qualifies"] = True
        with self.assertRaisesRegex(
            ValueError, "declared qualification contradicts exact evidence"
        ):
            check_agreeing_assessment(assessment, decoded)

    def test_distinct_nonwinner_roundtrip(self):
        self.assertIsNotNone(
            importlib.util.find_spec("builder"), "collected missing builder"
        )
        self.assertIsNotNone(
            importlib.util.find_spec("reader"), "collected missing reader"
        )
        from builder import build_pair
        from reader import recover

        pair = build_pair(HERE / "inputs")
        schema = json.loads((HERE / "inputs/record-schemas.json").read_text())
        decoded = [recover(w["artifacts"], schema) for w in pair]
        # Supplied occurrence order is (8,2,4), not ranking order.
        self.assertEqual(
            decoded[0]["qualifications"],
            {"eager": [False, True, False], "jit": [False, True, False]},
        )
        self.assertEqual(
            decoded[1]["qualifications"],
            {"eager": [False, True, False], "jit": [False, True, True]},
        )
        for d in decoded:
            self.assertEqual(
                d["winners"], {"eager": "fit2-f32-GL", "jit": "fit2-f32-GL"}
            )
            self.assertEqual(d["bound_cells_checked"], 306)
        self.assertNotEqual(pair[0]["artifacts"], pair[1]["artifacts"])
        # Stop before inventing an aggregate result for the discordant pair.
        self.assertNotIn("result.json", pair[1]["artifacts"])


if __name__ == "__main__":
    unittest.main()
