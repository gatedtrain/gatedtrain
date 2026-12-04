"""Design revision 31 (05 §18.13): a pack or registration that uses none of the new capabilities behaves and hashes
as in revision 30, byte for byte; the pack declarations are read when the packs load.

The per-capability declaration tests live with their rules (`test_an_assets.py`, `test_an_sampler_kinds.py`); this
file holds the golden bytes of a registration of the synthetic pack, taken from the 0.8.1 code (`f056f1c`).
"""

from __future__ import annotations

import unittest

from gatedtrain.ainative import scorers, trust_stages
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.testing import synthetic_pack as pack

# sha256 of the canonical JSON of `_registration(...)` below, as computed by the 0.8.1 code (`f056f1c`).
GOLDEN_REGISTRATION_SHA256 = "sha256:5230ea6cbc387fca0df5c3751a232eee41f8f508660c5f93ae1a8da76afa2313"


def registration(**extra) -> dict:
    spec = scorers.resolve("exact_match")
    v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": 0.02375}
    dep = {"sampler": {"name": "lookup", "temperature": 1.0, "max_new_tokens": 1}, "eval_seeds": [11, 12]}
    return trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64,
                                      ("synthetic", pack.BATCH_GENERATOR), scorers.evaluator_entry(spec, {}),
                                      "keeper", **extra)


class GoldenBytesTest(unittest.TestCase):
    def test_a_registration_that_uses_nothing_hashes_as_in_0_8_1(self):
        self.assertEqual(sha256_bytes(canonical_json(registration())), GOLDEN_REGISTRATION_SHA256)

    def test_each_new_key_changes_the_bytes_only_when_given(self):
        base = registration()
        for extra in ({"generator_assets": {"ocr": "sha256:" + "c" * 64}}, {"environment_sha256": "sha256:" + "d" * 64},
                      {"baseline_asset": "ocr"}, {"sampler_schema_sha256": "sha256:" + "e" * 64}):
            with self.subTest(extra):
                self.assertNotEqual(registration(**extra), base)
        self.assertEqual(registration(generator_assets=None, environment_sha256=None, baseline_asset=None,
                                      sampler_schema_sha256=None), base)

    def test_the_snapshot_of_the_synthetic_pack_declares_no_capability(self):
        self.assertEqual(dict(trust_stages.scenario_sampler_schemas()), {})
        self.assertEqual(pack.BATCH.assets, ())


if __name__ == "__main__":
    unittest.main()
