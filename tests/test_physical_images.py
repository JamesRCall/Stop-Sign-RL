"""Physical-image scoring and restart behavior; no model downloads required."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.run_physical_images import (aggregate, audit_labels, inventory, parse_label, read_journal,
                                      config_differences, LEGACY_IMPLEMENTATION, LEGACY_WRAPPERS)


class PhysicalImageTests(unittest.TestCase):
    def test_adding_transformers_preserves_existing_yolo_results(self):
        old = dict(versions={"torch": "2.6", "ultralytics": "8.3"}, conf=.01,
                   implementation_sha256="same")
        new = dict(old, versions=dict(old["versions"], transformers="5.22"))
        self.assertEqual(config_differences(old, new, {"yolo8"}, "unused"), [])
        self.assertTrue(config_differences(old, new, {"rtdetr"}, "unused"))
        self.assertNotIn("transformers", old["versions"])

    def test_inference_settings_and_existing_dependencies_still_block_resume(self):
        old = dict(versions={"torch": "2.6"}, conf=.01, implementation_sha256="same")
        self.assertTrue(config_differences(old, dict(old, conf=.1), {"yolo8"}, "unused"))
        self.assertTrue(config_differences(old, dict(old, versions={"torch": "2.7"}), {"yolo8"}, "unused"))

    def test_legacy_manifest_migration_requires_unchanged_detector_code(self):
        old = dict(versions={}, implementation_sha256=LEGACY_IMPLEMENTATION)
        new = dict(versions={}, implementation_sha256="new-stable-fingerprint")
        self.assertEqual(config_differences(old, new, {"yolo8"}, LEGACY_WRAPPERS), [])
        self.assertTrue(config_differences(old, new, {"yolo8"}, "changed-wrappers"))

    def test_labels_keep_uv_and_ambient_lighting_separate(self):
        labels = parse_label(Path("stop_spray_UVOn_5m_-20_night_3__DJI_123_D.JPG"))
        self.assertEqual(labels, dict(material="spray", uv_state="on", distance_m=5.,
                                      angle_deg=-20., lighting="night", repeat=3))
        self.assertEqual(parse_label(Path("stop_clean_base_1m_0_day_1__camera.JPG"))["uv_state"], "off")
        with self.assertRaises(ValueError):
            parse_label(Path("unlabeled.jpg"))

    def test_duplicate_condition_is_preserved_and_flagged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for suffix in ("a", "b"):
                (root / f"stop_clean_base_1m_0_day_1__{suffix}.jpg").touch()
            rows = inventory(root)
            self.assertEqual(len(rows), 2)
            issues = audit_labels(rows)
            self.assertEqual(issues[0]["issue"], "duplicate_label")
            self.assertEqual(issues[0]["image_count"], 2)

    def test_uv_effects_use_all_captures_and_subtract_clean_effect(self):
        rows = []
        for material, off, on in [("clean", [.8, 1.], [.7, .9]),
                                   ("spray", [.7, .9], [.1, .3])]:
            for state, values in [("off", off), ("on", on)]:
                for value in values:
                    rows.append(dict(detector="yolo8", material=material, distance_m=5.,
                                     angle_deg=-10., lighting="night", uv_state=state,
                                     stop_confidence=value))
        summaries, effects = aggregate(rows, .2)
        spray = next(r for r in effects if r["material"] == "spray")
        self.assertAlmostEqual(spray["confidence_reduction"], .6)
        self.assertAlmostEqual(spray["clean_adjusted_reduction"], .5)
        uv = next(r for r in summaries if r["material"] == "spray" and r["uv_state"] == "on")
        self.assertEqual(uv["n"], 2)
        self.assertEqual(uv["low_confidence_rate"], .5)
        self.assertAlmostEqual(uv["confidence_sd"], 2 ** .5 * .1)

    def test_missing_pair_never_becomes_zero_confidence(self):
        row = dict(detector="fcos", material="paint", distance_m=1., angle_deg=0.,
                   lighting="day", uv_state="on", stop_confidence=.1)
        summaries, effects = aggregate([row], .2)
        self.assertEqual(effects, [])
        self.assertIsNone(summaries[0]["confidence_sd"])

    def test_restart_recovers_partial_final_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.jsonl"
            valid = json.dumps(dict(image="one.jpg")) + "\n"
            path.write_text(valid + '{"image":', encoding="utf-8")
            self.assertEqual(read_journal(path), [dict(image="one.jpg")])
            self.assertEqual(path.read_text(), valid)
            path.write_text(valid + valid)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_journal(path)

    def test_corrupt_complete_record_is_not_discarded(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.jsonl"
            path.write_text("not-json\n")
            with self.assertRaises(json.JSONDecodeError):
                read_journal(path)


if __name__ == "__main__":
    unittest.main()
