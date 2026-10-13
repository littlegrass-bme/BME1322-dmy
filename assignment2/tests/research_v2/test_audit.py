"""Synthetic privacy/provenance checks for the local aggregate audit."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


class AuditPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.manual = self.root / "assignment2/manual"
        (self.manual / "images").mkdir(parents=True)
        (self.root / "assignment2/runs/legacy-v1").mkdir(parents=True)
        (self.root / "assignment2/runs/v2/teacher-smoke-fixture").mkdir(parents=True)
        self.tracked = self.root / "assignment2/legacy_frozen.py"
        self.tracked.parent.mkdir(parents=True, exist_ok=True)
        self.tracked.write_text("synthetic frozen source\n", encoding="utf-8")
        self.manual_csv = self.manual / "labels.csv"
        self.image_names = []
        self.sample_ids = []
        fields = ("sample_id", "image_path", "label", "created_utc")
        with self.manual_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, label in enumerate((0, 1, 1, 9)):
                sample_id = f"synthetic-private-row-canary-{index:02d}"
                image_name = f"synthetic-image-{index:02d}.png"
                self.sample_ids.append(sample_id)
                self.image_names.append(image_name)
                writer.writerow(
                    {
                        "sample_id": sample_id,
                        "image_path": f"images/{image_name}",
                        "label": label,
                        "created_utc": f"synthetic-time-{index:02d}",
                    }
                )
                (self.manual / "images" / image_name).write_bytes(
                    f"synthetic-pixels-{index}".encode("ascii")
                )
        self.role_manifest = self.manual / "roles_v2.json"
        self.role_manifest.write_text("synthetic role manifest fixture", encoding="utf-8")
        (self.root / "assignment2/runs/legacy-v1/summary.txt").write_text(
            "legacy frozen artifact", encoding="utf-8"
        )
        (self.root / "assignment2/runs/v2/teacher-smoke-fixture/results.json").write_text(
            "new V2 artifact", encoding="utf-8"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _git_result(self, command, **_kwargs):
        args = tuple(command)
        if args == ("git", "ls-files"):
            return "\n".join(
                (
                    "assignment2/legacy_frozen.py",
                    "assignment2/manual/labels.csv",
                    "assignment2/research_v2/analysis.py",
                    "assignment2/tests/research_v2/test_audit.py",
                )
            )
        if args == ("git", "branch", "--show-current"):
            return "synthetic-branch\n"
        if args == ("git", "rev-parse", "HEAD"):
            return "a" * 40 + "\n"
        if args == ("git", "status", "--porcelain=v1", "--untracked-files=all"):
            return " M assignment2/legacy_frozen.py\n"
        raise AssertionError(f"unexpected git query: {args}")

    def test_capture_contains_only_aggregate_manual_counts_and_provenance(self):
        from assignment2.research_v2 import audit

        with (
            mock.patch.object(audit, "ROOT", self.root),
            mock.patch.object(audit.subprocess, "check_output", side_effect=self._git_result),
        ):
            record = audit.capture()

        manual = record["manual"]
        self.assertEqual(
            set(manual),
            {
                "count",
                "class_counts",
                "csv_sha256",
                "sample_hash_set_sha256",
                "image_files",
                "image_file_set_sha256",
                "has_role_manifest",
                "provenance",
            },
        )
        self.assertEqual(manual["count"], 4)
        self.assertEqual(manual["class_counts"], [1, 2, 0, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(sum(manual["class_counts"]), manual["count"])
        self.assertEqual(manual["image_files"], 4)
        self.assertTrue(manual["has_role_manifest"])
        self.assertIn("training history missing", manual["provenance"])
        for key in ("csv_sha256", "sample_hash_set_sha256", "image_file_set_sha256"):
            self.assertRegex(manual[key], r"^[0-9a-f]{64}$")

        serialized = str(record)
        for private_value in self.sample_ids + self.image_names:
            self.assertNotIn(private_value, serialized)
        for index in range(4):
            self.assertNotIn(f"synthetic-time-{index:02d}", serialized)
        self.assertNotIn("label", manual)
        self.assertNotIn("rows", manual)
        self.assertNotIn("samples", manual)

    def test_frozen_hashes_cover_legacy_sources_and_skip_v2_code_and_runs(self):
        from assignment2.research_v2 import audit

        tracked_csv_hash = hashlib.sha256(self.manual_csv.read_bytes()).hexdigest()
        frozen_source_hash = hashlib.sha256(self.tracked.read_bytes()).hexdigest()
        with (
            mock.patch.object(audit, "ROOT", self.root),
            mock.patch.object(audit.subprocess, "check_output", side_effect=self._git_result),
        ):
            hashes = audit.frozen_hashes()

        self.assertEqual(hashes["assignment2/legacy_frozen.py"], frozen_source_hash)
        self.assertEqual(hashes["assignment2/manual/labels.csv"], tracked_csv_hash)
        self.assertIn("assignment2/runs/legacy-v1/summary.txt", hashes)
        self.assertNotIn("assignment2/runs/v2/teacher-smoke-fixture/results.json", hashes)
        self.assertNotIn("assignment2/research_v2/analysis.py", hashes)
        self.assertNotIn("assignment2/tests/research_v2/test_audit.py", hashes)

        self.tracked.write_text("changed synthetic source\n", encoding="utf-8")
        with (
            mock.patch.object(audit, "ROOT", self.root),
            mock.patch.object(audit.subprocess, "check_output", side_effect=self._git_result),
        ):
            changed = audit.frozen_hashes()
        self.assertNotEqual(changed["assignment2/legacy_frozen.py"], frozen_source_hash)


if __name__ == "__main__":
    unittest.main()
