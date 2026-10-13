"""Post-evaluation reporter tests using only temporary synthetic artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TEST_ROOT = Path(__file__).resolve().parent
for candidate in (REPOSITORY_ROOT, TEST_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from assignment2.research_v2.reporting import report as post_report  # noqa: E402
from assignment2.research_v2.evaluation import metrics  # noqa: E402
import test_analysis as analysis_fixtures  # noqa: E402


class PostEvaluationReporterTests(unittest.TestCase):
    def _extraction(self, path: Path, *, n: int, g_valid: int, q_valid: int) -> None:
        value = {
            "n": n,
            "validity": {},
        }
        for cut in ("0.2", "0.35"):
            value["validity"][cut] = {
                "G": {
                    "valid": g_valid,
                    "unmeasurable": n - g_valid,
                    "valid_rate": g_valid / n,
                    "unmeasurable_rate": (n - g_valid) / n,
                },
                "Q": {
                    "valid": q_valid,
                    "unmeasurable": n - q_valid,
                    "valid_rate": q_valid / n,
                    "unmeasurable_rate": (n - q_valid) / n,
                },
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_availability_table_uses_unmeasurable_counts_and_verified_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "run/extraction.json"
            self._extraction(source, n=10, g_valid=6, q_valid=3)
            extraction = post_report._read_extraction(source, expected_n=10)
            table = post_report._availability_table(
                extraction,
                source_path=source,
                repository_root=root,
            )
        self.assertIn("| 0.2 | G | 6 | 4 | 60.0000% | 40.0000% |", table)
        self.assertIn("| 0.2 | Q | 3 | 7 | 30.0000% | 70.0000% |", table)
        self.assertIn("runner does not write", table)
        self.assertNotIn("100.0000%", table)

    def test_local_markdown_links_are_relative_to_report_and_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_parent = root / "assignment2"
            run_file = report_parent / "runs/v2/run/results.json"
            source_file = report_parent / "research_v2/analysis.py"
            figure_file = report_parent / "research_v2/figures/teacher_outer_errors.png"
            for path in (run_file, source_file, figure_file):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            report_path = report_parent / "research_v2_report.md"
            raw = (
                "[run](assignment2/runs/v2/run/results.json) "
                "[source](assignment2/research_v2/analysis.py) "
                "![errors](research_v2/figures/teacher_outer_errors.png) "
                "[paper](https://doi.org/10.1000/example)"
            )
            normalized = post_report._normalize_local_markdown_links(
                raw,
                repository_root=root,
                report_path=report_path,
            )
            self.assertIn("[run](runs/v2/run/results.json)", normalized)
            self.assertIn("[source](research_v2/analysis.py)", normalized)
            self.assertIn("![errors](research_v2/figures/teacher_outer_errors.png)", normalized)
            self.assertIn("[paper](https://doi.org/10.1000/example)", normalized)
            for target in ("runs/v2/run/results.json", "research_v2/analysis.py", "research_v2/figures/teacher_outer_errors.png"):
                self.assertTrue((report_parent / target).is_file(), target)

    def test_report_recomputes_saved_runs_corrects_rates_and_uses_train_only_error_images(self):
        fixture = analysis_fixtures.AnalysisArtifactTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        (fixture.root / "assignment_2.md").write_text("# Synthetic assignment brief\n", encoding="utf-8")
        # The synthetic run hashes the source files present in this fixture dir.
        # Reporter verification needs analysis.py to exist there as well.
        (fixture.source_dir / "analysis.py").write_text("# synthetic analysis source\n", encoding="utf-8")
        (fixture.source_dir / "models.py").write_text("# synthetic model metadata source\n", encoding="utf-8")
        link_source_dir = fixture.root / "assignment2/research_v2"
        link_source_dir.mkdir(parents=True, exist_ok=True)
        for name in ("analysis.py", "model.py", "models.py"):
            (link_source_dir / name).write_bytes((fixture.source_dir / name).read_bytes())
        development_results = fixture._write_teacher_run()
        final_results = fixture._write_final_run()
        run_dir = development_results.parent

        raw = json.loads(development_results.read_text(encoding="utf-8"))
        fold_zero = run_dir / "fold-0.npz"
        with np.load(fold_zero, allow_pickle=False) as archive:
            y_true = np.asarray(archive["y_true"], dtype=np.int64)
            y_pred = np.asarray(archive["y_pred"], dtype=np.int64)
            indices = np.asarray(archive["indices"], dtype=np.int64)
        y_pred[0], y_pred[1], y_pred[3] = 9, 7, 5
        np.savez_compressed(fold_zero, y_true=y_true, y_pred=y_pred, indices=indices)
        archive_sha = hashlib.sha256(fold_zero.read_bytes()).hexdigest()
        changed_metrics = metrics(y_true, y_pred)
        for entry in raw["results"]:
            if entry["fold"] == 0:
                entry["metrics"] = changed_metrics
                entry["predictions_sha256"] = archive_sha
                if entry["row"] == "N1+G+Q":
                    entry["permutation"]["baseline_accuracy"] = changed_metrics["accuracy"]
        development_results.write_text(json.dumps(raw), encoding="utf-8")

        cache_path = run_dir / "data/features.npz"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        matrices = {
            "N0": np.zeros((60, 10), dtype=np.uint8),
            "0.2": np.zeros((60, 12), dtype=np.uint8),
            "0.35": np.zeros((60, 12), dtype=np.uint8),
        }
        matrices["0.2"][:, 10] = 1
        matrices["0.2"][:6, 10] = 0
        matrices["0.2"][:, 11] = 1
        matrices["0.2"][:12, 11] = 0
        matrices["0.2"][12, 11] = 2
        matrices["0.35"][:, 10] = matrices["0.2"][:, 10]
        matrices["0.35"][:, 11] = matrices["0.2"][:, 11]
        np.savez_compressed(cache_path, **matrices)
        self._extraction(run_dir / "extraction.json", n=60, g_valid=54, q_valid=48)
        self._extraction(final_results.parent / "extraction.json", n=10, g_valid=8, q_valid=7)

        from assignment2.research_v2 import dataset_roles, experiments, models

        train_images = np.zeros((60, 784), dtype=np.uint8)
        for index in range(len(train_images)):
            train_images[index, 70 + index : 73 + index] = 200
            train_images[index, 160:165] = 100
        train_labels = np.arange(60, dtype=np.uint8) % 10
        output = fixture.root / "assignment2/research_v2_report.md"
        with (
            mock.patch.object(dataset_roles, "load_mnist_training_data", return_value=(train_images, train_labels)) as train_loader,
            mock.patch.object(experiments.data_pipeline, "load_official_test", side_effect=AssertionError("reporter must not open official test")) as test_loader,
            mock.patch.object(experiments, "make_model", side_effect=AssertionError("reporter must not fit models")) as model_factory,
            mock.patch.object(models.SmallBN, "fit", side_effect=AssertionError("reporter must not fit BN")) as bn_fit,
        ):
            report = post_report.render_post_evaluation(
                fixture.root,
                development_run=run_dir,
                final_run=final_results.parent.parent,
                output_path=output,
                source_root=fixture.source_dir,
                require_full_splits=False,
            )
            course_output = fixture.root / "assignment2/report.md"
            course_report = post_report.render_course_report(
                fixture.root,
                development_run=development_results,
                final_run=final_results,
                output_path=course_output,
                source_root=fixture.source_dir,
                require_full_splits=False,
            )

        self.assertEqual(train_loader.call_count, 2)
        test_loader.assert_not_called()
        model_factory.assert_not_called()
        bn_fit.assert_not_called()
        figure = fixture.root / "assignment2/research_v2/figures/teacher_outer_errors.png"
        self.assertTrue(figure.is_file())
        self.assertGreater(figure.stat().st_size, 1000)
        for name in ("v2_dag.png", "locked_official_confusion.png", "teacher_feature_distributions.png"):
            public_figure = figure.parent / name
            self.assertTrue(public_figure.is_file(), name)
            self.assertGreater(public_figure.stat().st_size, 1000)
        self.assertEqual(output.read_text(encoding="utf-8"), report)
        self.assertEqual(course_output.read_text(encoding="utf-8"), course_report)
        self.assertIn("# MNIST 手写数字识别：朴素贝叶斯与特征融合贝叶斯网络", course_report)
        self.assertIn("| 模型变体 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |", course_report)
        self.assertIn("| 类别 | 样本数 | 精确率 | 召回率 | F1 |", course_report)
        self.assertNotIn("<details>", course_report)
        self.assertIn("P(Y) × ∏_{Z} P(Z|Y) × P(E|C,Y) × P(J|H,Y)", course_report)
        self.assertIn("十个模型变体使用完全相同的 MNIST 训练集外折样本", course_report)
        self.assertIn("teacher_variant_confusions.png", course_report)
        self.assertIn("Set-Location -LiteralPath", course_report)
        self.assertTrue((course_output.parent / "research_v2/figures/teacher_variant_confusions.png").is_file())
        self.assertIn("| 0.2 | G | 54 | 6 | 90.0000% | 10.0000% |", report)
        self.assertIn("| 0.2 | Q | 48 | 12 | 80.0000% | 20.0000% |", report)
        self.assertIn("| 0.2 | G | 8 | 2 | 80.0000% | 20.0000% |", report)
        self.assertIn("N0/N1 same-sample feature agreement", report)
        self.assertIn("Three saved teacher validation errors", report)
        self.assertIn("Post-evaluation reporter SHA256", report)
        self.assertIn("final_lock.json` SHA256", report)
        self.assertIn("84.33% and 84.64%", report)
        self.assertIn("B0 is the fixed snapshot of 55 training examples and has no held-out score", report)
        self.assertIn("N1 − N0 = −0.03 percentage points (82.29% vs 82.32%)", report)
        self.assertIn("[results.json](runs/v2/", report)
        self.assertIn("[`analysis.py`](research_v2/analysis.py)", report)
        self.assertIn("](research_v2/figures/teacher_outer_errors.png)", report)
        self.assertIn("](research_v2/figures/v2_dag.png)", report)
        self.assertIn("](research_v2/figures/locked_official_confusion.png)", report)
        self.assertIn("](research_v2/figures/teacher_feature_distributions.png)", report)
        self.assertIn("13 nodes, 14 edges, 840 CPT probability cells, 649 free parameters", report)
        self.assertIn("True labels are rows and predicted labels are columns", report)
        self.assertIn("accuracy 100.0000%", report)
        self.assertIn("G counts `[6, 54, 0, 0, 0]`", report)
        self.assertIn("Q counts `[12, 47, 1, 0, 0]`", report)
        self.assertIn("not guaranteed to resolve on GitHub", report)
        for name in (
            "v2_dag.png",
            "locked_official_confusion.png",
            "teacher_feature_distributions.png",
        ):
            public_figure = figure.parent / name
            digest = hashlib.sha256(public_figure.read_bytes()).hexdigest()
            self.assertIn(f"figure SHA256 `{digest}`", report)
        self.assertIn("Regenerate this report", report)
        self.assertIn("assignment2.research_v2.reporting.report import render_post_evaluation", report)

        dev_run = post_report.analysis.load_run(
            development_results,
            stage="teacher_development",
            source_root=fixture.source_dir,
            require_full_splits=False,
        )
        errors = post_report.select_error_examples(dev_run, cache_path)
        pairs = {(item["truth"], item["prediction"]) for item in errors}
        self.assertIn((1, 7), pairs)
        self.assertIn((3, 5), pairs)
        self.assertEqual(len(errors), 3)

    def test_teacher_confusion_overview_checks_shared_indices_and_renders_ten_variants(self):
        fixture = analysis_fixtures.AnalysisArtifactTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        (fixture.source_dir / "analysis.py").write_text("# synthetic analysis source\n", encoding="utf-8")
        (fixture.source_dir / "models.py").write_text("# synthetic model metadata source\n", encoding="utf-8")
        development_results = fixture._write_teacher_run()
        dev = post_report.analysis.load_run(
            development_results,
            stage="teacher_development",
            source_root=fixture.source_dir,
            require_full_splits=False,
        )
        figure = fixture.root / "assignment2/research_v2/figures/teacher_variant_confusions.png"
        result = post_report.build_teacher_confusion_overview(dev, output_path=figure)
        self.assertEqual(result, {"variants": 10, "n": 60})
        self.assertGreater(figure.stat().st_size, 1000)

        mismatched = {**dev, "by_key": dict(dev["by_key"])}
        broken_entry = dict(mismatched["by_key"][(0, "N0", "BN")])
        broken_indices = np.asarray(broken_entry["indices"], dtype=np.int64).copy()
        broken_indices[0] += 1
        broken_entry["indices"] = broken_indices
        mismatched["by_key"][(0, "N0", "BN")] = broken_entry
        with self.assertRaisesRegex(ValueError, "share saved labels and indices"):
            post_report.build_teacher_confusion_overview(
                mismatched,
                output_path=fixture.root / "should_not_render.png",
            )


if __name__ == "__main__":
    unittest.main()
