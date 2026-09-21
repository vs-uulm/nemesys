"""
Unit and integration tests for report combination module (nemere.core.reportCombiner)
and its associated batch/CLI scripts.
"""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from os.path import join, exists

import xlwt

from nemere.core.reportCombiner import (
    write_spreadsheet_sheet,
    runtitle_split,
    extract_sigma_refinement,
    combine_fms_reports,
    combine_nemetyl_results,
    combine_condition_statistics,
    DEFAULT_FMS_XLS_OUTPUT,
    DEFAULT_NEMETYL_XLS_OUTPUT,
)


class TestReportCombiner(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_dir = self.temp_dir.name

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_write_spreadsheet_sheet(self):
        wb = xlwt.Workbook()
        rows = [
            ["HeaderA", "HeaderB", "HeaderC"],
            ["10", 3.14159, "text_val"],
            ["-5", "2.50", "another_text"]
        ]
        write_spreadsheet_sheet(wb, "TestSheet", rows)
        out_path = join(self.base_dir, "test.xls")
        wb.save(out_path)
        self.assertTrue(exists(out_path))

    def test_runtitle_split(self):
        # Case 1: Standard DBSCAN format
        r1 = "nemesys-DBSCAN-eps=6.312-min_samples=3-split-merged-minCsize"
        parts1 = runtitle_split(r1)
        self.assertEqual(parts1[0], "nemesys")
        self.assertEqual(parts1[1], "DBSCAN")
        self.assertEqual(parts1[2], "6.312")
        self.assertEqual(parts1[3], "3")
        self.assertIn("merged", parts1[4])
        self.assertIn("split", parts1[4])
        self.assertIn("minCsize", parts1[4])

        # Case 2: Space separated eps/ms
        r2 = "zeros-PCAmocoSF DBSCAN eps 7.140 ms 5 merged"
        parts2 = runtitle_split(r2)
        self.assertEqual(parts2[2], "7.140")
        self.assertEqual(parts2[3], "5")
        self.assertEqual(parts2[4], "merged")

        # Case 3: Missing parameters
        r3 = "custom_segmenter-custom_clusterer"
        parts3 = runtitle_split(r3)
        self.assertEqual(parts3[0], "custom_segmenter")
        self.assertEqual(parts3[1], "custom_clusterer")
        self.assertEqual(parts3[2], "")
        self.assertEqual(parts3[3], "")

    def test_extract_sigma_refinement(self):
        sig, ref = extract_sigma_refinement("sig1.2-originalRefinements")
        self.assertEqual(sig, "1.2")
        self.assertEqual(ref, "originalRefinements")

        sig2, ref2 = extract_sigma_refinement("s0.8-PCAmocoSF")
        self.assertEqual(sig2, "0.8")
        self.assertEqual(ref2, "PCAmocoSF")

        sig3, ref3 = extract_sigma_refinement("just_a_folder")
        self.assertEqual(sig3, "")
        self.assertEqual(ref3, "just_a_folder")

        sig4, ref4 = extract_sigma_refinement(None)
        self.assertEqual(sig4, "")
        self.assertEqual(ref4, "")

    def test_combine_fms_reports(self):
        # Create mock subfolders with ScoreStatistics.csv
        trace1_dir = join(self.base_dir, "trace_a", "nemesys-s1.2")
        trace2_dir = join(self.base_dir, "trace_b", "nemesys-s1.2")
        os.makedirs(trace1_dir, exist_ok=True)
        os.makedirs(trace2_dir, exist_ok=True)

        with open(join(trace1_dir, "ScoreStatistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "runtime"])
            writer.writerow(["nemesys-s1.2", "0.50", "0.75", "0.90", "0.76", "0.10", "10", "2", "1", "1.23"])

        with open(join(trace2_dir, "ScoreStatistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "runtime"])
            writer.writerow(["nemesys-s1.2", "0.60", "0.85", "0.95", "0.86", "0.08", "15", "1", "0", "0.95"])

        headers, rows, out_file = combine_fms_reports(self.base_dir)

        self.assertIsNotNone(out_file)
        self.assertTrue(exists(out_file))
        self.assertEqual(len(rows), 2)
        # Check sorting: highest mean FMS first (0.85 > 0.75)
        self.assertEqual(rows[0][0], "trace_b")
        self.assertEqual(rows[1][0], "trace_a")

    def test_combine_nemetyl_results(self):
        # Create mock subfolders with messagetype-combined-cluster-statistics.csv
        sub1 = join(self.base_dir, "sig1.2-PCAmocoSF")
        os.makedirs(sub1, exist_ok=True)

        with open(join(sub1, "messagetype-combined-cluster-statistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_title", "trace", "clusters", "precision", "recall"])
            writer.writerow(["nemesys-DBSCAN-eps=6.0-min_samples=3-merged", "trace_dns", "5", "0.80", "0.85"])

        headers, rows, out_file = combine_nemetyl_results(self.base_dir)

        self.assertIsNotNone(out_file)
        self.assertTrue(exists(out_file))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        # [segmenter, clusterer, eps, min_samples, postpro, sigma, refinement, trace, clusters, precision, recall]
        self.assertEqual(row[0], "nemesys")
        self.assertEqual(row[1], "DBSCAN")
        self.assertEqual(row[2], "6.0")
        self.assertEqual(row[3], "3")
        self.assertEqual(row[4], "merged")
        self.assertEqual(row[5], "1.2")
        self.assertEqual(row[6], "PCAmocoSF")
        self.assertEqual(row[7], "trace_dns")

    def test_combine_condition_statistics(self):
        # Create subfolders with condition csv files
        sub1 = join(self.base_dir, "run1")
        sub2 = join(self.base_dir, "run2")
        os.makedirs(sub1, exist_ok=True)
        os.makedirs(sub2, exist_ok=True)

        for s, trace in [(sub1, "trace1"), (sub2, "trace2")]:
            with open(join(s, "pca-conditions-a.csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["trace", "condition_metric", "val"])
                writer.writerow([trace, "cond_a", "42"])

        res = combine_condition_statistics(self.base_dir)
        self.assertIn("pca-conditions-a", res)
        combined_file = res["pca-conditions-a"]
        self.assertTrue(exists(combined_file))

        with open(combined_file, "r") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            self.assertEqual(len(lines), 3)  # 1 header + 2 data rows
            self.assertEqual(lines[0], "trace,condition_metric,val")
            self.assertIn("trace1,cond_a,42", lines)
            self.assertIn("trace2,cond_a,42", lines)

    def test_cli_scripts_execution(self):
        project_root = join(os.path.dirname(__file__), "..")
        env = dict(os.environ, PYTHONPATH=join(project_root, "src"))

        # 1. Test transform_combine-nemesys-fms.py CLI
        sub = join(self.base_dir, "cli_trace", "run")
        os.makedirs(sub, exist_ok=True)
        with open(join(sub, "ScoreStatistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "runtime"])
            writer.writerow(["test_inf", "0.1", "0.9", "1.0", "0.9", "0.05", "5", "0", "0", "0.5"])

        fms_script = join(project_root, "scripts", "transform_combine-nemesys-fms.py")
        res_fms = subprocess.run([sys.executable, fms_script, self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_fms.returncode, 0, f"STDOUT: {res_fms.stdout}\nSTDERR: {res_fms.stderr}")
        self.assertTrue(exists(join(self.base_dir, DEFAULT_FMS_XLS_OUTPUT)))

        # 2. Test transform_combine-nemetyl-results.py CLI
        nemetyl_sub = join(self.base_dir, "sig1.2-original")
        os.makedirs(nemetyl_sub, exist_ok=True)
        with open(join(nemetyl_sub, "messagetype-combined-cluster-statistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_title", "trace", "clusters", "precision", "recall"])
            writer.writerow(["nemesys-DBSCAN-eps=6.0-min_samples=3", "dns", "3", "0.9", "0.8"])

        nemetyl_script = join(project_root, "scripts", "transform_combine-nemetyl-results.py")
        res_nemetyl = subprocess.run([sys.executable, nemetyl_script, self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_nemetyl.returncode, 0, f"STDOUT: {res_nemetyl.stdout}\nSTDERR: {res_nemetyl.stderr}")
        self.assertTrue(exists(join(self.base_dir, DEFAULT_NEMETYL_XLS_OUTPUT)))

        # 3. Test transform_combine-stats.py CLI
        with open(join(sub, "subcluster-parameters.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["trace", "param_name", "value"])
            writer.writerow(["cli_trace", "eps", "0.5"])

        stats_py = join(project_root, "scripts", "transform_combine-stats.py")
        res_py = subprocess.run([sys.executable, stats_py, self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_py.returncode, 0, f"STDOUT: {res_py.stdout}\nSTDERR: {res_py.stderr}")
        self.assertTrue(exists(join(self.base_dir, "subcluster-parameters-combined.csv")))

        # 4. Test transform_combine-stats.sh CLI
        stats_sh = join(project_root, "scripts", "transform_combine-stats.sh")
        res_sh = subprocess.run(["bash", stats_sh, self.base_dir], capture_output=True, text=True)
        self.assertEqual(res_sh.returncode, 0, f"STDOUT: {res_sh.stdout}\nSTDERR: {res_sh.stderr}")
        self.assertTrue(exists(join(self.base_dir, "subcluster-parameters-combined.csv")))


if __name__ == "__main__":
    unittest.main()
