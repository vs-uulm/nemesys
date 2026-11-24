"""
Unit tests for reportCombiner functions and transformation scripts.
"""

import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from os.path import exists, join

from nemere.core.reportCombiner import (
    combine_fms_reports,
    combine_nemetyl_results,
    combine_nemetyl_statistics,
    combine_nemeftr_statistics,
    combine_condition_statistics,
    transform_nemeftr_cluster_statistics,
    runtitle_split,
    extract_sigma_refinement,
    _parse_tokenrefine_clustering,
    DEFAULT_FMS_XLS_OUTPUT,
    DEFAULT_NEMETYL_XLS_OUTPUT,
    DEFAULT_NEMEFTR_SCORETABLE_OUTPUT,
)
from nemere.core.reportWriter import CombinatorialClustersReport, IndividualClusterReport


class TestReportCombiner(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.base_dir = join(self.test_dir, "reports")
        os.makedirs(self.base_dir, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_runtitle_split(self):
        # Format: <segmenter>-<clusterer>-eps=<eps>-min_samples=<min_samples>-[merged|split|minCsize]
        title1 = "nemesys-DBSCAN-eps=6.0-min_samples=3-merged"
        res1 = runtitle_split(title1)
        self.assertEqual(res1, ["nemesys", "DBSCAN", "6.0", "3", "merged"])

        title2 = "zeros-DBSCANadjeps-eps=0.25-ms=5-split-minCsize"
        res2 = runtitle_split(title2)
        self.assertEqual(res2, ["zeros", "DBSCANadjeps", "0.25", "5", "split-minCsize"])

        title3 = "simple_run"
        res3 = runtitle_split(title3)
        self.assertEqual(res3, ["simple_run", "", "", "", ""])

    def test_extract_sigma_refinement(self):
        sig1, ref1 = extract_sigma_refinement("sig1.2-original")
        self.assertEqual(sig1, "1.2")
        self.assertEqual(ref1, "original")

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
            writer.writerow(["inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"])
            writer.writerow(["nemesys-s1.2", "0.50", "0.75", "0.90", "0.76", "0.10", "10", "2", "1", "15", "1.23"])

        with open(join(trace2_dir, "ScoreStatistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"])
            writer.writerow(["nemesys-s1.2", "0.60", "0.85", "0.95", "0.86", "0.08", "15", "1", "0", "18", "0.95"])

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

    def test_combine_nemetyl_results_modern_tokenrefine_format(self):
        run1 = join(self.base_dir, "ntp_trace", "nemesys-s0.9_zerocharPCAmocoSF_20261124-120000")
        run2 = join(self.base_dir, "dns_trace", "zeros_PCAmocoSF_20261124-120001")
        run3 = join(self.base_dir, "dhcp_trace", "tshark_20261124-120002")
        for d in (run1, run2, run3):
            os.makedirs(d, exist_ok=True)

        modern_header = [
            "tokenrefine", "clustering", "postProcess", "trace",
            "true positives", "false positives", "false negatives", "true negatives",
            "precision", "recall", "noise", "unknown", "total segs", "unique segs",
        ]
        with open(join(run1, "messagetype-combined-cluster-statistics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(modern_header)
            w.writerow([
                "nemesysle-sigma 1.2-emzcPCAmocoSF", "DBSCAN-eps 0.150 ms 3", "split+merged-minCsize",
                "ntp_trace", "100", "5", "10", "885", "0.95", "0.91", "2", "0", "100", "100",
            ])
        with open(join(run2, "messagetype-combined-cluster-statistics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(modern_header)
            w.writerow([
                "zeros-PCAmocoSF", "DBSCAN-eps 0.200 ms 4", "split",
                "dns_trace", "80", "10", "5", "905", "0.89", "0.94", "1", "0", "100", "100",
            ])
        with open(join(run3, "messagetype-combined-cluster-statistics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(modern_header)
            w.writerow([
                "tshark", "DBSCAN-eps 0.100 ms 2", "",
                "dhcp_trace", "90", "0", "0", "910", "1.0", "1.0", "0", "0", "100", "100",
            ])

        headers, rows, out_file = combine_nemetyl_results(self.base_dir)
        self.assertIsNotNone(out_file)
        self.assertTrue(exists(out_file))
        self.assertEqual(
            headers[:8],
            ["segmenter", "clusterer", "eps", "min_samples", "postpro", "sigma", "refinement", "trace"],
        )
        self.assertEqual(len(rows), 3)
        by_trace = {r[7]: r for r in rows}
        self.assertEqual(
            by_trace["ntp_trace"][:8],
            ["nemesysle", "DBSCAN", "0.150", "3", "split+merged-minCsize", "1.2", "emzcPCAmocoSF", "ntp_trace"],
        )
        self.assertEqual(
            by_trace["dns_trace"][:8],
            ["zeros", "DBSCAN", "0.200", "4", "split", "", "PCAmocoSF", "dns_trace"],
        )
        self.assertEqual(
            by_trace["dhcp_trace"][:8],
            ["tshark", "DBSCAN", "0.100", "2", "", "", "", "dhcp_trace"],
        )

    def test_parse_tokenrefine_clustering_short_sigma_and_report_writer_roundtrip(self):
        """Verify -s / -sig sigma forms parse cleanly and parsed legacy CSVs combine end-to-end."""
        parsed_s = _parse_tokenrefine_clustering("nemesys-s0.9-PCAmocoSF", "DBSCAN-eps=0.15 min_samples=3")
        self.assertEqual(parsed_s, ("nemesys", "DBSCAN", "0.15", "3", "0.9", "PCAmocoSF"))

        parsed_sig = _parse_tokenrefine_clustering("nemesys-sig1.2-original", "OPTICS-eps=0.30 ms 5")
        self.assertEqual(parsed_sig, ("nemesys", "OPTICS", "0.30", "5", "1.2", "original"))

        # Round-trip: write CSV via CombinatorialClustersReport using a legacy string runtitle,
        # then combine via combine_nemetyl_results.
        from nemere.core.message import RawMessage

        run_dir = join(self.base_dir, "dns_trace", "run_parsed_legacy")
        os.makedirs(run_dir, exist_ok=True)
        m1, m2, m3, m4 = RawMessage(b"aaaa"), RawMessage(b"aaab"), RawMessage(b"bbbb"), RawMessage(b"bbbc")
        gt = {m1: "req", m2: "req", m3: "resp", m4: "resp"}
        clusters = {0: [m1, m2], 1: [m3, m4]}
        comb = CombinatorialClustersReport(gt, pcap="dns_trace", reportPath=run_dir)
        comb.write(clusters, runtitle="nemesys-s0.9-PCAmocoSF-DBSCAN-eps=0.20-min_samples=4-split", ignoreUnknown=False)

        headers, rows, out_file = combine_nemetyl_results(self.base_dir)
        self.assertIsNotNone(out_file)
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            rows[0][:8],
            ["nemesys", "DBSCAN", "0.20", "4", "split", "0.9", "PCAmocoSF", "dns_trace"],
        )

        # Round-trip: IndividualClusterReport (segment-level) with legacy string -> transform_nemeftr_cluster_statistics
        seg_gt = {"s1": "timestamp:8", "s2": "timestamp:8", "s3": "chars:str", "s4": "chars:str"}
        seg_clusters = {"tf00": ["s1", "s2"], "tf01": ["s3", "s4"]}
        indiv = IndividualClusterReport(seg_gt, pcap="dns_trace", reportPath=run_dir)
        indiv.write(seg_clusters, runtitle="nemesys-s0.9-emzcPCAmocoSF-DBSCANadjepsClusterer-eps=0.12-min_samples=4")

        t_headers, t_rows, _mppr, t_out = transform_nemeftr_cluster_statistics(self.base_dir)
        self.assertIsNotNone(t_out)
        self.assertEqual(len(t_rows), 1)
        self.assertEqual(t_rows[0][1], "dns_trace")
        self.assertAlmostEqual(t_rows[0][2], 1.0)
        self.assertIn("nemesys-s0.9-emzcPCAmocoSF", t_rows[0][0])

    def test_combine_nemetyl_statistics(self):
        run1 = join(self.base_dir, "ntp_trace", "run1")
        run2 = join(self.base_dir, "dns_trace", "run2")
        os.makedirs(run1, exist_ok=True)
        os.makedirs(run2, exist_ok=True)

        for d, trace in [(run1, "ntp"), (run2, "dns")]:
            with open(join(d, "messagetype-cluster-statistics.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["tokenrefine", "clustering", "postProcess", "trace", "conciseness"])
                w.writerow(["nemesys-sigma 0.9", "DBSCAN-eps 0.150 ms 3", "split", trace, "1.0"])
            with open(join(d, "NEMETYL-performance-statistics.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["script", "pcap", "segmentation"])
                w.writerow(["nemetyl_eval.py", trace, "0.42"])

        res = combine_nemetyl_statistics(self.base_dir)
        self.assertIn("messagetype-cluster-statistics", res)
        self.assertIn("NEMETYL-performance-statistics", res)
        self.assertNotIn("exotic-values-statistics", res)
        with open(res["NEMETYL-performance-statistics"], "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        self.assertEqual(lines[0], "script,pcap,segmentation")
        self.assertEqual(len(lines), 3)

    def test_transform_nemeftr_cluster_statistics_legacy_and_modern(self):
        run1 = join(self.base_dir, "ntp_trace", "run_modern")
        run2 = join(self.base_dir, "dns_trace", "run_legacy")
        os.makedirs(run1, exist_ok=True)
        os.makedirs(run2, exist_ok=True)

        with open(join(run1, "segment-cluster-statistics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "tokenrefine", "clustering", "postProcess", "trace", "conciseness",
                "cluster_label", "most_freq_type", "precision", "recall", "cluster_size",
            ])
            w.writerow([
                "nemesys-sigma 1.2-emzcPCAmocoSF", "DBSCAN-eps 0.150 ms 3", "",
                "ntp_trace", "1.0", "tf00", "timestamp:8", "0.95", "0.60", "20",
            ])
            w.writerow([
                "nemesys-sigma 1.2-emzcPCAmocoSF", "DBSCAN-eps 0.150 ms 3", "",
                "ntp_trace", "1.0", "tf01", "timestamp:4", "0.80", "0.30", "10",
            ])
            w.writerow([
                "nemesys-sigma 1.2-emzcPCAmocoSF", "DBSCAN-eps 0.150 ms 3", "",
                "ntp_trace", "1.0", "NOISE", "{'flags'}", "ratio:", "0.10", "3",
            ])

        with open(join(run2, "segment-cluster-statistics.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "run_title", "trace", "conciseness",
                "cluster_label", "most_freq_type", "precision", "recall", "cluster_size",
            ])
            w.writerow(["zeros-PCAmocoSF", "dns_trace", "1.0", "tf00", "chars:str", "0.70", "0.85", "15"])

        headers, rows, mppr_rows, out_file = transform_nemeftr_cluster_statistics(self.base_dir)
        self.assertIsNotNone(out_file)
        self.assertTrue(exists(out_file))
        self.assertEqual(headers, ["analysis", "atrace", "mppr", "NOISE", "chars", "timestamp"])
        self.assertEqual(len(rows), 2)
        # Sorted ascending by mppr: dns (0.70) before ntp (0.80)
        self.assertEqual(rows[0][1], "dns_trace")
        self.assertAlmostEqual(rows[0][2], 0.70)
        self.assertEqual(rows[1][1], "ntp_trace")
        self.assertAlmostEqual(rows[1][2], 0.80)
        # timestamp recall summed across tf00 (0.60) + tf01 (0.30)
        ts_idx = headers.index("timestamp")
        self.assertAlmostEqual(rows[1][ts_idx], 0.90)
        self.assertAlmostEqual(mppr_rows[0][1], 0.70)

        # Overwrite protection
        with self.assertRaises(FileExistsError):
            transform_nemeftr_cluster_statistics(self.base_dir, overwrite=False)

        # Combine raw NEMEFTR CSVs as well
        combined = combine_nemeftr_statistics(self.base_dir)
        self.assertIn("segment-cluster-statistics", combined)
        self.assertTrue(exists(combined["segment-cluster-statistics"]))
        with open(combined["segment-cluster-statistics"], "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        self.assertEqual(len(lines), 5)  # 1 header + 4 data rows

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
        combine_script = join(project_root, "batch", "combine-reports.py")

        # 1. Test combine-reports.py nemesys-fms CLI
        sub = join(self.base_dir, "cli_trace", "run")
        os.makedirs(sub, exist_ok=True)
        with open(join(sub, "ScoreStatistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["inference", "min", "mean", "max", "median", "std", "exactcount", "offbyonecount", "offbymorecount", "trueboundcount", "runtime"])
            writer.writerow(["test_inf", "0.1", "0.9", "1.0", "0.9", "0.05", "5", "0", "0", "6", "0.5"])

        res_fms = subprocess.run([sys.executable, combine_script, "nemesys-fms", self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_fms.returncode, 0, f"STDOUT: {res_fms.stdout}\nSTDERR: {res_fms.stderr}")
        self.assertTrue(exists(join(self.base_dir, DEFAULT_FMS_XLS_OUTPUT)))

        # 2. Test combine-reports.py nemetyl CLI
        nemetyl_sub = join(self.base_dir, "sig1.2-original")
        os.makedirs(nemetyl_sub, exist_ok=True)
        with open(join(nemetyl_sub, "messagetype-combined-cluster-statistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_title", "trace", "clusters", "precision", "recall"])
            writer.writerow(["nemesys-DBSCAN-eps=6.0-min_samples=3", "dns", "3", "0.9", "0.8"])

        res_nemetyl = subprocess.run([sys.executable, combine_script, "nemetyl", self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_nemetyl.returncode, 0, f"STDOUT: {res_nemetyl.stdout}\nSTDERR: {res_nemetyl.stderr}")
        self.assertTrue(exists(join(self.base_dir, DEFAULT_NEMETYL_XLS_OUTPUT)))

        # 3. Test combine-reports.py pca-stats CLI
        with open(join(sub, "subcluster-parameters.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["trace", "cluster", "k", "eps"])
            writer.writerow(["dns", "0", "4", "0.5"])

        res_stats = subprocess.run([sys.executable, combine_script, "pca-stats", self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_stats.returncode, 0, f"STDOUT: {res_stats.stdout}\nSTDERR: {res_stats.stderr}")
        self.assertTrue(exists(join(self.base_dir, "subcluster-parameters-combined.csv")))

        # 4. Test combine-reports.py nemeftr CLI
        nemeftr_sub = join(self.base_dir, "ntp_trace", "cluster_run")
        os.makedirs(nemeftr_sub, exist_ok=True)
        with open(join(nemeftr_sub, "segment-cluster-statistics.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run_title", "trace", "conciseness", "cluster_label", "most_freq_type", "precision", "recall", "cluster_size"])
            writer.writerow(["nemesys-s1.2", "ntp", "1.0", "tf00", "timestamp:8", "0.92", "0.88", "25"])

        res_nemeftr = subprocess.run([sys.executable, combine_script, "nemeftr", "-q", self.base_dir], env=env, capture_output=True, text=True)
        self.assertEqual(res_nemeftr.returncode, 0, f"STDOUT: {res_nemeftr.stdout}\nSTDERR: {res_nemeftr.stderr}")
        self.assertTrue(exists(join(self.base_dir, DEFAULT_NEMEFTR_SCORETABLE_OUTPUT)))
        self.assertTrue(exists(join(self.base_dir, "segment-cluster-statistics-combined.csv")))


if __name__ == "__main__":
    unittest.main()
