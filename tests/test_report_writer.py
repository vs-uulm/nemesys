"""
Unit tests for nemere.core.reportWriter classes and calculations.
"""

from collections import OrderedDict
import csv
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from nemere.core.evaluationHelpers import TitleBuilder, TitleBuilderSens
from nemere.core.reportWriter import (
    ClusteringReport,
    CombinatorialClustersReport,
    IndividualClusterReport,
    SegmentClusterReport,
    plot_multi_segment_lines,
)


class TestReportWriter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.report_path = self.temp_dir.name

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_combinatorial_clusters_report_math(self):
        """
        Verify the combinatorial metrics (TP, FP, FN, TN, precision, recall)
        calculated by CombinatorialClustersReport against known groundtruth and clusters.
        """
        groundtruth = {
            "x0": "x", "x1": "x", "x2": "x", "x3": "x", "x4": "x", "x5": "x", "x6": "x", "x7": "x",
            "o0": "o", "o1": "o", "o2": "o", "o3": "o", "o4": "o",
            "#0": "#", "#1": "#", "#2": "#", "#3": "#"
        }
        clusters = {
            "A": ["x1", "x2", "x3", "x4", "x5", "o1"],
            "B": ["x6", "o2", "o3", "o4", "o0", "#1"],
            "C": ["x7", "x0", "#2", "#3", "#0"],
        }

        report = CombinatorialClustersReport(groundtruth, pcap="test_trace")
        report.report_path = self.report_path
        report.write(clusters, runtitle="test_run", ignoreUnknown=False)

        # Total elements = 17
        self.assertEqual(report.total_segments, 17)
        self.assertEqual(report.unique_segments, 17)

        # TP pairs:
        # Cluster A: "x": 5 -> binom(5, 2) = 10; "o": 1 -> binom(1, 2) = 0. Total = 10.
        # Cluster B: "o": 4 -> binom(4, 2) = 6; "x": 1 -> 0; "#": 1 -> 0. Total = 6.
        # Cluster C: "x": 2 -> binom(2, 2) = 1; "#": 3 -> binom(3, 2) = 3. Total = 4.
        # Total TP = 10 + 6 + 4 = 20.
        self.assertEqual(report.true_positives, 20)

        # TP + FP = binom(6, 2) + binom(6, 2) + binom(5, 2) = 15 + 15 + 10 = 40.
        self.assertEqual(report.true_and_false_positives, 40)
        self.assertAlmostEqual(report.precision, 20 / 40)

        # Recall = TP / (TP + FN)
        self.assertGreater(report.recall, 0.0)
        self.assertLessEqual(report.recall, 1.0)

        # Check CSV generation
        csv_file = os.path.join(self.report_path, "segment-combined-cluster-statistics.csv")
        self.assertTrue(os.path.exists(csv_file))

    def test_combinatorial_clusters_report_decoupled_calculation_and_save(self):
        """
        Verify that calling .calculate() performs statistics in-memory without creating files,
        and .save() or .export_csv() explicitly serializes to the given path.
        """
        groundtruth = {
            "x0": "x", "x1": "x", "x2": "x",
            "o0": "o", "o1": "o",
        }
        clusters = {
            "A": ["x0", "x1"],
            "B": ["x2", "o0", "o1"],
        }

        report = CombinatorialClustersReport(groundtruth, pcap="test_trace", reportPath=self.report_path)
        stats = report.calculate(clusters, ignoreUnknown=False)

        self.assertIsInstance(stats, dict)
        self.assertEqual(report.total_segments, 5)
        self.assertEqual(report.unique_segments, 5)
        self.assertEqual(report.true_positives, 2)  # cluster A: binom(2,2)=1; cluster B: binom(2,2)=1. Total=2.
        self.assertEqual(stats["segTotal"], 5)
        self.assertEqual(stats["segUniqu"], 5)
        self.assertEqual(stats["tp"], 2)
        
        # Ensure NO files were created during .calculate()
        self.assertEqual(os.listdir(self.report_path), [])

        # Explicit export to custom path
        custom_csv = os.path.join(self.report_path, "custom_combinatorial.csv")
        saved_path = report.export_csv(path=custom_csv, runtitle="custom_run")
        self.assertEqual(saved_path, custom_csv)
        self.assertTrue(os.path.exists(custom_csv))

    def test_individual_cluster_report(self):
        """
        Verify precision, recall, conciseness and noise handling in IndividualClusterReport.
        """
        groundtruth = {
            "x0": "x", "x1": "x", "x2": "x", "x3": "x",
            "o0": "o", "o1": "o",
            "n0": "noise_type"
        }
        clusters = {
            "A": ["x0", "x1", "x2", "o0"],
            "B": ["x3", "o1"],
            "Noise": ["n0"]
        }

        report = IndividualClusterReport(groundtruth, pcap="test_trace")
        report.report_path = self.report_path
        report.write(clusters, runtitle="test_individual")

        # 2 clusters ("A", "B") vs 3 total types ("x", "o", "noise_type") -> conciseness = 2/3
        self.assertAlmostEqual(report.conciseness, 2 / 3)
        self.assertTrue(report.has_noise)
        self.assertEqual(report.num_noise, 1)

        # Cluster A: most frequent = "x" (3 / 4 elements = 0.75 precision), 3 / 4 "x" overall = 0.75 recall
        pr_A = next(pr for pr in report.precision_recall_list if pr is not None and pr[0] == "A")
        self.assertEqual(pr_A[1], "x")
        self.assertAlmostEqual(pr_A[2], 3 / 4)
        self.assertAlmostEqual(pr_A[3], 3 / 4)

    def test_individual_cluster_report_decoupled_calculation_and_save(self):
        """
        Verify that IndividualClusterReport.calculate() does not create files,
        and .save() explicitly creates the CSV.
        """
        groundtruth = {
            "x0": "x", "x1": "x", "x2": "x",
            "o0": "o", "o1": "o"
        }
        clusters = {
            "A": ["x0", "x1"],
            "B": ["x2", "o0", "o1"]
        }

        report = IndividualClusterReport(groundtruth, pcap="test_trace", reportPath=self.report_path)
        pr_list = report.calculate(clusters)

        self.assertIsInstance(pr_list, list)
        self.assertEqual(len(pr_list), 2)
        self.assertEqual(report.conciseness, 1.0)  # 2 clusters / 2 types
        
        # Ensure NO files were created during .calculate()
        self.assertEqual(os.listdir(self.report_path), [])

        # Explicit save
        custom_csv = os.path.join(self.report_path, "custom_individual.csv")
        saved_path = report.save(path=custom_csv, runtitle={"tokenizer": "test", "tokenParams": None, "refinement": None, "clusterer": "dbscan", "clusterParams": "eps=0.5", "postProcess": None})
        self.assertEqual(saved_path, custom_csv)
        self.assertTrue(os.path.exists(custom_csv))
        with open(custom_csv, "r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0][:3], ["tokenrefine", "clustering", "postProcess"])
        self.assertEqual(rows[1][:3], ["test", "dbscan-eps=0.5", ""])

    def test_parse_runtitle_and_inference_columns_legacy_strings(self):
        """Verify structured legacy hyphen-delimited runtitle strings decompose into canonical metadata."""
        parsed = ClusteringReport.parse_runtitle("nemesys-dbscan-eps=0.12-min_samples=5-split")
        self.assertEqual(parsed, {
            "tokenizer": "nemesys",
            "tokenParams": None,
            "refinement": None,
            "clusterer": "dbscan",
            "clusterParams": "eps=0.12 min_samples=5",
            "postProcess": "split",
        })
        self.assertEqual(
            ClusteringReport.inference_columns("nemesys-dbscan-eps=0.12-min_samples=5-split"),
            OrderedDict([
                ("tokenrefine", "nemesys"),
                ("clustering", "dbscan-eps=0.12 min_samples=5"),
                ("postProcess", "split"),
            ]),
        )

        parsed_leading_post = ClusteringReport.parse_runtitle("merged-nemesys-optics-eps=0.3-min_samples=3-minCsize")
        self.assertEqual(parsed_leading_post, {
            "tokenizer": "nemesys",
            "tokenParams": None,
            "refinement": None,
            "clusterer": "optics",
            "clusterParams": "eps=0.3 min_samples=3",
            "postProcess": "merged-minCsize",
        })

        parsed_ref = ClusteringReport.parse_runtitle("nemesys-original-dbscan-eps=0.12-min_samples=5")
        self.assertEqual(parsed_ref, {
            "tokenizer": "nemesys",
            "tokenParams": None,
            "refinement": "original",
            "clusterer": "dbscan",
            "clusterParams": "eps=0.12 min_samples=5",
            "postProcess": None,
        })

        parsed_sigma = ClusteringReport.parse_runtitle("nemesys-s0.9-pca-dbscan-eps=0.50-min_samples=5-split")
        self.assertEqual(parsed_sigma, {
            "tokenizer": "nemesys",
            "tokenParams": "s0.9",
            "refinement": "pca",
            "clusterer": "dbscan",
            "clusterParams": "eps=0.50 min_samples=5",
            "postProcess": "split",
        })
        self.assertEqual(
            ClusteringReport.inference_columns("nemesys-s0.9-pca-dbscan-eps=0.50-min_samples=5-split"),
            OrderedDict([
                ("tokenrefine", "nemesys-s0.9-pca"),
                ("clustering", "dbscan-eps=0.50 min_samples=5"),
                ("postProcess", "split"),
            ]),
        )

        parsed_generic = ClusteringReport.parse_runtitle("test-run-eps=0.50-min_samples=5")
        self.assertEqual(parsed_generic, {
            "tokenizer": "test",
            "tokenParams": None,
            "refinement": None,
            "clusterer": "run",
            "clusterParams": "eps=0.50 min_samples=5",
            "postProcess": None,
        })

    def test_parse_runtitle_matches_titlebuilder_plot_title_and_dict(self):
        """Verify TitleBuilder / TitleBuilderSens plotTitle strings parse equivalently to .dict."""
        from sklearn.cluster import DBSCAN, OPTICS

        dbscan = DBSCAN(eps=0.125, min_samples=4)
        tb = TitleBuilder("nemesys", "emzcPCAmocoSF", 1.2, dbscan)
        tb.post_process = "split+merged"
        self.assertEqual(
            ClusteringReport.inference_columns(tb.plot_title),
            ClusteringReport.inference_columns(tb.dict),
        )

        optics = OPTICS(min_samples=6, max_eps=0.5)
        tb_optics = TitleBuilder("zeros", "PCAmocoSF", None, optics)
        self.assertEqual(
            ClusteringReport.inference_columns(tb_optics.plot_title),
            ClusteringReport.inference_columns(tb_optics.dict),
        )

        # TitleBuilderSens format with sensitivity S
        sens_title = "nemesys-sigma 1.2-emzcPCAmocoSF DBSCANadjepsClusterer S 5.0 eps 0.120 ms 4"
        self.assertEqual(
            ClusteringReport.inference_columns(sens_title),
            OrderedDict([
                ("tokenrefine", "nemesys-sigma 1.2-emzcPCAmocoSF"),
                ("clustering", "DBSCANadjepsClusterer-S 5.0 eps 0.120 ms 4"),
                ("postProcess", ""),
            ]),
        )

        # TitleBuilderSens instance with mock DBSCANsegmentClusterer-like class
        from nemere.inference.templates import DBSCANsegmentClusterer

        fake_clusterer = object.__new__(DBSCANsegmentClusterer)
        fake_clusterer.S = 5.0
        fake_clusterer.eps = 0.25
        fake_clusterer.min_samples = 7
        tb_sens = TitleBuilderSens("tshark", None, None, fake_clusterer)
        self.assertEqual(
            ClusteringReport.inference_columns(tb_sens.plot_title),
            ClusteringReport.inference_columns(tb_sens.dict),
        )

    def test_parse_runtitle_opaque_strings_fallback_to_run_title(self):
        """Verify unstructured/opaque runtitles fall back to a single run_title column."""
        for opaque in ("test_run", "custom_run", "run1", "", "   ", "single-label"):
            self.assertIsNone(ClusteringReport.parse_runtitle(opaque))
            self.assertEqual(
                ClusteringReport.inference_columns(opaque),
                OrderedDict([("run_title", opaque)]),
            )

    def test_inference_columns_handles_partial_dict(self):
        """Verify partial metadata dicts with omitted keys do not raise KeyError."""
        cols = ClusteringReport.inference_columns({"tokenizer": "tshark", "clusterer": "DBSCAN"})
        self.assertEqual(
            cols,
            OrderedDict([
                ("tokenrefine", "tshark"),
                ("clustering", "DBSCAN"),
                ("postProcess", ""),
            ]),
        )

    def test_csv_headers_for_structured_string_vs_opaque_string(self):
        """Verify IndividualClusterReport and CombinatorialClustersReport emit structured columns for parsed strings."""
        groundtruth = {"x0": "x", "x1": "x", "o0": "o", "o1": "o"}
        clusters = {"A": ["x0", "x1"], "B": ["o0", "o1"]}
        structured_title = "nemesys-s0.9-PCAmocoSF-DBSCAN-eps=0.20-min_samples=4-split"

        comb = CombinatorialClustersReport(groundtruth, pcap="dns_trace", reportPath=self.report_path)
        comb_csv = os.path.join(self.report_path, "structured_comb.csv")
        comb.calculate(clusters, ignoreUnknown=False)
        comb.export_csv(path=comb_csv, runtitle=structured_title)
        with open(comb_csv, "r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0][:4], ["tokenrefine", "clustering", "postProcess", "trace"])
        self.assertEqual(rows[1][:4], ["nemesys-s0.9-PCAmocoSF", "DBSCAN-eps=0.20 min_samples=4", "split", "dns_trace"])

        indiv = IndividualClusterReport(groundtruth, pcap="dns_trace", reportPath=self.report_path)
        indiv_csv = os.path.join(self.report_path, "structured_indiv.csv")
        indiv.calculate(clusters)
        indiv.export_csv(path=indiv_csv, runtitle=structured_title)
        with open(indiv_csv, "r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0][:4], ["tokenrefine", "clustering", "postProcess", "trace"])
        self.assertEqual(rows[1][:4], ["nemesys-s0.9-PCAmocoSF", "DBSCAN-eps=0.20 min_samples=4", "split", "dns_trace"])

        opaque_csv = os.path.join(self.report_path, "opaque_comb.csv")
        comb.export_csv(path=opaque_csv, runtitle="opaque_custom_run")
        with open(opaque_csv, "r", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0][:2], ["run_title", "trace"])
        self.assertEqual(rows[1][:2], ["opaque_custom_run", "dns_trace"])

    def test_segment_cluster_report_build_out_filename_with_dict_runtitle(self):
        """Verify SegmentClusterReport._buildOutFilename serializes dict runtitles cleanly."""
        report = SegmentClusterReport(pcap="dns_trace", reportPath=self.report_path)
        fn_dict = report._build_out_filename({
            "tokenizer": "tshark",
            "tokenParams": None,
            "refinement": None,
            "clusterer": "DBSCAN",
            "clusterParams": "eps 0.200 ms 4",
            "postProcess": None,
        })
        self.assertEqual(
            fn_dict,
            os.path.join(self.report_path, "segmentclusters-tshark-DBSCAN-eps 0.200 ms 4-dns_trace.csv"),
        )
        fn_str = report._build_out_filename("myrun")
        self.assertEqual(
            fn_str,
            os.path.join(self.report_path, "segmentclusters-myrun-dns_trace.csv"),
        )

    def test_plot_multi_segment_lines_accepts_precomputed_report_without_writing_csv(self):
        """Passing an explicit IndividualClusterReport annotates plots without implicitly writing a CSV."""
        groundtruth = {"x0": "x", "x1": "x", "o0": "o"}
        clusters = {"A": ["x0", "x1"], "B": ["o0"]}
        report = IndividualClusterReport(groundtruth, pcap="dns_trace", reportPath=self.report_path)
        report.calculate(clusters)

        specimens = MagicMock()
        specimens.pcap_file_name = "dns_trace.pcap"

        with patch("nemere.visualization.multiPlotter.MultiMessagePlotter") as mock_mmp_cls:
            mock_mmp = mock_mmp_cls.return_value
            plot_multi_segment_lines(
                [("A", []), ("B", [])],
                specimens,
                pagetitle="test_plot",
                report_folder=self.report_path,
                report=report,
            )
            mock_mmp.text_in_each_ax.assert_called_once_with(
                ["precision = 1.00\nrecall = 1.00", "precision = 1.00\nrecall = 1.00"]
            )
            mock_mmp.write_or_show_figure.assert_called_once_with(plotfolder=self.report_path)
        self.assertEqual(os.listdir(self.report_path), [])


if __name__ == '__main__':
    unittest.main()
