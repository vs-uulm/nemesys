"""
Unit tests for nemere.core.reportWriter classes and calculations.
"""

import os
import tempfile
import unittest
from nemere.core.reportWriter import CombinatorialClustersReport, IndividualClusterReport, SegmentClusterReport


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
        report.reportPath = self.report_path
        report.write(clusters, runtitle="test_run", ignoreUnknown=False)

        # Total elements = 17
        self.assertEqual(report.segTotal, 17)
        self.assertEqual(report.segUniqu, 17)

        # TP pairs:
        # Cluster A: "x": 5 -> binom(5, 2) = 10; "o": 1 -> binom(1, 2) = 0. Total = 10.
        # Cluster B: "o": 4 -> binom(4, 2) = 6; "x": 1 -> 0; "#": 1 -> 0. Total = 6.
        # Cluster C: "x": 2 -> binom(2, 2) = 1; "#": 3 -> binom(3, 2) = 3. Total = 4.
        # Total TP = 10 + 6 + 4 = 20.
        self.assertEqual(report.tp, 20)

        # TP + FP = binom(6, 2) + binom(6, 2) + binom(5, 2) = 15 + 15 + 10 = 40.
        self.assertEqual(report.tpfp, 40)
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
        self.assertEqual(report.segTotal, 5)
        self.assertEqual(report.tp, 2)  # cluster A: binom(2,2)=1; cluster B: binom(2,2)=1. Total=2.
        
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
        report.reportPath = self.report_path
        report.write(clusters, runtitle="test_individual")

        # 2 clusters ("A", "B") vs 3 total types ("x", "o", "noise_type") -> conciseness = 2/3
        self.assertAlmostEqual(report.conciseness, 2 / 3)
        self.assertTrue(report.hasNoise)
        self.assertEqual(report.numNoise, 1)

        # Cluster A: most frequent = "x" (3 / 4 elements = 0.75 precision), 3 / 4 "x" overall = 0.75 recall
        pr_A = next(pr for pr in report.precisionRecallList if pr is not None and pr[0] == "A")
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


if __name__ == '__main__':
    unittest.main()
