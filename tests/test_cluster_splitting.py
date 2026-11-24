"""
Unit tests for nemere.alignment.clusterSplitting and CSV export via activateCVSout.
"""

import os
import csv
import tempfile
import unittest
from unittest.mock import MagicMock
from collections import Counter

from nemere.alignment.clusterSplitting import ClusterSplitter, RelaxedExoticClusterSplitter


class TestClusterSplittingCSVOut(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.orig_exoticValueStats = ClusterSplitter.exotic_value_stats
        self.csv_path = os.path.join(self.temp_dir.name, "exotic-values-statistics.csv")
        ClusterSplitter.exotic_value_stats = self.csv_path

    def tearDown(self):
        ClusterSplitter.exotic_value_stats = self.orig_exoticValueStats
        self.temp_dir.cleanup()

    def test_activate_csv_out_string_runtitle(self):
        """
        Test activateCVSout with a structured legacy string runtitle and verify parsed inference columns in CSV.
        """
        splitter = ClusterSplitter(3, {}, {}, None)
        runtitle = "test-run-eps=0.50-min_samples=5"
        trace = "dns_test.pcap"
        cluster_precisions = {0: 0.85, 1: 1.0}

        splitter.activate_csv_out(runtitle, trace, cluster_precisions)

        val_counts_field0 = Counter({(1,): 10, (2,): 5, (3,): 2})
        val_counts_field1 = Counter({(4,): 8})
        val_counts = {0: val_counts_field0, 1: val_counts_field1}

        splitter._write_csv_line(0, clusterSize=17, exotic=[0, 1], valCounts4fields=val_counts)

        self.assertTrue(os.path.exists(self.csv_path))

        with open(self.csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))

        expected_header = [
            'tokenrefine', 'clustering', 'postProcess',
            'trace', 'cluster_label', 'precision', 'cluster_size', 'field',
            'num_vals', 'maxdiff_n', 'maxdiff_v', 'sum<n', 'sum>=n', 'mean<n', 'mean>=n',
            'stdev<n', 'stdev>=n', 'median<n', 'median>=n'
        ]
        self.assertEqual(rows[0], expected_header)

        # Field 0 row (len(scnt) > 1 -> scnt = [2, 5, 10], diffs = [3, 5], argmax+1 = 2)
        row1 = rows[1]
        self.assertEqual(row1[0], "test")
        self.assertEqual(row1[1], "run-eps=0.50 min_samples=5")
        self.assertEqual(row1[2], "")
        self.assertEqual(row1[3], trace)
        self.assertEqual(row1[4], "0")
        self.assertEqual(float(row1[5]), 0.85)
        self.assertEqual(row1[6], "17")
        self.assertEqual(row1[7], "0")
        self.assertEqual(row1[8], "3")  # num_vals

        # Field 1 row (len(scnt) == 1 -> single value, empty stats)
        row2 = rows[2]
        self.assertEqual(row2[0], "test")
        self.assertEqual(row2[1], "run-eps=0.50 min_samples=5")
        self.assertEqual(row2[2], "")
        self.assertEqual(row2[3], trace)
        self.assertEqual(row2[4], "0")
        self.assertEqual(float(row2[5]), 0.85)
        self.assertEqual(row2[6], "17")
        self.assertEqual(row2[7], "1")
        self.assertEqual(row2[8], "1")  # num_vals
        self.assertEqual(row2[9:], [""] * 10)

    def test_activate_csv_out_unstructured_string_fallback(self):
        """
        Verify opaque/unstructured string runtitles still fall back to a single run_title column.
        """
        splitter = ClusterSplitter(3, {}, {}, None)
        runtitle = "opaque_custom_label"
        trace = "dns_test.pcap"
        splitter.activate_csv_out(runtitle, trace, {0: 0.85})

        val_counts = {0: Counter({(1,): 10, (2,): 5})}
        splitter._write_csv_line(0, clusterSize=15, exotic=[0], valCounts4fields=val_counts)

        with open(self.csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))

        expected_header = [
            'run_title', 'trace', 'cluster_label', 'precision', 'cluster_size', 'field',
            'num_vals', 'maxdiff_n', 'maxdiff_v', 'sum<n', 'sum>=n', 'mean<n', 'mean>=n',
            'stdev<n', 'stdev>=n', 'median<n', 'median>=n'
        ]
        self.assertEqual(rows[0], expected_header)
        self.assertEqual(rows[1][0], runtitle)
        self.assertEqual(rows[1][1], trace)
        self.assertEqual(rows[1][2], "0")
        self.assertEqual(float(rows[1][3]), 0.85)

    def test_activate_csv_out_dict_runtitle(self):
        """
        Test activateCVSout with a dict runtitle (inference parameters) and verify inference columns in CSV.
        """
        splitter = ClusterSplitter(3, {}, {}, None)
        runtitle_dict = {
            "tokenizer": "nemesys",
            "tokenParams": "s0.9",
            "refinement": "pca",
            "clusterer": "dbscan",
            "clusterParams": "eps0.5",
            "postProcess": "refined"
        }
        trace = "ntp_test.pcap"
        cluster_precisions = {2: 0.92}

        splitter.activate_csv_out(runtitle_dict, trace, cluster_precisions)

        val_counts = {0: Counter({(1, 0): 4, (2, 0): 6})}
        splitter._write_csv_line(2, clusterSize=10, exotic=[0], valCounts4fields=val_counts)

        self.assertTrue(os.path.exists(self.csv_path))

        with open(self.csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))

        expected_header = [
            'tokenrefine', 'clustering', 'postProcess',
            'trace', 'cluster_label', 'precision', 'cluster_size', 'field',
            'num_vals', 'maxdiff_n', 'maxdiff_v', 'sum<n', 'sum>=n', 'mean<n', 'mean>=n',
            'stdev<n', 'stdev>=n', 'median<n', 'median>=n'
        ]
        self.assertEqual(rows[0], expected_header)

        row1 = rows[1]
        self.assertEqual(row1[0], "nemesys-s0.9-pca")
        self.assertEqual(row1[1], "dbscan-eps0.5")
        self.assertEqual(row1[2], "refined")
        self.assertEqual(row1[3], trace)
        self.assertEqual(row1[4], "2")
        self.assertEqual(float(row1[5]), 0.92)
        self.assertEqual(row1[6], "10")
        self.assertEqual(row1[7], "0")

    def test_multiple_writes_append_rows_without_duplicate_header(self):
        """
        Verify multiple _writeCSVline calls append rows to the same CSV file without re-writing headers.
        """
        splitter = ClusterSplitter(3, {}, {}, None)
        splitter.activate_csv_out("run1", "trace1.pcap", {0: 0.8, 1: 0.9})

        val_counts = {0: Counter({(1,): 3, (2,): 3})}
        splitter._write_csv_line(0, clusterSize=6, exotic=[0], valCounts4fields=val_counts)
        splitter._write_csv_line(1, clusterSize=6, exotic=[0], valCounts4fields=val_counts)

        with open(self.csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))

        # 1 header + 2 data rows
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1][2], "0")
        self.assertEqual(rows[2][2], "1")

    def test_no_csv_written_when_not_activated(self):
        """
        Verify that _writeCSVline does not produce a CSV when activateCVSout was not called.
        """
        splitter = ClusterSplitter(3, {}, {}, None)
        val_counts = {0: Counter({(1,): 5, (2,): 5})}
        splitter._write_csv_line(0, clusterSize=10, exotic=[0], valCounts4fields=val_counts)

        self.assertFalse(os.path.exists(self.csv_path))

    def test_missing_cluster_label_raises_assertion(self):
        """
        Verify that _writeCSVline raises AssertionError if cluster label is not in clusterPrecisions.
        """
        splitter = ClusterSplitter(3, {}, {}, None)
        splitter.activate_csv_out("run_title", "trace.pcap", {0: 1.0})
        val_counts = {0: Counter({(1,): 2})}

        with self.assertRaises(AssertionError):
            splitter._write_csv_line(999, clusterSize=2, exotic=[0], valCounts4fields=val_counts)

    def test_get_pivot_field_ids_with_activated_csv_out(self):
        """
        Verify _getPivotFieldIds triggers CSV export when activateCVSout is enabled.
        """
        splitter = ClusterSplitter(fieldLenThresh=4, alignedClusters={}, messageClusters={}, segmentedMessages=None)
        splitter.activate_csv_out("run_pivots", "trace_pivots.pcap", {0: 1.0})

        # Field 0: 6 messages with 2 distinct values, count 3 each (cnt > freqThresh 2)
        seg1 = MagicMock(values=(1, 2), length=2)
        seg2 = MagicMock(values=(3, 4), length=2)
        field0 = [seg1, seg1, seg1, seg2, seg2, seg2]

        # Field 1: only single distinct value (valAmount <= 1, not pivot)
        seg_const = MagicMock(values=(5,), length=1)
        field1 = [seg_const] * 6

        fields = [field0, field1]
        pivots = splitter._get_pivot_field_ids(fields, freqThresh=2, aNum=0)

        self.assertEqual(pivots, [0])
        self.assertTrue(os.path.exists(self.csv_path))

        with open(self.csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))

        # 1 header row + 1 data row for pivot field 0
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][5], "0")  # field index 0

    def test_relaxed_exotic_cluster_splitter_csv_export(self):
        """
        Verify RelaxedExoticClusterSplitter._getPivotFieldIds triggers CSV export with preExotic fields.
        """
        splitter = RelaxedExoticClusterSplitter(fieldLenThresh=4, alignedClusters={}, messageClusters={}, segmentedMessages=None)
        splitter.activate_csv_out("relaxed_run", "relaxed_trace.pcap", {0: 0.75})

        seg1 = MagicMock(values=(10,), length=1)
        seg2 = MagicMock(values=(20,), length=1)
        field0 = [seg1, seg2, seg1, seg1]
        fields = [field0]

        _ = splitter._get_pivot_field_ids(fields, freqThresh=2, aNum=0)

        self.assertTrue(os.path.exists(self.csv_path))
        with open(self.csv_path, "r", newline="") as f:
            rows = list(csv.reader(f))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][0], "relaxed_run")
        self.assertEqual(rows[1][2], "0")
        self.assertEqual(float(rows[1][3]), 0.75)


if __name__ == '__main__':
    unittest.main()
