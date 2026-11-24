"""
Unit tests for parameterized and dynamic heuristics in analyzers and cluster merging.
"""

import unittest
from collections import OrderedDict
from unittest.mock import patch
import numpy

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value, BitCongruenceGauss, _filter_cut_positions
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator
from nemere.alignment.clusterMerging import ClusterMerger
from nemere.alignment.alignMessages import TypeIdentificationByAlignment, SegmentedMessages


class TestAnalyzersParameterization(unittest.TestCase):

    def test_value_analyzer_default_and_custom_epsfact(self):
        # Create message with known extreme drops
        data = bytes([10, 250, 10, 250, 15, 240, 5])
        msg = RawMessage(data)
        
        # Default epsfact is 0.3
        v_default = Value(msg)
        self.assertEqual(v_default.epsfact, 0.3)
        segs_default = v_default.message_segmentation()
        self.assertGreater(len(segs_default), 1)

        # Custom epsfact via constructor
        v_custom = Value(msg, epsfact=0.1)
        self.assertEqual(v_custom.epsfact, 0.1)

        # Custom epsfact via setAnalysisParams
        v_custom.set_analysis_params(0.25)
        self.assertEqual(v_custom.epsfact, 0.25)

        # Custom epsfact as tuple (e.g. from generic setter)
        v_custom.set_analysis_params((0.15,))
        self.assertEqual(v_custom.epsfact, 0.15)

    def test_value_analyzer_auto_dynamic_inference(self):
        data = bytes([10, 250, 10, 250, 15, 240, 5])
        msg = RawMessage(data)

        # Dynamic auto mode
        v_auto = Value(msg, epsfact="auto")
        inferred = v_auto.epsfact
        self.assertIsInstance(inferred, float)
        self.assertGreaterEqual(inferred, 0.05)
        self.assertLessEqual(inferred, 0.45)

        # Segmentation in auto mode
        segs_auto = v_auto.message_segmentation()
        self.assertGreater(len(segs_auto), 1)

    def test_value_analyzer_invalid_epsfact_raises(self):
        data = bytes([10, 20, 30])
        msg = RawMessage(data)
        v = Value(msg)
        with self.assertRaises(ValueError):
            v.steep_changes(epsfact=0.0)
        with self.assertRaises(ValueError):
            v.steep_changes(epsfact=1.5)

    def test_cluster_merger_parameterization(self):
        msgs_data = [
            bytes([0x01, 0x02, 0x00, 0x10]),
            bytes([0x01, 0x02, 0x00, 0x20]),
        ]
        raw_msgs = [RawMessage(d) for d in msgs_data]
        message_pool = OrderedDict((m, m) for m in raw_msgs)
        analyzers = [Value(m) for m in raw_msgs]
        
        segmented_messages = [
            (MessageSegment(an, 0, 2), MessageSegment(an, 2, 2))
            for an in analyzers
        ]

        all_segments = [s for msg in segmented_messages for s in msg]
        dc = DistanceCalculator(all_segments)

        # Custom parameters passed to TypeIdentificationByAlignment
        tyl = TypeIdentificationByAlignment(
            dc, segmented_messages, "nemesys", message_pool,
            mismatchGrace=0.3,
            chainMergeRatio=0.5,
            maxGapRatio=0.3,
            dynStaDistThreshold=0.6,
            staMismatchDistThreshold=0.05,
            mmg=(1, -2, 4)
        )
        self.assertEqual(tyl.mismatch_grace, 0.3)
        self.assertEqual(tyl.chain_merge_ratio, 0.5)
        self.assertEqual(tyl.max_gap_ratio, 0.3)
        self.assertEqual(tyl.dyn_sta_dist_threshold, 0.6)
        self.assertEqual(tyl.sta_mismatch_dist_threshold, 0.05)
        self.assertEqual(tyl.mmg, (1, -2, 4))

        # Direct ClusterMerger instantiation with custom parameters
        merger = ClusterMerger(
            {0: [segmented_messages[0]], 1: [segmented_messages[1]]},
            dc,
            {0: [segmented_messages[0]], 1: [segmented_messages[1]]},
            mismatchGrace=0.35,
            chainMergeRatio=0.75,
            maxGapRatio=0.5,
            dynStaDistThreshold=0.65,
            staMismatchDistThreshold=0.12,
            mmg=(0, -2, 3)
        )
        self.assertEqual(merger.mismatch_grace, 0.35)
        self.assertEqual(merger.chain_merge_ratio, 0.75)
        self.assertEqual(merger.max_gap_ratio, 0.5)
        self.assertEqual(merger.dyn_sta_dist_threshold, 0.65)
        self.assertEqual(merger.sta_mismatch_dist_threshold, 0.12)
        self.assertEqual(merger.mmg, (0, -2, 3))

    def test_filter_cut_positions_preserves_non_empty_partition(self):
        # Normal multi-segment and trailing 1-byte merge cases
        self.assertEqual(_filter_cut_positions([0, 5, 10, 17]), [0, 5, 10, 17])
        self.assertEqual(_filter_cut_positions([0, 5, 16, 17]), [0, 5, 17])
        self.assertEqual(_filter_cut_positions([0, 17]), [0, 17])

        # Degenerate all-unit-gap candidates must not overwrite offset 0 and yield empty segmentation
        self.assertEqual(_filter_cut_positions([0, 1, 2]), [0, 2])
        self.assertEqual(_filter_cut_positions([0, 1, 2, 3]), [0, 3])
        self.assertEqual(_filter_cut_positions([0, 1]), [0, 1])

        # Empty message produces no zero-length segment
        self.assertEqual(_filter_cut_positions([0, 0]), [0])

    def test_bit_congruence_gauss_all_unit_gap_cuts_never_empty(self):
        msg = RawMessage(bytes([0x01, 0xFF, 0x02, 0xFE]))
        ana = BitCongruenceGauss(msg)
        ana.set_analysis_params(1.5)
        ana.analyze()
        with patch.object(ana, "pinpoint_minima", return_value=[1, 2, 3]):
            segs = ana.message_segmentation()
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].offset, 0)
        self.assertEqual(segs[0].length, len(msg.data))
        self.assertEqual(segs[0].bytes, msg.data)


if __name__ == '__main__':
    unittest.main()
