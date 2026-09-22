"""
Unit tests for parameterized and dynamic heuristics in analyzers and cluster merging.
"""

import unittest
from collections import OrderedDict
import numpy

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value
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
        segs_default = v_default.messageSegmentation()
        self.assertGreater(len(segs_default), 1)

        # Custom epsfact via constructor
        v_custom = Value(msg, epsfact=0.1)
        self.assertEqual(v_custom.epsfact, 0.1)

        # Custom epsfact via setAnalysisParams
        v_custom.setAnalysisParams(0.25)
        self.assertEqual(v_custom.epsfact, 0.25)

        # Custom epsfact as tuple (e.g. from generic setter)
        v_custom.setAnalysisParams((0.15,))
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
        segs_auto = v_auto.messageSegmentation()
        self.assertGreater(len(segs_auto), 1)

    def test_value_analyzer_invalid_epsfact_raises(self):
        data = bytes([10, 20, 30])
        msg = RawMessage(data)
        v = Value(msg)
        with self.assertRaises(ValueError):
            v.steepChanges(epsfact=0.0)
        with self.assertRaises(ValueError):
            v.steepChanges(epsfact=1.5)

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
        self.assertEqual(tyl.mismatchGrace, 0.3)
        self.assertEqual(tyl.chainMergeRatio, 0.5)
        self.assertEqual(tyl.maxGapRatio, 0.3)
        self.assertEqual(tyl.dynStaDistThreshold, 0.6)
        self.assertEqual(tyl.staMismatchDistThreshold, 0.05)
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
        self.assertEqual(merger.mismatchGrace, 0.35)
        self.assertEqual(merger.chainMergeRatio, 0.75)
        self.assertEqual(merger.maxGapRatio, 0.5)
        self.assertEqual(merger.dynStaDistThreshold, 0.65)
        self.assertEqual(merger.staMismatchDistThreshold, 0.12)
        self.assertEqual(merger.mmg, (0, -2, 3))


if __name__ == '__main__':
    unittest.main()
