"""
Unit tests for NEMETYL cluster merging and consensus realignment in TypeIdentificationByAlignment.
"""

import unittest
from collections import OrderedDict

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator
from nemere.alignment.alignMessages import SegmentedMessages, TypeIdentificationByAlignment


class TestClusterMergingRealignment(unittest.TestCase):
    def test_merge_clusters_realigns_consensus(self):
        """
        Verify that mergeClusters realigns merged cluster chains against the consensus matrix
        and keeps self.alignedClusters synchronized with self.messageTupClusters.
        """
        # Create a set of messages with clear segmentations
        msgs_data = [
            bytes([0x01, 0x02, 0x00, 0x10, 0xAA, 0xBB]),
            bytes([0x01, 0x02, 0x00, 0x20, 0xAA, 0xCC]),
            bytes([0x01, 0x02, 0x00, 0x30, 0xAA, 0xDD]),
            bytes([0x01, 0x02, 0x00, 0x40, 0xEE, 0xFF]),
        ]
        raw_msgs = [RawMessage(d) for d in msgs_data]
        message_pool = OrderedDict((m, m) for m in raw_msgs)
        analyzers = [Value(m) for m in raw_msgs]
        
        # Segment into 3 fields each: [0:2], [2:4], [4:6]
        segmented_messages = []
        for an in analyzers:
            s1 = MessageSegment(an, 0, 2)
            s2 = MessageSegment(an, 2, 2)
            s3 = MessageSegment(an, 4, 2)
            segmented_messages.append((s1, s2, s3))

        DistanceCalculator.debug = False
        all_segments = [s for msg in segmented_messages for s in msg]
        dc = DistanceCalculator(all_segments)

        tyl = TypeIdentificationByAlignment(dc, segmented_messages, "nemesys", message_pool)
        tyl.sm = SegmentedMessages(dc, segmented_messages)
        
        # Manually configure clusters as if 2 clusters were formed and aligned
        tyl.messageTupClusters = {
            0: [segmented_messages[0], segmented_messages[1]],
            1: [segmented_messages[2], segmented_messages[3]]
        }
        tyl.alignClusterMembers()
        self.assertEqual(set(tyl.alignedClusters.keys()), {0, 1})
        self.assertEqual(len(tyl.alignedClusters[0]), 2)
        self.assertEqual(len(tyl.alignedClusters[1]), 2)

        # Mock or run mergeClusters
        # Suppose cluster 0 and cluster 1 merge into a single cluster "{0, 1}"
        merged_clusters_map = {
            "{0, 1}": segmented_messages[0:4]
        }
        
        # Patch ClusterMerger.merge to return merged_clusters_map
        from unittest.mock import patch
        with patch("nemere.alignment.clusterMerging.ClusterMerger.merge", return_value=merged_clusters_map):
            result = tyl.mergeClusters()
            self.assertEqual(result, "split+merged")

        # Verify that alignedClusters was updated to contain "{0, 1}" with all 4 messages aligned
        self.assertEqual(set(tyl.alignedClusters.keys()), {"{0, 1}"})
        self.assertEqual(len(tyl.alignedClusters["{0, 1}"]), 4)
        
        # Verify alignments have length 3 (or gapped length) for all 4 messages
        aligned_segs = tyl.alignedClusters["{0, 1}"]
        for msg_aln in aligned_segs:
            self.assertIsInstance(msg_aln, tuple)
            self.assertGreaterEqual(len(msg_aln), 3)

    def test_merge_clusters_preserves_unmerged_and_realigns_merged(self):
        """
        Verify that unmerged clusters retain their alignments while merged clusters are realigned.
        """
        msgs_data = [
            bytes([0x01, 0x02, 0x00, 0x10]),
            bytes([0x01, 0x02, 0x00, 0x20]),
            bytes([0x01, 0x02, 0x00, 0x30]),
            bytes([0xFF, 0xFE, 0xFD, 0xFC]),
            bytes([0xFF, 0xFE, 0xFD, 0xFB]),
        ]
        raw_msgs = [RawMessage(d) for d in msgs_data]
        message_pool = OrderedDict((m, m) for m in raw_msgs)
        analyzers = [Value(m) for m in raw_msgs]
        
        segmented_messages = []
        for an in analyzers:
            s1 = MessageSegment(an, 0, 2)
            s2 = MessageSegment(an, 2, 2)
            segmented_messages.append((s1, s2))

        DistanceCalculator.debug = False
        all_segments = [s for msg in segmented_messages for s in msg]
        dc = DistanceCalculator(all_segments)

        tyl = TypeIdentificationByAlignment(dc, segmented_messages, "nemesys", message_pool)
        tyl.sm = SegmentedMessages(dc, segmented_messages)
        
        # 3 initial clusters: 0 (msg 0), 1 (msg 1, 2), 2 (msg 3, 4)
        tyl.messageTupClusters = {
            0: [segmented_messages[0]],
            1: [segmented_messages[1], segmented_messages[2]],
            2: [segmented_messages[3], segmented_messages[4]]
        }
        tyl.alignClusterMembers()
        
        orig_cluster2_aln = tyl.alignedClusters[2]
        
        # Clusters 0 and 1 merge, cluster 2 remains unchanged
        merged_clusters_map = {
            "{0, 1}": [segmented_messages[0], segmented_messages[1], segmented_messages[2]],
            2: [segmented_messages[3], segmented_messages[4]]
        }
        
        from unittest.mock import patch
        with patch("nemere.alignment.clusterMerging.ClusterMerger.merge", return_value=merged_clusters_map):
            tyl.mergeClusters()

        self.assertEqual(set(tyl.alignedClusters.keys()), {"{0, 1}", 2})
        self.assertEqual(len(tyl.alignedClusters["{0, 1}"]), 3)
        self.assertEqual(tyl.alignedClusters[2], orig_cluster2_aln)


if __name__ == "__main__":
    unittest.main()
