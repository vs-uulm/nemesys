"""
Unit tests for NEMETYL cluster merging and consensus realignment in TypeIdentificationByAlignment.
"""

import itertools
import math
import unittest
from collections import OrderedDict
import numpy

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator, Template
from nemere.alignment.alignMessages import SegmentedMessages, TypeIdentificationByAlignment
from nemere.alignment.clusterMerging import ClusterAligner, ClusterMerger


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
        tyl.message_tup_clusters = {
            0: [segmented_messages[0], segmented_messages[1]],
            1: [segmented_messages[2], segmented_messages[3]]
        }
        tyl.align_cluster_members()
        self.assertEqual(set(tyl.aligned_clusters.keys()), {0, 1})
        self.assertEqual(len(tyl.aligned_clusters[0]), 2)
        self.assertEqual(len(tyl.aligned_clusters[1]), 2)

        # Mock or run mergeClusters
        # Suppose cluster 0 and cluster 1 merge into a single cluster "{0, 1}"
        merged_clusters_map = {
            "{0, 1}": segmented_messages[0:4]
        }
        
        # Patch ClusterMerger.merge to return merged_clusters_map
        from unittest.mock import patch
        with patch("nemere.alignment.clusterMerging.ClusterMerger.merge", return_value=merged_clusters_map):
            result = tyl.merge_clusters()
            self.assertEqual(result, "split+merged")

        # Verify that alignedClusters was updated to contain "{0, 1}" with all 4 messages aligned
        self.assertEqual(set(tyl.aligned_clusters.keys()), {"{0, 1}"})
        self.assertEqual(len(tyl.aligned_clusters["{0, 1}"]), 4)
        
        # Verify alignments have length 3 (or gapped length) for all 4 messages
        aligned_segs = tyl.aligned_clusters["{0, 1}"]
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
        tyl.message_tup_clusters = {
            0: [segmented_messages[0]],
            1: [segmented_messages[1], segmented_messages[2]],
            2: [segmented_messages[3], segmented_messages[4]]
        }
        tyl.align_cluster_members()
        
        orig_cluster2_aln = tyl.aligned_clusters[2]
        
        # Clusters 0 and 1 merge, cluster 2 remains unchanged
        merged_clusters_map = {
            "{0, 1}": [segmented_messages[0], segmented_messages[1], segmented_messages[2]],
            2: [segmented_messages[3], segmented_messages[4]]
        }
        
        from unittest.mock import patch
        with patch("nemere.alignment.clusterMerging.ClusterMerger.merge", return_value=merged_clusters_map):
            tyl.merge_clusters()

        self.assertEqual(set(tyl.aligned_clusters.keys()), {"{0, 1}", 2})
        self.assertEqual(len(tyl.aligned_clusters["{0, 1}"]), 3)
        self.assertEqual(tyl.aligned_clusters[2], orig_cluster2_aln)

    def test_align_cluster_members_concurrent_and_sequential_equivalence(self):
        """
        Verify that concurrent alignment with ThreadPoolExecutor yields identical results
        to sequential alignment (max_workers=1).
        """
        msgs_data = [
            bytes([0x01, 0x02, 0x00, 0x10, 0xAA, 0xBB]),
            bytes([0x01, 0x02, 0x00, 0x20, 0xAA, 0xCC]),
            bytes([0x01, 0x02, 0x00, 0x30, 0xAA, 0xDD]),
            bytes([0x01, 0x02, 0x00, 0x40, 0xEE, 0xFF]),
            bytes([0x05, 0x06, 0x07, 0x08, 0x09, 0x0A]),
            bytes([0x05, 0x06, 0x07, 0x08, 0x09, 0x0B]),
        ]
        raw_msgs = [RawMessage(d) for d in msgs_data]
        message_pool = OrderedDict((m, m) for m in raw_msgs)
        analyzers = [Value(m) for m in raw_msgs]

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
        tyl.message_tup_clusters = {
            0: [segmented_messages[0], segmented_messages[1]],
            1: [segmented_messages[2], segmented_messages[3]],
            2: [segmented_messages[4], segmented_messages[5]]
        }

        # Run sequential (max_workers=1)
        tyl.align_cluster_members(max_workers=1)
        seq_aligned = dict(tyl.aligned_clusters)

        # Run concurrent (max_workers=4)
        tyl.align_cluster_members(max_workers=4)
        par_aligned = dict(tyl.aligned_clusters)

        # Run default concurrent (max_workers=None)
        tyl.align_cluster_members()
        default_aligned = dict(tyl.aligned_clusters)

        self.assertEqual(set(seq_aligned.keys()), set(par_aligned.keys()))
        self.assertEqual(set(seq_aligned.keys()), set(default_aligned.keys()))
        for clunu in seq_aligned:
            self.assertEqual(seq_aligned[clunu], par_aligned[clunu])
            self.assertEqual(seq_aligned[clunu], default_aligned[clunu])

    def test_align_cluster_members_single_and_empty_clusters(self):
        """
        Verify that alignClusterMembers handles single-cluster and empty-cluster dictionaries gracefully.
        """
        msgs_data = [bytes([0x01, 0x02, 0x03, 0x04])]
        raw_msgs = [RawMessage(d) for d in msgs_data]
        message_pool = OrderedDict((m, m) for m in raw_msgs)
        analyzers = [Value(m) for m in raw_msgs]
        segmented_messages = [(MessageSegment(analyzers[0], 0, 4),)]

        DistanceCalculator.debug = False
        dc = DistanceCalculator([segmented_messages[0][0]])

        tyl = TypeIdentificationByAlignment(dc, segmented_messages, "nemesys", message_pool)
        tyl.sm = SegmentedMessages(dc, segmented_messages)

        # Single cluster
        tyl.message_tup_clusters = {0: [segmented_messages[0]]}
        tyl.align_cluster_members()
        self.assertEqual(len(tyl.aligned_clusters), 1)
        self.assertEqual(tyl.aligned_clusters[0], [segmented_messages[0]])

        # Empty clusters
        tyl.message_tup_clusters = {}
        tyl.align_cluster_members()
        self.assertEqual(tyl.aligned_clusters, {})


class TestClusterAlignerSymmetry(unittest.TestCase):
    def setUp(self):
        DistanceCalculator.debug = False
        # Construct a variety of messages including zeros, fixed patterns, and varying bytes
        msgs_data = [
            bytes([0x00, 0x00, 0x00, 0x00]),
            bytes([0x01, 0x02, 0x03, 0x04]),
            bytes([0x01, 0x02, 0x03, 0x05]),
            bytes([0x01, 0x02, 0x0A, 0x0B]),
            bytes([0x10, 0x20, 0x30, 0x40]),
            bytes([0x50, 0x60, 0x70, 0x80]),
            bytes([0xAA, 0xBB, 0xCC, 0xDD]),
            bytes([0xEE, 0xFF, 0x00, 0x11]),
        ]
        self.raw_msgs = [RawMessage(d) for d in msgs_data]
        self.analyzers = [Value(m) for m in self.raw_msgs]
        self.segments = [
            MessageSegment(an, 0, 4) for an in self.analyzers
        ]
        self.dc = DistanceCalculator(self.segments)

        # Construct multiple templates with different subsets of segments
        self.t_zero = Template(tuple(ClusterMerger.FC_DYN), [self.segments[0]])
        self.t_zero.medoid = self.dc.find_medoid(self.t_zero.base_segments)

        self.t_cluster1 = Template(tuple(ClusterMerger.FC_DYN), [self.segments[1], self.segments[2]])
        self.t_cluster1.medoid = self.dc.find_medoid(self.t_cluster1.base_segments)

        self.t_cluster2 = Template(tuple(ClusterMerger.FC_DYN), [self.segments[3], self.segments[4], self.segments[5]])
        self.t_cluster2.medoid = self.dc.find_medoid(self.t_cluster2.base_segments)

        self.t_cluster3 = Template(tuple(ClusterMerger.FC_DYN), [self.segments[6], self.segments[7]])
        self.t_cluster3.medoid = self.dc.find_medoid(self.t_cluster3.base_segments)

        self.templates = [self.t_zero, self.t_cluster1, self.t_cluster2, self.t_cluster3]
        self.all_entities = self.segments + self.templates
        self.aligner = ClusterAligner({}, self.dc)

    def test_pair_similarity_symmetry_all_permutations(self):
        """
        Property-based test: For all pairs (A, B) across MessageSegments and Templates,
        verify that _pairSimilarity(A, B) == _pairSimilarity(B, A).
        """
        for a, b in itertools.product(self.all_entities, self.all_entities):
            sim_ab = self.aligner._pair_similarity(a, b)
            sim_ba = self.aligner._pair_similarity(b, a)
            self.assertTrue(
                math.isclose(sim_ab, sim_ba, abs_tol=1e-12),
                f"Asymmetry detected for pair ({type(a).__name__}, {type(b).__name__}): "
                f"sim(a, b)={sim_ab} != sim(b, a)={sim_ba}"
            )
            if a == b:
                self.assertAlmostEqual(sim_ab, 1.0, places=5)

    def test_dyn_dyn_asymmetric_underlying_distances_symmetry(self):
        """
        Verify that DYN-DYN similarity is symmetric even when one template's base segments
        are a strict subset of another or have asymmetric nearest distances.
        """
        # Template A with 1 segment, Template B with 3 segments (including segments not in A)
        t_small = Template(tuple(ClusterMerger.FC_DYN), [self.segments[1]])
        t_large = Template(tuple(ClusterMerger.FC_DYN), [self.segments[1], self.segments[4], self.segments[5]])

        sim_small_large = self.aligner._pair_similarity(t_small, t_large)
        sim_large_small = self.aligner._pair_similarity(t_large, t_small)

        self.assertEqual(sim_small_large, sim_large_small)

        # Verify direct computation formula: (sim_KL + sim_LK) / 2.0
        raw_sim_1 = 1.0 - 0.4 * t_large.dist_to_nearest(t_small.base_segments, self.dc)
        raw_sim_2 = 1.0 - 0.4 * t_small.dist_to_nearest(t_large.base_segments, self.dc)
        expected = (raw_sim_1 + raw_sim_2) / 2.0
        self.assertAlmostEqual(sim_small_large, expected, places=7)

    def test_generate_hirsch_produces_symmetric_matrix(self):
        """
        Verify that generateHirsch generates a fully symmetric similarity matrix
        for clusters with both static and dynamic fields.
        """
        aligned_clusters = {
            0: [
                (self.segments[1], self.segments[0]),
                (self.segments[2], self.segments[0]),
            ],
            1: [
                (self.segments[3], self.segments[6]),
                (self.segments[4], self.segments[7]),
            ],
            2: [
                (self.segments[5], self.segments[0]),
                (self.segments[5], self.segments[0]),
            ]
        }
        aligner = ClusterAligner(aligned_clusters, self.dc)
        fclassHirsch, statDynFields, statDynValues = aligner.generate_hirsch()

        sim_matrix = numpy.array([
            [aligner._pair_similarity(fcK, fcL) for fcL in statDynValues]
            for fcK in statDynValues
        ])

        # Check that matrix is symmetric: M == M.T
        self.assertTrue(
            numpy.allclose(sim_matrix, sim_matrix.T, atol=1e-12),
            f"Similarity matrix is not symmetric:\n{sim_matrix}"
        )


if __name__ == "__main__":
    unittest.main()
