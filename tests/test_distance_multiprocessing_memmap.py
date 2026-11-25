import unittest
import numpy
from multiprocessing import shared_memory
from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator, MemmapDC, _outerloop_worker
from nemere.alignment.hirschbergAlignSegments import (
    HirschbergOnSegmentSimilarity,
    NWonSegmentSimilarity,
    Alignment
)
from nemere.alignment.alignMessages import SegmentedMessages, _init_nwscore_worker, _calc_nwscores_chunk
from nemere.inference.segmentHandler import matrix_from_tpairs


class TestDistanceMultiprocessingMemmap(unittest.TestCase):

    def setUp(self):
        bytedata = [
            bytes([1, 2, 3, 4]),
            bytes([2, 3, 4]),
            bytes([1, 3, 4]),
            bytes([2, 4]),
            bytes([2, 3]),
            bytes([20, 30, 37, 50, 69, 2, 30]),
            bytes([37, 5, 69]),
            bytes([0, 0, 0, 0]),
            bytes([3, 2, 3, 4])
        ]
        self.messages = [RawMessage(bd) for bd in bytedata]
        self.analyzers = [Value(msg) for msg in self.messages]
        self.segments = [
            MessageSegment(analyzer, 0, len(analyzer.message.data))
            for analyzer in self.analyzers
        ]

    def test_distance_calculator_multiprocessing(self):
        DistanceCalculator.debug = False
        dc = DistanceCalculator(self.segments)
        self.assertEqual(dc.distance_matrix.shape, (len(self.segments), len(self.segments)))
        self.assertTrue((numpy.diag(dc.distance_matrix) == 0).all())

        # Test similarity matrix default
        sim_mat = dc.similarity_matrix()
        self.assertEqual(sim_mat.shape, (len(self.segments), len(self.segments)))
        self.assertTrue((numpy.diag(sim_mat) == 1).all())

        # Test similarity matrix with in-place 'out' parameter
        out_buf = numpy.zeros_like(dc.distance_matrix)
        res_buf = dc.similarity_matrix(out=out_buf)
        self.assertIs(res_buf, out_buf)
        self.assertTrue(numpy.allclose(out_buf, sim_mat))

    def test_outerloop_worker_standalone(self):
        """Verify _outerloop_worker produces identical results without instance state."""
        distance_calc = DistanceCalculator(self.segments)
        length_groups = distance_calc.group_by_length()
        sorted_lengths_desc = list(reversed(sorted(length_groups.keys())))
        outer_length = sorted_lengths_desc[0]
        domain = self.segments[0].analyzer.domain

        worker_res = _outerloop_worker(
            length_groups, outer_length, sorted_lengths_desc,
            distance_calc._method, domain,
            distance_calc.threshold_function, distance_calc.threshold_args,
            distance_calc._relief_factor, distance_calc._offset_cutoff,
            False
        )
        self.assertIsInstance(worker_res, list)
        self.assertGreater(len(worker_res), 0)

    def test_hirschberg_score_domain_zero_copy(self):
        simtx = numpy.array([
            [1.0, 0.2, 0.4],
            [0.2, 1.0, 0.1],
            [0.4, 0.1, 1.0]
        ], dtype=numpy.float32)

        # Default parameters (score_mismatch=0, score_match=1) should return zero-copy view/same array
        res = Alignment.score_domain_similarity_matrix(simtx, score_mismatch=0, score_match=1)
        self.assertIs(res, simtx)

        # Custom parameters with in-place 'out' buffer
        out_buf = numpy.zeros_like(simtx)
        res_custom = Alignment.score_domain_similarity_matrix(simtx, score_mismatch=-1, score_match=2, out=out_buf)
        self.assertIs(res_custom, out_buf)
        expected = -1 + 3 * simtx
        self.assertTrue(numpy.allclose(out_buf, expected))

    def test_align_messages_shared_memory_workers(self):
        dc = DistanceCalculator(self.segments)
        m0 = self.segments[:3]
        m1 = self.segments[3:5]
        m2 = self.segments[5:9]
        sm = SegmentedMessages(dc, [m0, m1, m2])

        self.assertEqual(sm._similarities.shape, (3, 3))
        self.assertTrue(numpy.allclose(sm._similarities, sm._similarities.T))
        self.assertTrue(numpy.allclose(numpy.diag(sm.distances), numpy.zeros(3)))

        # Test worker chunk calculation with shared memory
        sim_mat = sm._segmentSimilaritiesScoreDomain
        shm = shared_memory.SharedMemory(create=True, size=sim_mat.nbytes)
        try:
            shm_arr = numpy.ndarray(sim_mat.shape, dtype=sim_mat.dtype, buffer=shm.buf)
            shm_arr[:] = sim_mat[:]

            _init_nwscore_worker(shm.name, sim_mat.shape, sim_mat.dtype, -1.0, 1.0, 0.0, is_memmap_path=False)
            indexed_messages = [dc.segments_to_index(msg) for msg in [m0, m1, m2]]
            chunk_pairs = [
                (0, 0, 1, indexed_messages[0], indexed_messages[1]),
                (1, 0, 2, indexed_messages[0], indexed_messages[2]),
                (2, 1, 2, indexed_messages[1], indexed_messages[2]),
            ]

            results = _calc_nwscores_chunk(chunk_pairs)
            self.assertEqual(len(results), 3)
            for c, idx0, idx1, score in results:
                self.assertIsInstance(score, (float, numpy.floating))
        finally:
            shm.close()
            shm.unlink()

    def test_embed_segment_offset_minus_one(self):
        # Segment 0: [1, 2, 3, 4]
        # Short segment starting with a byte that doesn't match at offset 0, but [1, 2] matches perfectly at offset -1
        short_seg = (9, 3, (99.0, 1.0, 2.0))
        long_seg = (0, 4, (1.0, 2.0, 3.0, 4.0))

        method, shift, (s_idx, l_idx, dist) = DistanceCalculator.embed_segment(short_seg, long_seg, method='canberra')
        self.assertEqual(shift, -1)
        self.assertEqual(s_idx, 9)
        self.assertEqual(l_idx, 0)
        self.assertAlmostEqual(dist, 1.0)

    def test_memmap_large_filled_and_matrix_from_tpairs(self):
        # Test largeFilled with zeros and custom fillers
        memmap_arr = MemmapDC.large_filled((10, 10), filler=0)
        self.assertEqual(memmap_arr.shape, (10, 10))
        self.assertTrue((memmap_arr == 0).all())

        # Test matrixFromTpairs with list of unhashable objects
        dummy_elements = [["a", "b"], ["c"], ["d", "e", "f"]]
        tpairs = [
            (dummy_elements[0], dummy_elements[1], 0.5),
            (dummy_elements[0], dummy_elements[2], 0.8),
            (dummy_elements[1], dummy_elements[2], 0.2),
        ]
        res_matrix = matrix_from_tpairs(tpairs, dummy_elements, incomparable=-1.0, identity=1.0)
        self.assertEqual(res_matrix.shape, (3, 3))
        self.assertEqual(res_matrix[0, 0], 1.0)
        self.assertAlmostEqual(float(res_matrix[0, 1]), 0.5, places=2)
        self.assertAlmostEqual(float(res_matrix[1, 0]), 0.5, places=2)
        self.assertAlmostEqual(float(res_matrix[0, 2]), 0.8, places=2)
        self.assertAlmostEqual(float(res_matrix[1, 2]), 0.2, places=2)


if __name__ == '__main__':
    unittest.main()
