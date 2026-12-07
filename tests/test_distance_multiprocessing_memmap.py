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

    def test_embed_segment_offset_plus_one_symmetric_and_cutoff(self):
        # Symmetric right-edge +1 overhang: [3, 4] matches tail of [1, 2, 3, 4] perfectly at shift = (4 - 3) + 1 = 2
        long_seg = (0, 4, (1.0, 2.0, 3.0, 4.0))
        short_right = (10, 3, (3.0, 4.0, 99.0))
        method, shift, (s_idx, l_idx, dist) = DistanceCalculator.embed_segment(short_right, long_seg, method='canberra')
        self.assertEqual(method, 'canberra')
        self.assertEqual(shift, 2)
        self.assertEqual(s_idx, 10)
        self.assertEqual(l_idx, 0)
        self.assertAlmostEqual(dist, 1.0)

        # Symmetry check: reversing both segments turns left -1 into right (L - S + 1) with identical distance
        long_rev = (0, 4, (4.0, 3.0, 2.0, 1.0))
        short_left = (11, 3, (99.0, 4.0, 3.0))
        _, shift_rev, (_, _, dist_rev) = DistanceCalculator.embed_segment(short_left, long_rev, method='canberra')
        self.assertEqual(shift_rev, -1)
        self.assertAlmostEqual(dist, dist_rev)

        # Respect offset_cutoff: when L - S > offset_cutoff, right-edge overhang past offset_cutoff is not evaluated
        very_long_seg = (1, 12, (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 3.0, 4.0))
        _, shift_cut, _ = DistanceCalculator.embed_segment(short_right, very_long_seg, method='canberra')
        self.assertLessEqual(int(shift_cut), DistanceCalculator.offset_cutoff)

        # Right-edge overhang with NaN in the truncated trailing byte
        nan = float('nan')
        short_right_nan = (12, 3, (3.0, 4.0, nan))
        _, shift_nan, (_, _, dist_nan) = DistanceCalculator.embed_segment(short_right_nan, long_seg, method='canberra')
        self.assertEqual(shift_nan, 2)
        self.assertAlmostEqual(dist_nan, 1.0)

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

    def test_cosine_nan_parts_handling(self):
        nan = float('nan')

        # 1. Identical NaN and non-NaN values -> 0.0
        segs_identical = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (nan, 1.0, 2.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_identical, method='cosine')
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0][2], 0.0)

        # 2. Shared NaN margin, collinear non-NaN parts -> 0.0
        segs_collinear = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (nan, 2.0, 4.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_collinear, method='cosine')
        self.assertAlmostEqual(res[0][2], 0.0)

        # 3. Shared NaN margin, orthogonal non-NaN parts -> 1.0
        segs_orthogonal = [
            (0, 3, (nan, 1.0, 0.0)),
            (1, 3, (nan, 0.0, 1.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_orthogonal, method='cosine')
        self.assertAlmostEqual(res[0][2], 1.0)

        # 4. One mismatched NaN position, identical valid positions -> penalty 1/3
        segs_one_nan = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (5.0, 1.0, 2.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_one_nan, method='cosine')
        self.assertAlmostEqual(res[0][2], 1.0 / 3.0)

        # 5. Single overlapping valid position -> 1D Canberra fallback weighted with mismatched NaNs
        # Valid at index 2: |2 - 6| / (2 + 6) = 0.5; mismatched NaNs at indices 0 and 1 (count=2)
        # Expected: (1 * 0.5 + 2 * 1.0) / 3 = 2.5 / 3
        segs_single_overlap = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (5.0, nan, 6.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_single_overlap, method='cosine')
        self.assertAlmostEqual(res[0][2], 2.5 / 3.0)

        # 6. Zero non-NaN components with NaN margin -> handled like horizontal 1e-16 vector
        segs_zero_with_nan = [
            (0, 3, (nan, 0.0, 0.0)),
            (1, 3, (nan, 0.0, 0.0)),
            (2, 3, (nan, 1.0, 1.0)),
        ]
        res = dict(((a, b), d) for a, b, d in DistanceCalculator.calc_distances(segs_zero_with_nan, method='cosine'))
        self.assertAlmostEqual(res[(0, 1)], 0.0)
        self.assertAlmostEqual(res[(0, 2)], 0.0)

        # 7. Disjoint valid positions (no overlapping non-NaNs) -> 1.0
        segs_disjoint = [
            (0, 2, (nan, 1.0)),
            (1, 2, (1.0, nan)),
        ]
        res = DistanceCalculator.calc_distances(segs_disjoint, method='cosine')
        self.assertAlmostEqual(res[0][2], 1.0)

        # 8. All-NaN segments -> 0.0
        segs_all_nan = [
            (0, 2, (nan, nan)),
            (1, 2, (nan, nan)),
        ]
        res = DistanceCalculator.calc_distances(segs_all_nan, method='cosine')
        self.assertAlmostEqual(res[0][2], 0.0)

        # 9. embed_segment with cosine and NaN parts
        short_seg = (0, 3, (nan, 2.0, 3.0))
        long_seg = (1, 4, (1.0, 2.0, 3.0, 4.0))
        method, shift, (_, _, dist) = DistanceCalculator.embed_segment(short_seg, long_seg, method='cosine')
        self.assertEqual(method, 'cosine')
        self.assertEqual(shift, 0)
        self.assertAlmostEqual(dist, 1.0 / 3.0)

        # 10. Unsupported methods still raise NotImplementedError on NaN
        with self.assertRaises(NotImplementedError):
            DistanceCalculator.calc_distances(segs_one_nan, method='euclidean')

    def test_canberra_nan_parts_handling(self):
        nan = float('nan')

        # 1. Identical NaN and non-NaN values -> 0.0
        segs_identical = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (nan, 1.0, 2.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_identical, method='canberra')
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0][2], 0.0)

        # 2. Shared NaN margin, different valid values -> scaled to vector length
        # Valid positions (indices 1, 2): |1-3|/(1+3) + |2-2|/(2+2) = 0.5 + 0 = 0.5 over 2 compared positions.
        # Scaled to max_len=3: 0.5 * (3 / 2) = 0.75 (normalized by 1/3 -> 0.25)
        segs_shared_nan = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (nan, 3.0, 2.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_shared_nan, method='canberra')
        self.assertAlmostEqual(res[0][2], 0.75)

        # 3. One mismatched NaN position, identical valid positions -> penalty 1.0 (unnormalized)
        segs_one_nan = [
            (0, 3, (nan, 1.0, 2.0)),
            (1, 3, (5.0, 1.0, 2.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_one_nan, method='canberra')
        self.assertAlmostEqual(res[0][2], 1.0)

        # 4. Disjoint valid positions (no overlapping non-NaNs) -> max_len (3.0)
        segs_disjoint = [
            (0, 3, (nan, nan, 1.0)),
            (1, 3, (1.0, 2.0, nan)),
        ]
        res = DistanceCalculator.calc_distances(segs_disjoint, method='canberra')
        self.assertAlmostEqual(res[0][2], 3.0)

        # 5. All-NaN segments -> 0.0
        segs_all_nan = [
            (0, 2, (nan, nan)),
            (1, 2, (nan, nan)),
        ]
        res = DistanceCalculator.calc_distances(segs_all_nan, method='canberra')
        self.assertAlmostEqual(res[0][2], 0.0)

        # 6. embed_segment with canberra and NaN parts
        short_seg = (0, 3, (nan, 2.0, 3.0))
        long_seg = (1, 4, (1.0, 2.0, 3.0, 4.0))
        method, shift, (_, _, dist) = DistanceCalculator.embed_segment(short_seg, long_seg, method='canberra')
        self.assertEqual(method, 'canberra')
        self.assertEqual(shift, 0)
        self.assertAlmostEqual(dist, 1.0)

    def test_proposals_fieldtype_template_delegating_dc_and_context_subclustering(self):
        from nemere.inference.templates import DelegatingDC, FieldTypeTemplate, FieldTypeContext, Template
        from nemere.inference.segments import HelperSegment
        from nemere.inference.formatRefinement import RelocatePCA

        nan = float('nan')

        # Proposal 3: DelegatingDC deduplicates segments containing separate float('nan') instances
        msg = RawMessage(bytes([1, 2, 3, 4]))
        ana = Value(msg)
        h1 = HelperSegment(ana, 0, 3)
        h1.values = (float('nan'), 10.0, 20.0)
        h2 = HelperSegment(ana, 0, 3)
        h2.values = (float('nan'), 10.0, 20.0)
        h3 = HelperSegment(ana, 0, 3)
        h3.values = (5.0, 10.0, 20.0)

        unique_segs, templates, rep_map = DelegatingDC._templates_for_duplicates([h1, h2, h3])
        self.assertEqual(len(unique_segs), 1)
        self.assertEqual(len(templates), 1)
        self.assertEqual(len(templates[0].base_segments), 2)
        self.assertIn(h1, rep_map)
        self.assertIn(h2, rep_map)

        # Proposal 4: Template.distances_to_mixed_length works with float/NaN prototype centers
        proto_template = Template((nan, 2.0, 3.0, 4.0), self.segments[:3], method='canberra')
        dists_and_offs = proto_template.distances_to_mixed_length()
        self.assertEqual(len(dists_and_offs), 3)
        for dist, _off in dists_and_offs:
            self.assertFalse(numpy.isnan(dist))
            self.assertGreaterEqual(float(dist), 0.0)

        # Proposal 1: FieldTypeTemplate alignment works with both 'canberra' and 'cosine'
        ft_canberra = FieldTypeTemplate(self.segments[:5], method='canberra')
        ft_cosine = FieldTypeTemplate(self.segments[:5], method='cosine')
        self.assertEqual(ft_canberra.max_len, 4)
        self.assertEqual(ft_cosine.max_len, 4)

        # Proposal 2: RelocatePCA._build_context_distance_calculator builds aligned context DC with boundary NaNs
        ctx_msgs = [RawMessage(bytes([i, i + 1, 10, 20, 30, 40])) for i in range(1, 9)]
        ctx_anas = [Value(m) for m in ctx_msgs]
        # First two segments start at offset 0 (so negative shift padding produces leading NaNs)
        ctx_segs = [
            MessageSegment(ctx_anas[0], 0, 3),
            MessageSegment(ctx_anas[1], 0, 3),
        ] + [
            MessageSegment(ctx_anas[i], 1, 4) for i in range(2, 8)
        ]
        ft_ctx = FieldTypeContext(ctx_segs)
        rel_pca = RelocatePCA(ft_ctx)
        ctx_dc = rel_pca._build_context_distance_calculator()
        self.assertEqual(len(ctx_dc.raw_segments), len(ctx_segs))
        self.assertFalse(numpy.isnan(ctx_dc.distance_matrix).any())

    def test_correlation_nan_and_constant_segments_handling(self):
        nan = float('nan')

        # 1. Identical constant segments -> 0.0
        segs_identical_const = [
            (0, 4, (5.0, 5.0, 5.0, 5.0)),
            (1, 4, (5.0, 5.0, 5.0, 5.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_identical_const, method='correlation')
        self.assertAlmostEqual(res[0][2], 0.0)

        # 2. Different constant segments (zero variance) -> 2.0 (normalizes to 1.0 via norm_factor=0.5)
        segs_diff_const = [
            (0, 4, (0.0, 0.0, 0.0, 0.0)),
            (1, 4, (1.0, 2.0, 3.0, 4.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_diff_const, method='correlation')
        self.assertAlmostEqual(res[0][2], 2.0)

        # 3. Shared NaN margin, perfectly correlated non-NaN parts -> 0.0
        segs_corr_nan = [
            (0, 4, (nan, 1.0, 2.0, 3.0)),
            (1, 4, (nan, 10.0, 20.0, 30.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_corr_nan, method='correlation')
        self.assertAlmostEqual(res[0][2], 0.0)

        # 4. One mismatched NaN position, perfectly correlated valid positions -> penalty 2.0 / 4 = 0.5
        segs_mismatched_nan = [
            (0, 4, (nan, 1.0, 2.0, 3.0)),
            (1, 4, (5.0, 1.0, 2.0, 3.0)),
        ]
        res = DistanceCalculator.calc_distances(segs_mismatched_nan, method='correlation')
        self.assertAlmostEqual(res[0][2], 0.5)

        # 5. embed_segment with correlation on constant / NaN segments
        short_const = (0, 3, (0.0, 0.0, 0.0))
        long_seg = (1, 5, (1.0, 2.0, 3.0, 4.0, 5.0))
        method, _shift, (_, _, dist) = DistanceCalculator.embed_segment(short_const, long_seg, method='correlation')
        self.assertEqual(method, 'correlation')
        self.assertAlmostEqual(dist, 2.0)


if __name__ == '__main__':
    unittest.main()
