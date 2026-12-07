"""
Unit tests for FieldTypeTemplate and FieldTypeContext (nemere.inference.templates).
"""

import unittest
import warnings
import numpy as np

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value
from nemere.inference.segments import MessageSegment
from nemere.inference.fieldTypes import FieldTypeMemento
from nemere.inference.templates import (
    DBSCANsegmentClusterer,
    DistanceCalculator,
    FieldTypeContext,
    FieldTypeTemplate,
    Template,
)


class TestFieldTypeTemplates(unittest.TestCase):
    def test_identical_length_segments(self):
        """FieldTypeTemplate computes valid mean, stdev, and covariance for identical length segments."""
        raw_msgs = [RawMessage(bytes([10, 20, 30])), RawMessage(bytes([15, 25, 35]))]
        analyzers = [Value(m) for m in raw_msgs]
        segs = [MessageSegment(a, 0, 3) for a in analyzers]

        ftt = FieldTypeTemplate(segs)
        self.assertEqual(len(ftt.mean), 3)
        self.assertEqual(len(ftt.stdev), 3)
        self.assertEqual(ftt.cov.shape, (3, 3))
        self.assertFalse(np.isnan(ftt.mean).any())
        self.assertFalse(np.isnan(ftt.stdev).any())
        self.assertFalse(np.isnan(ftt.cov).any())
        np.testing.assert_allclose(ftt.mean, [12.5, 22.5, 32.5])

    def test_all_zero_segments(self):
        """FieldTypeTemplate handles collections where all segments contain only zeros."""
        raw_msgs = [RawMessage(bytes([0, 0, 0, 0])), RawMessage(bytes([0, 0, 0, 0]))]
        analyzers = [Value(m) for m in raw_msgs]
        segs = [MessageSegment(a, 0, 4) for a in analyzers]

        ftt = FieldTypeTemplate(segs)
        self.assertEqual(len(ftt.mean), 4)
        np.testing.assert_allclose(ftt.mean, [0, 0, 0, 0])
        np.testing.assert_allclose(ftt.stdev, [0, 0, 0, 0])
        self.assertEqual(ftt.cov.shape, (4, 4))
        self.assertFalse(np.isnan(ftt.cov).any())

    def test_empty_segments_raises_runtime_error(self):
        """FieldTypeTemplate raises RuntimeError when passed an empty segment list."""
        with self.assertRaises(RuntimeError):
            FieldTypeTemplate([])

    def test_heterogeneous_length_and_all_nan_padding_column(self):
        """
        FieldTypeTemplate should not emit RuntimeWarning: Mean of empty slice
        when segments are shifted/truncated, producing an all-NaN column slice.
        """
        # Create segments where truncation heuristics cause left shift (-1)
        raw_msgs = [
            RawMessage(bytes([1, 10, 20, 30])),
            RawMessage(bytes([2, 10, 20, 30])),
            RawMessage(bytes([10, 20, 30]))
        ]
        analyzers = [Value(m) for m in raw_msgs]
        segs = [
            MessageSegment(analyzers[0], 0, 4),
            MessageSegment(analyzers[1], 0, 4),
            MessageSegment(analyzers[2], 0, 3)
        ]

        with warnings.catch_warnings(record=True) as recorded_warnings:
            warnings.simplefilter("always")
            ftt = FieldTypeTemplate(segs)

            # Ensure no Mean of empty slice or Degrees of freedom warnings were raised
            runtime_warnings = [
                w for w in recorded_warnings
                if issubclass(w.category, RuntimeWarning) and "slice" in str(w.message).lower()
            ]
            self.assertEqual(len(runtime_warnings), 0, f"Unexpected RuntimeWarnings: {runtime_warnings}")

        self.assertFalse(np.isnan(ftt.mean).any())
        self.assertFalse(np.isnan(ftt.stdev).any())
        self.assertFalse(np.isnan(ftt.cov).any())
        self.assertEqual(len(ftt.mean), len(ftt.stdev))
        self.assertEqual(len(ftt.mean), len(ftt.cov.diagonal()))

    def test_field_type_context_subclass(self):
        """FieldTypeContext inherits clean initialization without warning."""
        raw_msgs = [RawMessage(bytes([5, 15, 25])), RawMessage(bytes([6, 16, 26]))]
        analyzers = [Value(m) for m in raw_msgs]
        segs = [MessageSegment(a, 0, 3) for a in analyzers]

        ftc = FieldTypeContext(segs)
        self.assertEqual(len(ftc.mean), 3)
        self.assertFalse(np.isnan(ftc.mean).any())
        self.assertFalse(np.isnan(ftc.cov).any())

    def test_field_type_memento_confidence_weight(self):
        mean = np.array([10.0, 20.0])
        stdev = np.array([1.0, 1.0])
        cov = np.eye(2)
        vec = np.array([11.0, 20.0])

        default_ftm = FieldTypeMemento(mean, stdev, cov, "flags")
        self.assertEqual(default_ftm.confidence_weight, 1.0)
        self.assertAlmostEqual(default_ftm.confidence(vec), default_ftm.mahalanobis(vec))

        id_ftm = FieldTypeMemento(mean, stdev, cov, "id")
        self.assertEqual(id_ftm.confidence_weight, 2.0)
        self.assertAlmostEqual(id_ftm.confidence(vec), 2.0 * id_ftm.mahalanobis(vec))

        custom_ftm = FieldTypeMemento(mean, stdev, cov, "id", confidenceWeight=0.5)
        self.assertEqual(custom_ftm.confidence_weight, 0.5)
        self.assertAlmostEqual(custom_ftm.confidence(vec), 0.5 * custom_ftm.mahalanobis(vec))
        self.assertIn("confidenceWeight=0.5", custom_ftm.code_persist)

        custom_ftm.confidence_weight = 3.0
        self.assertAlmostEqual(custom_ftm.confidence(vec), 3.0 * custom_ftm.mahalanobis(vec))

    def test_prevent_large_cluster_raises_without_kneelocator(self):
        raw_msgs = [
            RawMessage(bytes([1, 2, 3, 4])),
            RawMessage(bytes([1, 2, 3, 5])),
            RawMessage(bytes([100, 200, 150, 250])),
        ]
        segs = [MessageSegment(Value(m), 0, 4) for m in raw_msgs]
        dc = DistanceCalculator(segs)
        clusterer = DBSCANsegmentClusterer(dc, segs, min_samples=2, eps=0.5)
        with self.assertRaises(ValueError):
            clusterer.prevent_large_cluster()

    def test_template_distances_to_mixed_length_offset_sign(self):
        """Verify offset sign relative to medoid for both shorter and longer base segments."""
        short_seg = MessageSegment(Value(RawMessage(bytes([10, 20, 30]))), 0, 3)
        long_seg = MessageSegment(Value(RawMessage(bytes([99, 98, 10, 20, 30]))), 0, 5)
        dc = DistanceCalculator([short_seg, long_seg])

        # Medoid is shorter than long_seg -> long_seg starts 2 bytes before medoid (-2)
        tpl_short = Template(short_seg, [short_seg, long_seg])
        dist_offs_short = tpl_short.distances_to_mixed_length(dc)
        self.assertEqual([off for _, off in dist_offs_short], [0, -2])

        # Medoid is longer than short_seg -> short_seg starts 2 bytes into medoid (+2)
        tpl_long = Template(long_seg, [short_seg, long_seg])
        dist_offs_long = tpl_long.distances_to_mixed_length(dc)
        self.assertEqual([off for _, off in dist_offs_long], [2, 0])
        self.assertAlmostEqual(float(dist_offs_short[1][0]), float(dist_offs_long[0][0]))
        self.assertEqual(float(dist_offs_short[0][0]), 0.0)

    def test_identical_length_negative_one_offset_truncation(self):
        """
        FieldTypeTemplate and FieldTypeContext detect a -1 overlapping offset truncation
        even when all base segments have identical length.
        """
        raw_msgs = [
            RawMessage(bytes([10, 50, 100, 150])),
            RawMessage(bytes([10, 50, 100, 152])),
            RawMessage(bytes([99, 10, 50, 100, 151])),
        ]
        segs = [
            MessageSegment(Value(raw_msgs[0]), 0, 4),
            MessageSegment(Value(raw_msgs[1]), 0, 4),
            MessageSegment(Value(raw_msgs[2]), 0, 4),
        ]

        ftt = FieldTypeTemplate(segs)
        self.assertEqual(ftt.base_offset_counts[-1], 1)
        self.assertEqual(ftt.padded_position(segs[2]), (1, 5))
        self.assertEqual(ftt.padded_values(segs[2])[:3], [10, 50, 100])
        self.assertTrue(np.isnan(ftt.padded_values(segs[2])[3]))

        ftc = FieldTypeContext(segs)
        self.assertEqual(ftc.base_offset(segs[2]), -1)
        self.assertEqual(ftc.padded_position(segs[2]), (1, 5))
        self.assertEqual(ftc.padded_values(segs[2]), [10, 50, 100, 151])

    def test_identical_length_positive_one_offset_truncation(self):
        """
        FieldTypeTemplate and FieldTypeContext detect a +1 overlapping offset truncation
        symmetrically to -1 when all base segments have identical length.
        """
        raw_msgs = [
            RawMessage(bytes([10, 50, 100, 150])),
            RawMessage(bytes([10, 50, 100, 152])),
            RawMessage(bytes([11, 50, 100, 151, 2])),
            RawMessage(bytes([50, 100, 151, 2])),
        ]
        # Segment 2 has preceding byte 11 in its message; segment 3 starts at message offset 0 (no prefix byte)
        segs_with_prefix = [
            MessageSegment(Value(raw_msgs[0]), 0, 4),
            MessageSegment(Value(raw_msgs[1]), 0, 4),
            MessageSegment(Value(raw_msgs[2]), 1, 4),
        ]

        ftt = FieldTypeTemplate(segs_with_prefix)
        self.assertEqual(ftt.base_offset_counts[1], 1)
        self.assertEqual(ftt.padded_position(segs_with_prefix[2]), (0, 4))
        self.assertTrue(np.isnan(ftt.padded_values(segs_with_prefix[2])[0]))
        self.assertEqual(ftt.padded_values(segs_with_prefix[2])[1:], [50, 100, 151])

        ftc = FieldTypeContext(segs_with_prefix)
        self.assertEqual(ftc.base_offset(segs_with_prefix[2]), 1)
        self.assertEqual(ftc.padded_position(segs_with_prefix[2]), (0, 4))
        self.assertEqual(ftc.padded_values(segs_with_prefix[2]), [11, 50, 100, 151])

        # Message-start boundary: prefix before offset 0 pads with NaN
        segs_at_start = [
            MessageSegment(Value(raw_msgs[0]), 0, 4),
            MessageSegment(Value(raw_msgs[1]), 0, 4),
            MessageSegment(Value(raw_msgs[3]), 0, 4),
        ]
        ftc_start = FieldTypeContext(segs_at_start)
        self.assertEqual(ftc_start.base_offset(segs_at_start[2]), 1)
        self.assertEqual(ftc_start.padded_position(segs_at_start[2]), (-1, 3))
        self.assertTrue(np.isnan(ftc_start.padded_values(segs_at_start[2])[0]))
        self.assertEqual(ftc_start.padded_values(segs_at_start[2])[1:], [50, 100, 151])

    def test_shorter_segment_right_overhang_padding(self):
        """
        FieldTypeTemplate and FieldTypeContext handle shorter segments whose best alignment
        is a right-edge +1 overhang (shift == max_len - seg.length + 1).
        """
        raw_msgs = [
            RawMessage(bytes([1, 2, 100, 150])),
            RawMessage(bytes([1, 2, 100, 152])),
            RawMessage(bytes([1, 2, 100, 151, 2])),
        ]
        segs = [
            MessageSegment(Value(raw_msgs[0]), 0, 4),
            MessageSegment(Value(raw_msgs[1]), 0, 4),
            MessageSegment(Value(raw_msgs[2]), 2, 3),  # [100, 151, 2] -> aligns at shift 2
        ]

        ftt = FieldTypeTemplate(segs)
        self.assertEqual(ftt.base_offset_counts[2], 1)
        padded_ftt = ftt.padded_values(segs[2])
        self.assertEqual(len(padded_ftt), 4)
        self.assertTrue(np.isnan(padded_ftt[0]) and np.isnan(padded_ftt[1]))
        self.assertEqual(padded_ftt[2:], [100, 151])

        ftc = FieldTypeContext(segs)
        self.assertEqual(ftc.base_offset(segs[2]), 2)
        self.assertEqual(ftc.padded_position(segs[2]), (0, 4))
        self.assertEqual(ftc.padded_values(segs[2]), [1, 2, 100, 151])

    def test_template_bytes_with_nan_and_filter_chars(self):
        """
        Template.bytes returns None when values contain NaNs, and filter_chars / DelegatingDC
        (with manipulateChars=True) gracefully handles None bytes without raising TypeError.
        """
        from nemere.inference.analyzers import BitCongruenceDeltaGauss
        from nemere.inference.segmentHandler import filter_chars, is_extended_char_seq
        from nemere.inference.templates import DelegatingDC

        self.assertFalse(is_extended_char_seq(None))
        self.assertFalse(is_extended_char_seq(b""))

        raw_msgs = [
            RawMessage(bytes([10, 20, 30, 40, 50, 60, 70])),
            RawMessage(bytes([10, 20, 30, 40, 50, 60, 70])),
        ]
        segs = []
        for m in raw_msgs:
            ana = BitCongruenceDeltaGauss(m)
            ana.set_analysis_params(0.6)
            ana.analyze()
            segs.append(MessageSegment(ana, 0, 7))

        # DelegatingDC groups duplicate segments with leading NaNs into a Template
        # and runs _manipulate_chars() -> filter_chars() -> is_extended_char_seq(seg.bytes)
        ddc = DelegatingDC(segs, manipulateChars=True)
        self.assertEqual(len(ddc.segments), 1)
        self.assertIsInstance(ddc.segments[0], Template)
        self.assertIsNone(ddc.segments[0].bytes)
        self.assertEqual(filter_chars(ddc.segments), [])

    def test_distances_to_mixed_length_mean_center_matches_dc(self):
        """O(N) mean-center distances_to_mixed_length matches full DistanceCalculator for shorter, equal, and longer segments."""
        from nemere.inference.segments import HelperSegment

        payloads = [
            bytes([10, 20]),
            bytes([10, 20, 30, 40]),
            bytes([99, 10, 20, 30, 40, 88]),
            bytes([10, 20, 30, 40]),  # duplicate
            bytes([0, 0, 0, 0]),
        ]
        segs = [MessageSegment(Value(RawMessage(p)), 0, len(p)) for p in payloads]
        center_vals = [10.0, 20.0, 30.0, 40.0]
        tpl = Template(center_vals, segs)

        fast_res = tpl.distances_to_mixed_length()

        center = HelperSegment(segs[1].analyzer, 0, len(center_vals))
        center.values = tuple(center_vals)
        ref_dc = DistanceCalculator(segs + [center])
        ref_tpl = Template(center, segs)
        ref_res = ref_tpl.distances_to_mixed_length(ref_dc)

        self.assertEqual(len(fast_res), len(ref_res))
        for (fd, fo), (rd, ro) in zip(fast_res, ref_res):
            self.assertAlmostEqual(float(fd), float(rd), places=3)
            self.assertEqual(fo, ro)


if __name__ == '__main__':
    unittest.main()
