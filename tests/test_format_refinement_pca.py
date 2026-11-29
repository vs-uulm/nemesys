import struct
import numpy as np
import pytest
from unittest.mock import MagicMock

from nemere.core.message import RawMessage
from nemere.inference.analyzers import Value, BitCongruenceDeltaGauss
from nemere.inference.segmentHandler import char_refinements
from nemere.inference.formatRefinement import (
    RelocatePCA,
    RefinementHeuristics,
    ResplitConsecutiveChars,
    RefinementError,
    DegeneratePartitionError,
    BoundaryConflictError,
    InvalidSegmentSequenceError,
    PCAAnalysisError
)
from nemere.inference.templates import FieldTypeContext, DelegatingDC
from nemere.inference.segments import MessageAnalyzer, MessageSegment


class TestRefinementExceptionsAndFallbacks:
    """
    Unit tests for structured exception types and fallback/retry policies in format refinement.
    """

    def test_exception_hierarchy(self):
        assert issubclass(DegeneratePartitionError, RefinementError)
        assert issubclass(BoundaryConflictError, DegeneratePartitionError)
        assert issubclass(InvalidSegmentSequenceError, DegeneratePartitionError)
        assert issubclass(PCAAnalysisError, RefinementError)

    def test_remove_superfluous_bounds_multi_segment_resolution(self):
        msg = RawMessage(b"0123456789abcdef")
        ana = Value(msg)
        seg1 = MessageSegment(ana, 0, 8)   # span [0, 8)
        seg2 = MessageSegment(ana, 8, 8)   # span [8, 16)

        # Both seg1 and seg2 mistakenly have bound 4 in their list (test seg2 first to prove scope check, not dict order)
        new_bounds = {
            msg: {
                seg2: [4],
                seg1: [4]
            }
        }

        # Resolution policy should retain bound 4 only for seg1 (in-scope) and remove from seg2
        resolved = RelocatePCA.remove_superfluous_bounds(new_bounds)
        assert resolved[msg][seg1] == [4]
        assert resolved[msg][seg2] == []

    def test_remove_superfluous_bounds_all_out_of_scope_leaves_single_reference(self):
        msg = RawMessage(b"0123456789abcdef")
        ana = Value(msg)
        # Segments that do not cover bound 12 in-scope (both strictly to the left of 12)
        seg1 = MessageSegment(ana, 0, 4)   # span [0, 4)
        seg2 = MessageSegment(ana, 4, 4)   # span [4, 8)

        new_bounds = {
            msg: {
                seg1: [12],
                seg2: [12]
            }
        }

        # When no referencing segment contains the bound in scope, retain one reference
        resolved = RelocatePCA.remove_superfluous_bounds(new_bounds)
        remaining = [seg for seg, bs in resolved[msg].items() if 12 in bs]
        assert len(remaining) == 1

    def test_refine_segmented_messages_empty_partition_raises_invalid_segment_sequence_error(self):
        msg = RawMessage(b"non_empty_bytes")
        # Empty segment sequence for non-empty message
        with pytest.raises(InvalidSegmentSequenceError):
            RelocatePCA.refine_segmented_messages([[]], {msg: {}})

    def test_refine_segmented_messages_fallback_policy_on_mismatch(self):
        msg = RawMessage(b"0123456789")
        ana = Value(msg)
        orig_seg = MessageSegment(ana, 0, 10)

        # Malformed bounds producing truncated bytes
        bad_bounds = {
            msg: {
                orig_seg: [15]  # out of message range
            }
        }

        # Should fall back to original unrefined segments without crashing
        result = RelocatePCA.refine_segmented_messages([[orig_seg]], bad_bounds)
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0].bytes == b"0123456789"

    def test_single_segment_dns_sigma_2_4_survives_char_and_pca_refinement(self):
        """Regression test: 17-byte root-zone DNS packets yield 1 segment at sigma=2.4;
        charRefinements (ResplitConsecutiveChars) and RelocatePCA must not produce an empty partition."""
        single_seg_payloads = [
            bytes.fromhex("0be3010000010000000000000000010001"),
            bytes.fromhex("f780818200010000000000000000020001"),
        ]
        # Include additional DNS queries so clustering in RelocatePCA has enough segments to execute
        other_dns_payloads = [
            bytes([0x10 + i, 0x20 + i])
            + b"\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x07example\x03com\x00\x00\x01\x00\x01"
            for i in range(12)
        ]
        dns_payloads = single_seg_payloads + other_dns_payloads

        bcdg_segmented = []
        for idx, payload in enumerate(dns_payloads):
            ana = BitCongruenceDeltaGauss(RawMessage(payload))
            ana.set_analysis_params(2.4)
            ana.analyze()
            segs = ana.message_segmentation()
            assert len(segs) >= 1
            if idx < len(single_seg_payloads):
                assert len(segs) == 1
            assert b"".join(s.bytes for s in segs) == payload
            bcdg_segmented.append(segs)

        value_segs = MessageAnalyzer.convert_analyzers(bcdg_segmented, Value)
        for segs in value_segs:
            assert ResplitConsecutiveChars(segs).split() == segs

        char_pass1 = char_refinements(value_segs)
        assert all(len(m) >= 1 for m in char_pass1)

        dc = DelegatingDC([seg for msg_segs in char_pass1 for seg in msg_segs])
        refined = RelocatePCA.refine_segments(char_pass1, dc)
        assert len(refined) == len(dns_payloads)
        for segs, payload in zip(refined, dns_payloads):
            assert len(segs) >= 1
            assert b"".join(s.bytes for s in segs) == payload


class TestRefinementHeuristics:
    """
    Unit tests for RefinementHeuristics: multi-byte integer decoding and endianness probing.
    """

    def test_decode_multibyte_integer_unsigned(self):
        # 2-byte uint16 (>H, <H)
        raw_16_be = struct.pack('>H', 0x1234)
        raw_16_le = struct.pack('<H', 0x1234)
        assert RefinementHeuristics.decode_multibyte_integer(raw_16_be, endianness="big") == 0x1234
        assert RefinementHeuristics.decode_multibyte_integer(raw_16_le, endianness="little") == 0x1234
        assert RefinementHeuristics.decode_multibyte_integer(raw_16_le, endianness=True) == 0x1234

        # 4-byte uint32 (>I, <I)
        raw_32_be = struct.pack('>I', 0x12345678)
        raw_32_le = struct.pack('<I', 0x12345678)
        assert RefinementHeuristics.decode_multibyte_integer(raw_32_be, endianness="big") == 0x12345678
        assert RefinementHeuristics.decode_multibyte_integer(raw_32_le, endianness="little") == 0x12345678

        # 8-byte uint64 (>Q, <Q)
        raw_64_be = struct.pack('>Q', 0x0102030405060708)
        raw_64_le = struct.pack('<Q', 0x0102030405060708)
        assert RefinementHeuristics.decode_multibyte_integer(raw_64_be, endianness="big") == 0x0102030405060708
        assert RefinementHeuristics.decode_multibyte_integer(raw_64_le, endianness="little") == 0x0102030405060708

    def test_decode_multibyte_integer_signed(self):
        raw_16 = struct.pack('>h', -42)
        assert RefinementHeuristics.decode_multibyte_integer(raw_16, endianness="big", signed=True) == -42

        raw_32 = struct.pack('<i', -12345)
        assert RefinementHeuristics.decode_multibyte_integer(raw_32, endianness="little", signed=True) == -12345

        raw_64 = struct.pack('<q', -9876543210)
        assert RefinementHeuristics.decode_multibyte_integer(raw_64, endianness="little", signed=True) == -9876543210

    def test_decode_multibyte_integer_edge_cases(self):
        assert RefinementHeuristics.decode_multibyte_integer(None) is None
        assert RefinementHeuristics.decode_multibyte_integer(b"") is None
        # 3-byte integer
        raw_24 = b"\x01\x02\x03"
        assert RefinementHeuristics.decode_multibyte_integer(raw_24, endianness="big") == 0x010203
        assert RefinementHeuristics.decode_multibyte_integer(raw_24, endianness="little") == 0x030201

    def test_probe_endianness_on_synthetic_sequences(self):
        # Big-endian 4-byte counter sequence: 1, 2, 3, ... 30
        be_samples = [struct.pack('>I', i) for i in range(1, 30)]
        assert RefinementHeuristics.probe_endianness(be_samples) == "big"
        assert not RefinementHeuristics.is_little_endian(be_samples)

        # Little-endian 4-byte counter sequence: 1, 2, 3, ... 30
        le_samples = [struct.pack('<I', i) for i in range(1, 30)]
        assert RefinementHeuristics.probe_endianness(le_samples) == "little"
        assert RefinementHeuristics.is_little_endian(le_samples)

        # 2-byte counter sequences
        be_samples_16 = [struct.pack('>H', i) for i in range(1, 30)]
        le_samples_16 = [struct.pack('<H', i) for i in range(1, 30)]
        assert RefinementHeuristics.probe_endianness(be_samples_16) == "big"
        assert RefinementHeuristics.probe_endianness(le_samples_16) == "little"

    def test_relocate_pca_auto_endianness_probing(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        # Attach baseSegments with little-endian samples
        mock_ctx.base_segments = [MagicMock(bytes=struct.pack('<I', i)) for i in range(1, 25)]
        mock_ctx.cov = np.diag([50.0, 10.0, 0.1, 0.001])

        pca_auto = RelocatePCA(mock_ctx, littleEndian="auto")
        assert pca_auto._littleEndian is True


class TestRelocatePCANumericalStabilityAndEndianness:
    """
    Unit tests verifying eigenvalue regularization (Tikhonov) and Little Endian relocation logic.
    """

    def test_compute_eigen_regularization_on_singular_and_collinear_matrix(self):
        # 1. Singular matrix (all identical rows / collinear)
        collinear_cov = np.ones((5, 5), dtype=float)
        eigenvalues, eigenvectors = RelocatePCA.compute_eigen(collinear_cov, epsilon=1e-6)
        assert len(eigenvalues) == 5
        assert eigenvectors.shape == (5, 5)
        # Eigenvalues must be non-negative and finite
        assert np.all(eigenvalues >= 0.0)
        assert np.all(np.isfinite(eigenvalues))
        assert np.all(np.isfinite(eigenvectors))

    def test_compute_eigen_on_zero_and_low_variance_matrix(self):
        # All zeros covariance matrix (zero variance cluster)
        zero_cov = np.zeros((4, 4), dtype=float)
        eigenvalues, eigenvectors = RelocatePCA.compute_eigen(zero_cov, epsilon=1e-6)
        assert len(eigenvalues) == 4
        assert eigenvectors.shape == (4, 4)
        assert np.all(eigenvalues >= 0.0)
        assert np.all(np.isfinite(eigenvalues))

    def test_compute_eigen_on_empty_or_none(self):
        eigvals, eigvecs = RelocatePCA.compute_eigen(np.array([]))
        assert eigvals.size == 0
        assert eigvecs.shape == (0, 0)

        eigvals_none, eigvecs_none = RelocatePCA.compute_eigen(None)
        assert eigvals_none.size == 0
        assert eigvecs_none.shape == (0, 0)

    def test_scree_kneedle_empty_and_graceful_fallback(self):
        assert RelocatePCA.scree_kneedle((np.array([]), np.empty((0, 0)))) == 0.0
        assert RelocatePCA.scree_kneedle(None) == 0.0

    def test_relocate_offsets_endianness_condition_a(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        mock_ctx.base_segments = []
        mock_ctx.cov = np.diag([100.0, 50.0, 0.001, 0.001])

        # Big Endian: field with high loadings at byte 0, 1, dropping to near 0 at byte 2, 3
        eigenvalues = np.array([100.0])
        eigenvectors_be = np.array([[0.8], [0.6], [0.0], [0.0]])
        pca_be = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors_be), littleEndian=False)
        pca_be._screeThresh = 0.0
        pca_be._principalComponents = np.array([True])
        pca_be._contribution = eigenvectors_be

        rel_be = pca_be.relocate_offsets(conditionA=True, conditionE1=False, conditionE2=False, conditionF=False, conditionG=False)
        assert 2 in rel_be

        # Little Endian: field with high loadings at byte 2 (LSB), byte 3 (MSB), preceded by byte 0, 1 with 0 loadings
        eigenvectors_le = np.array([[0.0], [0.0], [0.8], [0.0]])
        pca_le = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors_le), littleEndian=True)
        pca_le._screeThresh = 0.0
        pca_le._principalComponents = np.array([True])
        pca_le._contribution = eigenvectors_le

        rel_le = pca_le.relocate_offsets(conditionA=True, conditionE1=False, conditionE2=False, conditionF=False, conditionG=False)
        assert 2 in rel_le

    def test_relocate_offsets_endianness_condition_f(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        mock_ctx.base_segments = []

        eigenvalues = np.array([50.0])
        # Inversion transition from -0.8 to +0.8 at index 0 -> 1
        eigenvectors = np.array([[-0.8], [0.8], [0.1], [0.1]])

        pca_be = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors), littleEndian=False)
        pca_be._screeThresh = 0.0
        pca_be._principalComponents = np.array([True])
        pca_be._contribution = eigenvectors

        rel_be = pca_be.relocate_offsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=True, conditionG=False)
        assert 1 in rel_be

        pca_le = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors), littleEndian=True)
        pca_le._screeThresh = 0.0
        pca_le._principalComponents = np.array([True])
        pca_le._contribution = eigenvectors

        rel_le = pca_le.relocate_offsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=True, conditionG=False)
        assert 1 in rel_le

    def test_relocate_offsets_endianness_condition_g(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        mock_ctx.base_segments = []

        eigenvalues = np.array([50.0, 30.0])
        # Big Endian: step drop from byte 0 to byte 1
        eigenvectors_be = np.array([
            [0.9, 0.8],
            [0.1, 0.05],
            [0.1, 0.05],
            [0.1, 0.05]
        ])

        pca_be = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors_be), littleEndian=False)
        pca_be._screeThresh = 0.0
        pca_be._principalComponents = np.array([True, True])
        pca_be._contribution = eigenvectors_be

        rel_be = pca_be.relocate_offsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=False, conditionG=True)
        assert 1 in rel_be

        # Little Endian: step drop in reverse direction (byte 3 to byte 2)
        eigenvectors_le = np.array([
            [0.1, 0.05],
            [0.1, 0.05],
            [0.1, 0.05],
            [0.9, 0.8]
        ])

        pca_le = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors_le), littleEndian=True)
        pca_le._screeThresh = 0.0
        pca_le._principalComponents = np.array([True, True])
        pca_le._contribution = eigenvectors_le

        rel_le = pca_le.relocate_offsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=False, conditionG=True)
        assert 3 in rel_le

    def test_build_context_distance_calculator_matches_delegating_dc(self):
        from nemere.core.message import RawMessage
        from nemere.inference.analyzers import Value
        from nemere.inference.segments import MessageSegment, HelperSegment
        from nemere.inference.templates import DelegatingDC

        payloads = [
            b"\x00\x00\x00\x00",
            b"\x01\x02\x03\x04\x05\x06",
            b"\x01\x02\x03\x04\x05\x06",  # duplicate
            b"\x10\x20",
            b"\x00\x00",
            b"\xff\x00\xaa\x55\x11",
            b"\x10\x20\x30\x40",
            b"\x00\x05\x00",
        ]
        segs = []
        for p in payloads:
            an = Value(RawMessage(p))
            segs.append(MessageSegment(an, 0, len(p)))

        ctx = FieldTypeContext(segs)
        pca = RelocatePCA(ctx)

        fast_dc = pca._build_context_distance_calculator(method='canberra')

        # Build reference via standard DelegatingDC
        helper_segments = []
        for seg in ctx.base_segments:
            h = HelperSegment(seg.analyzer, seg.offset, seg.length)
            h.length = ctx.max_len
            h.values = tuple(float(v) for v in ctx.padded_values(seg))
            helper_segments.append(h)
        ref_dc = DelegatingDC(helper_segments, manipulateChars=False)

        assert fast_dc.distance_matrix.shape == ref_dc.distance_matrix.shape
        np.testing.assert_allclose(
            fast_dc.distance_matrix.astype(np.float64),
            ref_dc.distance_matrix.astype(np.float64),
            rtol=0,
            atol=1e-3,
        )
        assert np.array_equal(fast_dc.distance_matrix, fast_dc.distance_matrix.T)
        assert len(fast_dc.segments) == len(ref_dc.segments)
        for seg in ctx.base_segments:
            for other in ctx.base_segments:
                assert np.isclose(
                    float(fast_dc.pair_distance(seg, other)),
                    float(ref_dc.pair_distance(
                        helper_segments[ctx.base_segments.index(seg)],
                        helper_segments[ctx.base_segments.index(other)],
                    )),
                    atol=1e-3,
                )

