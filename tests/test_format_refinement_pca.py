import struct
import numpy as np
import pytest
from unittest.mock import MagicMock

from nemere.inference.formatRefinement import RelocatePCA, RefinementHeuristics
from nemere.inference.templates import FieldTypeContext
from nemere.inference.segments import MessageSegment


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
        mock_ctx.baseSegments = [MagicMock(bytes=struct.pack('<I', i)) for i in range(1, 25)]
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
        eigenvalues, eigenvectors = RelocatePCA.computeEigen(collinear_cov, epsilon=1e-6)
        assert len(eigenvalues) == 5
        assert eigenvectors.shape == (5, 5)
        # Eigenvalues must be non-negative and finite
        assert np.all(eigenvalues >= 0.0)
        assert np.all(np.isfinite(eigenvalues))
        assert np.all(np.isfinite(eigenvectors))

    def test_compute_eigen_on_zero_and_low_variance_matrix(self):
        # All zeros covariance matrix (zero variance cluster)
        zero_cov = np.zeros((4, 4), dtype=float)
        eigenvalues, eigenvectors = RelocatePCA.computeEigen(zero_cov, epsilon=1e-6)
        assert len(eigenvalues) == 4
        assert eigenvectors.shape == (4, 4)
        assert np.all(eigenvalues >= 0.0)
        assert np.all(np.isfinite(eigenvalues))

    def test_compute_eigen_on_empty_or_none(self):
        eigvals, eigvecs = RelocatePCA.computeEigen(np.array([]))
        assert eigvals.size == 0
        assert eigvecs.shape == (0, 0)

        eigvals_none, eigvecs_none = RelocatePCA.computeEigen(None)
        assert eigvals_none.size == 0
        assert eigvecs_none.shape == (0, 0)

    def test_scree_kneedle_empty_and_graceful_fallback(self):
        assert RelocatePCA.screeKneedle((np.array([]), np.empty((0, 0)))) == 0.0
        assert RelocatePCA.screeKneedle(None) == 0.0

    def test_relocate_offsets_endianness_condition_a(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        mock_ctx.baseSegments = []
        mock_ctx.cov = np.diag([100.0, 50.0, 0.001, 0.001])

        # Big Endian: field with high loadings at byte 0, 1, dropping to near 0 at byte 2, 3
        eigenvalues = np.array([100.0])
        eigenvectors_be = np.array([[0.8], [0.6], [0.0], [0.0]])
        pca_be = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors_be), littleEndian=False)
        pca_be._screeThresh = 0.0
        pca_be._principalComponents = np.array([True])
        pca_be._contribution = eigenvectors_be

        rel_be = pca_be.relocateOffsets(conditionA=True, conditionE1=False, conditionE2=False, conditionF=False, conditionG=False)
        assert 2 in rel_be

        # Little Endian: field with high loadings at byte 2 (LSB), byte 3 (MSB), preceded by byte 0, 1 with 0 loadings
        eigenvectors_le = np.array([[0.0], [0.0], [0.8], [0.0]])
        pca_le = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors_le), littleEndian=True)
        pca_le._screeThresh = 0.0
        pca_le._principalComponents = np.array([True])
        pca_le._contribution = eigenvectors_le

        rel_le = pca_le.relocateOffsets(conditionA=True, conditionE1=False, conditionE2=False, conditionF=False, conditionG=False)
        assert 2 in rel_le

    def test_relocate_offsets_endianness_condition_f(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        mock_ctx.baseSegments = []

        eigenvalues = np.array([50.0])
        # Inversion transition from -0.8 to +0.8 at index 0 -> 1
        eigenvectors = np.array([[-0.8], [0.8], [0.1], [0.1]])

        pca_be = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors), littleEndian=False)
        pca_be._screeThresh = 0.0
        pca_be._principalComponents = np.array([True])
        pca_be._contribution = eigenvectors

        rel_be = pca_be.relocateOffsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=True, conditionG=False)
        assert 1 in rel_be

        pca_le = RelocatePCA(mock_ctx, eigenValuesAndVectors=(eigenvalues, eigenvectors), littleEndian=True)
        pca_le._screeThresh = 0.0
        pca_le._principalComponents = np.array([True])
        pca_le._contribution = eigenvectors

        rel_le = pca_le.relocateOffsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=True, conditionG=False)
        assert 1 in rel_le

    def test_relocate_offsets_endianness_condition_g(self):
        mock_ctx = MagicMock(spec=FieldTypeContext)
        mock_ctx.length = 4
        mock_ctx.baseSegments = []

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

        rel_be = pca_be.relocateOffsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=False, conditionG=True)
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

        rel_le = pca_le.relocateOffsets(conditionA=False, conditionE1=False, conditionE2=False, conditionF=False, conditionG=True)
        assert 3 in rel_le
