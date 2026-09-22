import numpy as np
import pytest
from unittest.mock import MagicMock

from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.templates import FieldTypeContext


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
