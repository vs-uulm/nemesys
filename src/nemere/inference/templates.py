import sys
import warnings
import os.path
from typing import List, Dict, Union, Iterable, Sequence, Tuple, Iterator
from abc import ABC, abstractmethod
from os import cpu_count
from collections import Counter

from pandas import DataFrame
from kneed import KneeLocator
import numpy, scipy.spatial, itertools, kneed, math
from scipy import interpolate

from nemere.core.message import AbstractMessage
from nemere.core import reportFolder
from sklearn.cluster import OPTICS

from nemere.inference.fieldTypes import FieldTypeMemento
from nemere.inference.analyzers import MessageAnalyzer, Value
from nemere.inference.segments import MessageSegment, AbstractSegment, HelperSegment, TypedSegment
from nemere.core.baseAlgorithms import ecdf, norm_factor, min_max_scale
import logging

logger = logging.getLogger(__name__)


debug = False

parallelDistanceCalc = True
"""
activate parallel/multi-processor calculation of dissimilarities 
in inference.templates.DistanceCalculator#_embdedAndCalcDistances
"""



class ClusterAutoconfException(Exception):
    """
    Exception to raise in case of an failed clusterer autoconfiguration.
    """
    def __init__(self, description: str):
        super().__init__(description)


def _outerloop_worker(length_groups, outer_length, sorted_lengths_desc, method, analyzer_domain,
                       threshold_function, threshold_args, relief_factor, offset_cutoff=6, debug=False):
    """
    Module-level worker function for parallel distance calculations across workers without copying
    the full DistanceCalculator instance.
    """
    dissimilarities = list()
    outer_segments = length_groups[outer_length]
    if debug:
        print("    outer_segments, length {}, segments {}".format(outer_length, len(outer_segments)))
    # a) for segments of identical length: call calc_distances()
    identical_length_distances = DistanceCalculator.calc_distances(outer_segments, method=method)
    norm_outer = norm_factor(method, outer_length, analyzer_domain)
    dissimilarities.extend([
        (index_a, index_b, threshold_function(distance * norm_outer, **threshold_args), None)
        for index_a, index_b, distance in identical_length_distances])
    # b) on segments with mismatching length: embed_segment:
    for inner_length in sorted_lengths_desc[sorted_lengths_desc.index(outer_length) + 1:]:
        inner_segments = length_groups[inner_length]
        if debug:
            print("        inner_segments, length {}, segments {}".format(inner_length, len(inner_segments)))
        norm_inner = norm_factor(method, inner_length, analyzer_domain)
        ratio = (outer_length - inner_length) / outer_length
        penalty = inner_length / outer_length ** 2

        for inner_segment in inner_segments:
            for outer_segment in outer_segments:
                embedded = DistanceCalculator.embed_segment(inner_segment, outer_segment, method)
                inter_segment = embedded[2]

                embedded_distance = inter_segment[2] * norm_inner
                mixed_length_distance = (
                    (1 - ratio) * embedded_distance
                    + ratio
                    + ratio * penalty * (1 - embedded_distance)
                    - relief_factor * ratio * (1 - embedded_distance)
                )

                different_length_distance = (
                    inter_segment[0],
                    inter_segment[1],
                    threshold_function(mixed_length_distance, **threshold_args),
                    embedded[1],
                )
                dissimilarities.append(different_length_distance)
    return dissimilarities


class DistanceCalculator(object):
    """
    Wrapper to calculate and look up pairwise distances between segments.
    """

    debug = False
    offset_cutoff = 6

    def __init__(self, segments: Iterable[AbstractSegment], method='canberra',
                 thresholdFunction = None, thresholdArgs = None,
                 reliefFactor=.33,
                 manipulateChars=True
                 ):
        """
        Determine the distance between the given segments.

        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.analyzers import Value
        >>>
        >>> bytedata = bytes([1,2,3,4])
        >>> message = RawMessage(bytedata)
        >>> analyzer = Value(message)
        >>> segments = [MessageSegment(analyzer, 0, 4)]
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 1 segment pairs in ... seconds.



        :param segments: The segments to calculate pairwise distances from.
        :param method: The distance method to use for calculating pairwise distances. Supported methods are
            * 'canberra' (default)
            * 'euclidean'
            * 'cosine'
            * 'correlation'
            The calculation finally is performed by scipy.spatial.distance.pdist
        :param thresholdFunction: sets a function to transform each distance by skewing the distribution of distances.
            By default (preset with None), does a neutral transform that does not apply any changes.
            One available alternative implemented in this class is DistanceCalculator.sigmoid_threshold()
        :param thresholdArgs: dict of kwargs for the set thresholdFunction. Empty by default.
        :param reliefFactor: Increase the non-linearity of the dimensionality penalty for mismatching segment lengths.
        :return: A normalized distance matrix for all input segments.
            If necessary, performs an embedding of mixed-length segments to determine cross-length distances.
        """
        self._relief_factor = reliefFactor
        self._offset_cutoff = DistanceCalculator.offset_cutoff
        self._method = method
        self.threshold_function = thresholdFunction if thresholdFunction else DistanceCalculator.neutral_threshold
        self.threshold_args = thresholdArgs if thresholdArgs else {}
        self._segments = list()  # type: List[AbstractSegment]
        self._quick_segments = list()  # type: List[Tuple[int, int, Tuple[float]]]
        """List of Tuples: (index of segment in self._segments), (segment length), (Tuple of segment analyzer values)"""
        # ensure that all segments have analysis values
        first_segment = next(iter(segments))
        for index, segment in enumerate(segments):
            self._segments.append(first_segment.fill_candidate(segment))
            self._quick_segments.append((index, segment.length, tuple(segment.values)))
        # offset of inner segment to outer segment (key: tuple(i, o))
        self._offsets = dict()
        # distance matrix for all rows and columns in order of self._segments
        self._distances = type(self)._get_distance_matrix(
            self._embed_and_calc_distances(), len(self._quick_segments)
        )

        # prepare lookup for matrix indices
        self._segment_to_index = {
            segment: index for index, segment in enumerate(self._segments)
        }  # type: Dict[AbstractSegment, int]

        if manipulateChars:
            # Manipulate calculated distances for all char/char pairs.
            self._manipulate_chars()


    @property
    def distance_matrix(self) -> numpy.ndarray:
        """
        The order of the matrix elements in each row and column is the same as in self.segments.

        >>> from tabulate import tabulate
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> segments = generate_test_segments()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> print((numpy.diag(distance_calc.distance_matrix) == 0).all())
        True
        >>> print(tabulate(distance_calc.distance_matrix, floatfmt=".2f"))
        ----  ----  ----  ----  ----  ----  ----  ----  ----
        0.00  0.21  0.30  0.44  0.40  0.79  0.73  1.00  0.12
        0.21  0.00  0.11  0.35  0.30  0.77  0.68  1.00  0.21
        0.30  0.11  0.00  0.37  0.41  0.79  0.70  1.00  0.30
        0.44  0.35  0.37  0.00  0.07  0.70  0.65  1.00  0.44
        0.40  0.30  0.41  0.07  0.00  0.71  0.70  1.00  0.40
        0.79  0.77  0.79  0.70  0.71  0.00  0.58  1.00  0.79
        0.73  0.68  0.70  0.65  0.70  0.58  0.00  1.00  0.73
        1.00  1.00  1.00  1.00  1.00  1.00  1.00  0.00  1.00
        0.12  0.21  0.30  0.44  0.40  0.79  0.73  1.00  0.00
        ----  ----  ----  ----  ----  ----  ----  ----  ----

        :return: The normalized pairwise distances of all segments in this object represented as an symmetric array.
        """
        return self._distances

    def similarity_matrix(self, out: numpy.ndarray = None) -> numpy.ndarray:
        # noinspection PyUnresolvedReferences
        """
        Converts the distances into similarities using the knowledge about distance method and analysis type.

        The order of the matrix elements in each row and column is the same as in self.segments.

        >>> from tabulate import tabulate
        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.analyzers import Value
        >>>
        >>> bytedata = [
        ...     bytes([1, 2, 3, 4]),
        ...     bytes([   2, 3, 4]),
        ...     bytes([   1, 3, 4]),
        ...     bytes([   2, 4   ]),
        ...     bytes([   2, 3   ]),
        ...     bytes([20, 30, 37, 50, 69, 2, 30]),
        ...     bytes([        37,  5, 69       ]),
        ...     bytes([0, 0, 0, 0]),
        ...     bytes([3, 2, 3, 4])
        ...     ]
        >>> messages  = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(message) for message in messages]
        >>> segments  = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> print((numpy.diag(distance_calc.similarity_matrix()) == 1).all())
        True
        >>> print(tabulate(distance_calc.similarity_matrix(), floatfmt=".2f"))
        ----  ----  ----  ----  ----  ----  ----  ----  ----
        1.00  0.79  0.70  0.56  0.60  0.21  0.27  0.00  0.88
        0.79  1.00  0.89  0.65  0.70  0.23  0.32  0.00  0.79
        0.70  0.89  1.00  0.63  0.59  0.21  0.30  0.00  0.70
        0.56  0.65  0.63  1.00  0.93  0.30  0.35  0.00  0.56
        0.60  0.70  0.59  0.93  1.00  0.29  0.30  0.00  0.60
        0.21  0.23  0.21  0.30  0.29  1.00  0.42  0.00  0.21
        0.27  0.32  0.30  0.35  0.30  0.42  1.00  0.00  0.27
        0.00  0.00  0.00  0.00  0.00  0.00  0.00  1.00  0.00
        0.88  0.79  0.70  0.56  0.60  0.21  0.27  0.00  1.00
        ----  ----  ----  ----  ----  ----  ----  ----  ----


        :param out: Optional destination array to write similarities in-place.
        :return: The pairwise similarities of all segments in this object represented as an symmetric array.
        """
        if out is not None:
            numpy.subtract(1, self._distances, out=out)
            return out
        if isinstance(self._distances, numpy.memmap) or (
            hasattr(self._distances, 'size') and self._distances.size > getattr(MemmapDC, 'max_mem_matrix', 750000)
        ):
            similarity_matrix = MemmapDC.large_filled(self._distances.shape, filler=0)
            numpy.subtract(1, self._distances, out=similarity_matrix)
            return similarity_matrix
        similarity_matrix = 1 - self._distances
        return similarity_matrix

    @property
    def segments(self) -> List[AbstractSegment]:
        """
        :return: All segments in this object.
        """
        return self._segments

    @property
    def raw_segments(self):
        """
        :return: All segments in this object.
        """
        return self._segments

    @property
    def offsets(self) -> Dict[Tuple[int, int], int]:
        # noinspection PyUnresolvedReferences
        """
        >>> from tabulate import tabulate
        >>> import math
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> from nemere.inference.templates import DistanceCalculator
        >>>
        >>> segments = generate_test_segments()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> print(tabulate(distance_calc.offsets.items()))
        ------  -
        (0, 5)  4
        (7, 5)  0
        (8, 5)  4
        (1, 5)  5
        (2, 5)  4
        (6, 5)  2
        (3, 5)  5
        (4, 5)  5
        (1, 0)  1
        (1, 7)  0
        (1, 8)  1
        (2, 0)  1
        (2, 7)  0
        (2, 8)  1
        (6, 0)  2
        (6, 7)  0
        (6, 8)  2
        (3, 0)  1
        (3, 7)  0
        (3, 8)  1
        (4, 0)  1
        (4, 7)  0
        (4, 8)  1
        (3, 1)  0
        (3, 2)  1
        (3, 6)  0
        (4, 1)  0
        (4, 2)  0
        (4, 6)  0
        ------  -
        >>> offset_pairs = [["-"*(off*2) + distance_calc.segments[pair[0]].bytes.hex(), distance_calc.segments[pair[1]].bytes.hex()]
        ...                     for pair, off in distance_calc.offsets.items()]
        >>> for chunk_idx in range(1, int(math.ceil(len(offset_pairs)/5))):
        ...     print(tabulate(map(list,zip(*offset_pairs[(chunk_idx-1)*5:chunk_idx*5])), numalign="left"))
        ----------------  --------------  ----------------  ----------------  --------------
        --------01020304  00000000        --------03020304  ----------020304  --------010304
        141e253245021e    141e253245021e  141e253245021e    141e253245021e    141e253245021e
        ----------------  --------------  ----------------  ----------------  --------------
        --------------  --------------  --------------  --------  --------
        ----250545      ----------0204  ----------0203  --020304  020304
        141e253245021e  141e253245021e  141e253245021e  01020304  00000000
        --------------  --------------  --------------  --------  --------
        --------  --------  --------  --------  ----------
        --020304  --010304  010304    --010304  ----250545
        03020304  01020304  00000000  03020304  01020304
        --------  --------  --------  --------  ----------
        --------  ----------  --------  --------  --------
        250545    ----250545  --0204    0204      --0204
        00000000  03020304    01020304  00000000  03020304
        --------  ----------  --------  --------  --------
        --------  --------  --------  ------  ------
        --0203    0203      --0203    0204    --0204
        01020304  00000000  03020304  020304  010304
        --------  --------  --------  ------  ------

        :return: In case of mixed-length distances, this returns a mapping of segment-index pairs to the
        positive or negative offset of the smaller segment from the larger segment start position.
        """
        # is set in the constructor and should therefore be always valid.
        return self._offsets


    def segments_to_index(self, segment_list: Iterable[AbstractSegment]) -> List[int]:
        # noinspection PyUnresolvedReferences
        """
        Look up the indices of the given segments.

        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> segments = generate_test_segments()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> sample_indices = numpy.random.randint(len(distance_calc.segments), size=10)
        >>> resolved_indices = distance_calc.segments_to_index([distance_calc.segments[i] for i in sample_indices])
        >>> numpy.all([i==s for i, s in zip(sample_indices, resolved_indices)])
        np.True_

        :param segment_list: List of segments
        :return: List of indices for the given segments
        """
        return [self._segment_to_index[segment] for segment in segment_list]


    def pair_distance(self, segment_a: MessageSegment, segment_b: MessageSegment) -> numpy.float64:
        # noinspection PyUnresolvedReferences
        """
        Retrieve the distance between two segments.

        >>> from itertools import combinations
        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.analyzers import Value
        >>>
        >>> bytedata = [
        ...     bytes([1, 2, 3, 4]),
        ...     bytes([   2, 3, 4]),
        ...     bytes([   1, 3, 4]),
        ...     bytes([   2, 4   ]),
        ...     bytes([   2, 3   ]),
        ...     bytes([20, 30, 37, 50, 69, 2, 30]),
        ...     bytes([        37,  5, 69       ]),
        ...     bytes([0, 0, 0, 0]),
        ...     bytes([3, 2, 3, 4])
        ...     ]
        >>> messages  = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(message) for message in messages]
        >>> segments  = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> for a, b in list(combinations(range(len(distance_calc.segments)), 2)):
        ...     if not distance_calc.pair_distance(segments[a], segments[b]) == distance_calc.distance_matrix[a, b]:
        ...         print("Failed")

        :param segment_a: First segment
        :param segment_b: Second segment
        :return: Distance between segment_a and segment_b
        """
        index_a = self._segment_to_index[segment_a]
        index_b = self._segment_to_index[segment_b]
        return self._distances[index_a, index_b]

    def distances_subset(self, segments_a: Sequence[AbstractSegment], segments_b: Sequence[AbstractSegment] = None) \
            -> numpy.ndarray:
        """
        Retrieve a matrix of pairwise distances for two lists of segments.

        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> segments = generate_test_segments()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> distance_calc.distances_subset(segments[:3], segments[-3:])
        array([[0.728 , 1.    , 0.125 ],
               [0.679 , 1.    , 0.2144],
               [0.696 , 1.    , 0.3018]], dtype=float16)
        >>> (distance_calc.distances_subset(segments[:3], segments[-3:]) == distance_calc.distance_matrix[:3,-3:]).all()
        np.True_

        :param segments_a: List of row segments
        :param segments_b: List of column segments
        :return: Matrix of distances: segments_a are rows, segments_b are columns.
        """
        row_segments = segments_a
        col_segments = segments_a if segments_b is None else segments_b
        row_indices = list(self.segments_to_index(row_segments))
        if segments_b is not None:
            col_indices = list(self.segments_to_index(col_segments))
        else:
            col_indices = row_indices

        if len(row_indices) == 0 or len(col_indices) == 0:
            return MemmapDC.large_filled((len(row_indices), len(col_indices)))

        return numpy.ascontiguousarray(self._distances[numpy.ix_(row_indices, col_indices)])

    def group_by_length(self) -> Dict[int, List[Tuple[int, int, Tuple[float]]]]:
        """
        Groups segments by value length.

        Used in constructor.

        >>> from pprint import pprint
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> segments = generate_test_segments()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> pprint(distance_calc.group_by_length())
        {2: [(3, 2, (2, 4)), (4, 2, (2, 3))],
         3: [(1, 3, (2, 3, 4)), (2, 3, (1, 3, 4)), (6, 3, (37, 5, 69))],
         4: [(0, 4, (1, 2, 3, 4)), (7, 4, (0, 0, 0, 0)), (8, 4, (3, 2, 3, 4))],
         7: [(5, 7, (20, 30, 37, 50, 69, 2, 30))]}


        :return: a dict mapping the length to the list of MessageSegments of that length.
        """
        segments_by_length = dict()
        for segment in self._quick_segments:
            segment_length = segment[1]
            if segment_length not in segments_by_length:
                segments_by_length[segment_length] = list()
            segments_by_length[segment_length].append(segment)
        return segments_by_length

    @staticmethod
    def __prepare_values_matrix(segments: List[Tuple[int, int, Tuple[float]]], method) -> Tuple[str, numpy.ndarray]:
        # noinspection PyUnresolvedReferences,PyProtectedMember
        """
        Prepare a values matrix as input for distance calculation. This means extracting the values from all segments
        and placing them into an array. The preparation also includes handling of cosine zero vectors.

        >>> from tabulate import tabulate
        >>> testdata =  [(0, 4, (1, 2, 3, 4)),
        ...              (1, 3, (2, 3, 4)),
        ...              (2, 3, (1, 3, 4)),
        ...              (3, 2, (2, 4)),
        ...              (4, 2, (2, 3)),
        ...              (5, 7, (20, 30, 37, 50, 69, 2, 30)),
        ...              (6, 3, (37, 5, 69)),
        ...              (7, 4, (0, 0, 0, 0)),
        ...              (8, 4, (3, 2, 3, 4))]
        >>> prepared_matrix = DistanceCalculator._DistanceCalculator__prepare_values_matrix(testdata, 'canberra')
        >>> print(prepared_matrix[0])
        canberra
        >>> print(tabulate(prepared_matrix[1]))
        --  --  ---  ---  ---  ---  ---
         1   2    3    4  nan  nan  nan
         2   3    4  nan  nan  nan  nan
         1   3    4  nan  nan  nan  nan
         2   4  nan  nan  nan  nan  nan
         2   3  nan  nan  nan  nan  nan
        20  30   37   50   69    2   30
        37   5   69  nan  nan  nan  nan
         0   0    0    0  nan  nan  nan
         3   2    3    4  nan  nan  nan
        --  --  ---  ---  ---  ---  ---



        :param segments: List of the indices and length and values in format of self._quick_segments
        :param method: The distance method to use
        :return: A tuple of the method-str (may have been adjusted) and the values matrix as numpy array.
        """
        # fallback for vectors of length 1
        if segments[0][1] == 1:
            # there is no simple fallback solution for 'correlation'
            # factor = 2 if method == 'correlation' else 1
            if method in ('correlation', 'correlate'):
                raise NotImplementedError("There is no simple fallback solution to correlate segments of length 1!")
            if method == 'cosine':
                method = 'canberra'

        first_len = len(segments[0][2])
        if all(len(segment[2]) == first_len for segment in segments):
            segment_values_matrix = numpy.array([segment[2] for segment in segments], dtype=float)
            if method == 'cosine':
                # comparing to zero vectors is undefined in cosine.
                # Its semantically equivalent to a (small) horizontal vector
                nan_mask = numpy.isnan(segment_values_matrix)
                has_valid = ~numpy.all(nan_mask, axis=1)
                has_nonzero = numpy.any((segment_values_matrix != 0) & ~nan_mask, axis=1)
                zero_rows = has_valid & ~has_nonzero
                if numpy.any(zero_rows):
                    segment_values_matrix[zero_rows] = numpy.where(
                        nan_mask[zero_rows], numpy.nan, 1e-16
                    )
        else:
            max_len = max(len(segment[2]) for segment in segments)
            # Create a NumPy array with NaN values
            segment_values_matrix = numpy.full((len(segments), max_len), numpy.nan)
            if method == 'cosine':
                for row_idx, segment in enumerate(segments):
                    vals = numpy.asarray(segment[2], dtype=float)
                    nan_mask = numpy.isnan(vals)
                    has_valid = not numpy.all(nan_mask)
                    has_nonzero = numpy.any((vals != 0) & ~nan_mask)
                    cosine_segment = (
                        vals if (not has_valid or has_nonzero)
                        else numpy.where(nan_mask, numpy.nan, 1e-16)
                    )
                    segment_values_matrix[row_idx, :len(cosine_segment)] = cosine_segment
            else:
                for row_idx, segment in enumerate(segments):
                    segment_values_matrix[row_idx, :len(segment[2])] = segment[2]

        return method, segment_values_matrix

    @staticmethod
    def _prepare_nan_distance_vectors(
        values_a: Sequence[float], values_b: Sequence[float]
    ) -> Tuple[numpy.ndarray, numpy.ndarray, bool, bool, numpy.ndarray, int, int, int, int]:
        """Pad value sequences with NaN to equal length and compute shared NaN-mask metadata."""
        len_a, len_b = len(values_a), len(values_b)
        max_len = max(len_a, len_b)
        if len_a == len_b:
            vec_a = numpy.asarray(values_a, dtype=float)
            vec_b = numpy.asarray(values_b, dtype=float)
        else:
            vec_a = numpy.full(max_len, numpy.nan, dtype=float)
            vec_b = numpy.full(max_len, numpy.nan, dtype=float)
            vec_a[:len_a] = values_a
            vec_b[:len_b] = values_b

        nan_a = numpy.isnan(vec_a)
        nan_b = numpy.isnan(vec_b)
        is_identical = bool(
            values_a == values_b
            or (nan_a.all() and nan_b.all())
            or numpy.array_equal(vec_a, vec_b, equal_nan=True)
        )
        has_any_nan = bool(nan_a.any() or nan_b.any())
        valid_mask = ~(nan_a | nan_b)
        valid_count = int(numpy.sum(valid_mask))
        mismatched_nan_count = int(numpy.sum(nan_a ^ nan_b))
        compared_len = valid_count + mismatched_nan_count
        return (
            vec_a, vec_b, is_identical, has_any_nan,
            valid_mask, valid_count, mismatched_nan_count, compared_len, max_len,
        )

    @staticmethod
    def _calc_cosine_distance_with_nan(
        values_a: Sequence[float], values_b: Sequence[float]
    ) -> float:
        """
        Calculate cosine distance between two value sequences when at least one contains NaN values.
        Valid overlapping components are compared via cosine distance (or 1D Canberra fallback for a single
        overlapping component), and mismatched NaN positions (where one sequence has a value and the other
        has NaN) contribute maximum cosine distance (1.0) weighted by the number of compared positions.
        """
        (
            vec_a, vec_b, is_identical, has_any_nan,
            valid_mask, valid_count, mismatched_nan_count, compared_len, _,
        ) = DistanceCalculator._prepare_nan_distance_vectors(values_a, values_b)
        if is_identical:
            return 0.0
        if not has_any_nan:
            raise ValueError(
                'An unresolved zero-values vector could not be handled by method cosine'
                ' the segment values are: {}\nand {}'.format(values_a, values_b)
            )
        if valid_count == 0 or compared_len == 0:
            return 1.0

        sub_a = vec_a[valid_mask]
        sub_b = vec_b[valid_mask]
        if valid_count == 1:
            denom = abs(sub_a[0]) + abs(sub_b[0])
            valid_dist = 0.0 if denom == 0 else float(abs(sub_a[0] - sub_b[0]) / denom)
        else:
            if not numpy.any(sub_a != 0):
                sub_a = numpy.full_like(sub_a, 1e-16)
            if not numpy.any(sub_b != 0):
                sub_b = numpy.full_like(sub_b, 1e-16)
            valid_dist = float(scipy.spatial.distance.cosine(sub_a, sub_b))

        return float((valid_count * valid_dist + mismatched_nan_count * 1.0) / compared_len)

    @staticmethod
    def _calc_canberra_distance_with_nan(
        values_a: Sequence[float], values_b: Sequence[float]
    ) -> float:
        """
        Calculate Canberra distance between two value sequences when at least one contains NaN values.
        Valid overlapping components are compared via Canberra distance, and mismatched NaN positions
        (where one sequence has a value and the other has NaN) contribute the maximum 1D Canberra
        term (1.0), scaled to the vector dimensionality so norm_factor('canberra', dimensions)
        normalizes the distance to [0, 1].
        """
        (
            vec_a, vec_b, is_identical, _,
            valid_mask, valid_count, mismatched_nan_count, compared_len, max_len,
        ) = DistanceCalculator._prepare_nan_distance_vectors(values_a, values_b)
        if is_identical or compared_len == 0:
            return 0.0
        if valid_count == 0:
            return float(max_len)

        sub_a = vec_a[valid_mask]
        sub_b = vec_b[valid_mask]
        valid_dist = float(scipy.spatial.distance.canberra(sub_a, sub_b))
        return float((valid_dist + mismatched_nan_count * 1.0) * (max_len / compared_len))

    @staticmethod
    def _calc_correlation_distance_with_nan(
        values_a: Sequence[float], values_b: Sequence[float]
    ) -> float:
        """
        Calculate correlation distance between two value sequences when scipy returns NaN (either due
        to NaN components or zero-variance / constant sequences).
        Valid overlapping components are compared via correlation distance (or 0.0 if identical, 2.0 if
        constant/1D and different), and mismatched NaN positions contribute maximum correlation distance
        (2.0) weighted by the number of compared positions so norm_factor('correlation') = 0.5 normalizes
        the distance to [0, 1].
        """
        (
            vec_a, vec_b, is_identical, _,
            valid_mask, valid_count, mismatched_nan_count, compared_len, _,
        ) = DistanceCalculator._prepare_nan_distance_vectors(values_a, values_b)
        if is_identical:
            return 0.0
        if valid_count == 0 or compared_len == 0:
            return 2.0

        sub_a = vec_a[valid_mask]
        sub_b = vec_b[valid_mask]
        if numpy.array_equal(sub_a, sub_b):
            valid_dist = 0.0
        elif valid_count == 1 or numpy.all(sub_a == sub_a[0]) or numpy.all(sub_b == sub_b[0]):
            valid_dist = 2.0
        else:
            valid_dist = float(scipy.spatial.distance.correlation(sub_a, sub_b))
            if numpy.isnan(valid_dist):
                valid_dist = 2.0

        return float((valid_count * valid_dist + mismatched_nan_count * 2.0) / compared_len)


    @staticmethod
    def calc_distances(segments: List[Tuple[int, int, Tuple[float]]], method='canberra') -> List[
        Tuple[int, int, float]
    ]:
        # noinspection PyProtectedMember,PyTypeChecker
        """
        Calculates pairwise distances for all input segments.
        The values of all segments have to be of the same length!

        >>> from pprint import pprint
        >>> testdata =  [(0, 4, (1, 2, 3, 4)),
        ...              (1, 4, (70, 42, 12, 230)),
        ...              (2, 4, (0, 0, 0, 0)),
        ...              (3, 4, (1, 2, 3, 4)),
        ...              (4, 4, (3, 2, 3, 4))]
        >>> pprint(DistanceCalculator.calc_distances(testdata, 'canberra'))
        [(0, 1, np.float64(3.446...)),
         (0, 2, np.float64(4.0)),
         (0, 3, np.float64(0.0)),
         (0, 4, np.float64(0.5)),
         (1, 2, np.float64(4.0)),
         (1, 3, np.float64(3.446...)),
         (1, 4, np.float64(3.392...)),
         (2, 3, np.float64(4.0)),
         (2, 4, np.float64(4.0)),
         (3, 4, np.float64(0.5))]

        :param segments: list of segments to calculate their similarity/distance for.
        :param method: The method to use for distance calculation. See scipy.spatial.distance.pdist.
            defaults to 'canberra'.
        :return: List of all pairwise distances between segments.
        """
        if DistanceCalculator.debug:
            import time
        method, segment_values_matrix = DistanceCalculator.__prepare_values_matrix(segments, method)

        if len(segments) == 1:
            return [(segments[0][0], segments[0][0], 0)]
        # This is the poodle's core
        segment_pair_distances = scipy.spatial.distance.pdist(segment_values_matrix, method)

        if not numpy.isnan(segment_pair_distances).any():
            indices = [segment[0] for segment in segments]
            return [
                (idx_a, idx_b, raw_distance)
                for (idx_a, idx_b), raw_distance in zip(itertools.combinations(indices, 2), segment_pair_distances)
            ]

        segment_pairs = list()
        for (segment_a, segment_b), raw_distance in zip(itertools.combinations(segments, 2), segment_pair_distances):
            if numpy.isnan(raw_distance):
                if method == 'cosine':
                    segment_distance = DistanceCalculator._calc_cosine_distance_with_nan(segment_a[2], segment_b[2])
                elif method == 'canberra':
                    segment_distance = DistanceCalculator._calc_canberra_distance_with_nan(segment_a[2], segment_b[2])
                elif method == 'correlation':
                    segment_distance = DistanceCalculator._calc_correlation_distance_with_nan(segment_a[2], segment_b[2])
                else:
                    raise NotImplementedError('Handling of NaN distances needs to be defined for method ' + method)
            else:
                segment_distance = raw_distance
            segment_pairs.append((segment_a[0], segment_b[0], segment_distance))
        return segment_pairs

    @staticmethod
    def _get_distance_matrix(distances: Iterable[Tuple[int, int, float]], segment_count: int) -> numpy.ndarray:
        # noinspection PyProtectedMember
        """
        Arrange the representation of the pairwise similarities of the input parameter in an symmetric array.
        The order of the matrix elements in each row and column is the same as in self._segments.

        Distances for pair not included in the list parameter are considered incomparable and set to -1 in the
        resulting matrix.

        Used in constructor.

        >>> from tabulate import tabulate
        >>> from nemere.inference.templates import DistanceCalculator
        >>> testdata =  [(3, 3, 0.0),
        ...              (0, 3, 0.80835755871765202),
        ...              (5, 3, 1.0),
        ...              (1, 3, 0.78816607689353413),
        ...              (4, 3, 0.57661277498012198),
        ...              (2, 3, 0.7091107871720117),
        ...              (0, 5, 1.0),
        ...              (1, 0, 0.21437499999999998),
        ...              (1, 5, 1.0),
        ...              (4, 0, 0.74803614550403941),
        ...              (4, 5, 1.0),
        ...              (2, 0, 0.39749999999999996),
        ...              (2, 5, 1.0),
        ...              (1, 4, 0.67928228544666891),
        ...              (2, 1, 0.2974074074074074),
        ...              (2, 4, 0.70049738841405507),
        ...              (2, 2, 0.0)]
        >>> distance_matrix = DistanceCalculator._get_distance_matrix(testdata, 7)
        >>> print(tabulate(distance_matrix, floatfmt=".2f"))
        -----  -----  -----  -----  -----  -----  -----
         0.00   0.21   0.40   0.81   0.75   1.00  -1.00
         0.21   0.00   0.30   0.79   0.68   1.00  -1.00
         0.40   0.30   0.00   0.71   0.70   1.00  -1.00
         0.81   0.79   0.71   0.00   0.58   1.00  -1.00
         0.75   0.68   0.70   0.58   0.00   1.00  -1.00
         1.00   1.00   1.00   1.00   1.00   0.00  -1.00
        -1.00  -1.00  -1.00  -1.00  -1.00  -1.00   0.00
        -----  -----  -----  -----  -----  -----  -----

        :param distances: The pairwise similarities to arrange.
        :return: The distance matrix for the given similarities.
            -1 for each undefined element, 0 in the diagonal, even if not given in the input.
        """
        from nemere.inference.segmentHandler import matrix_from_tpairs
        distance_matrix = matrix_from_tpairs(distances, range(segment_count),
                                  incomparable=-1)
        return distance_matrix


    @staticmethod
    def embed_segment(short_segment: Tuple[int, int, Tuple[float]], long_segment: Tuple[int, int, Tuple[float]],
                     method='canberra'):
        # noinspection PyTypeChecker
        """
        Embed shorter segment in longer one to determine a "partial" similarity-based distance between the segments.
        Enumerates all possible shifts of overlaying the short above of the long segment (including symmetric +/-1 byte
        overlapping truncations at the left and right edges when applicable) and returns the minimum distance of any
        of the distance calculations performed for each of these overlays.

        >>> testdata = [(0, 4, [1, 2, 3, 4]),
        ...             (1, 3,    [2, 3, 4]),
        ...             (2, 3,    [1, 3, 4]),
        ...             (3, 2,       [2, 4]),
        ...             (4, 2,    [2, 3]),
        ...             (5, 7, [20, 30, 37, 50, 69, 2, 30]),
        ...             (6, 3,         [37,  5, 69]),
        ...             (7, 4, [0, 0, 0, 0]),
        ...             (8, 4, [3, 2, 3, 4])]
        >>> DistanceCalculator.embed_segment(testdata[1], testdata[0], method='canberra')
        ('canberra', np.int64(1), (1, 0, np.float64(0.0)))
        >>> DistanceCalculator.embed_segment(testdata[2], testdata[0])
        ('canberra', np.int64(1), (2, 0, np.float64(0.3333...)))
        >>> DistanceCalculator.embed_segment(testdata[3], testdata[2])
        ('canberra', np.int64(1), (3, 2, np.float64(0.2...)))
        >>> DistanceCalculator.embed_segment(testdata[6], testdata[0])
        ('canberra', np.int64(2), (6, 0, np.float64(1.961111111111111)))
        >>> DistanceCalculator.embed_segment(testdata[7], testdata[5])
        ('canberra', np.int64(0), (7, 5, np.float64(4.0)))
        >>> DistanceCalculator.embed_segment(testdata[3], testdata[0])
        ('canberra', np.int64(1), (3, 0, np.float64(0.1428...)))
        >>> DistanceCalculator.embed_segment(testdata[4], testdata[0])
        ('canberra', np.int64(1), (4, 0, np.float64(0.0)))
        >>> DistanceCalculator.embed_segment(testdata[6], testdata[5])
        ('canberra', np.int64(2), (6, 5, np.float64(0.8181...)))

        :param short_segment: The shorter of the two input segments.
        :param long_segment: The longer of the two input segments.
        :param method: The distance method to use.
        :return: The minimal partial distance between the segments, wrapped in an "InterSegment-Tuple":
            (method, offset, (
                index of short_segment, index of long_segment, distance between the two
            ))
        """
        assert long_segment[1] > short_segment[1]

        full_max_offset = long_segment[1] - short_segment[1]
        if DistanceCalculator.offset_cutoff is not None:
            max_offset = min(DistanceCalculator.offset_cutoff, full_max_offset)
        else:
            max_offset = full_max_offset

        subsets = list()
        for offset in range(0, max_offset + 1):
            offset_segment = long_segment[2][offset:offset + short_segment[1]]
            subsets.append((-1, short_segment[1], offset_segment))
        method, segment_values_matrix = DistanceCalculator.__prepare_values_matrix(subsets, method)
        _, short_values_matrix = DistanceCalculator.__prepare_values_matrix([short_segment], method)

        subset_distances = scipy.spatial.distance.cdist(segment_values_matrix, short_values_matrix, method)
        if method in ('cosine', 'canberra', 'correlation') and numpy.isnan(subset_distances).any():
            nan_handler = (
                DistanceCalculator._calc_cosine_distance_with_nan
                if method == 'cosine'
                else DistanceCalculator._calc_canberra_distance_with_nan
                if method == 'canberra'
                else DistanceCalculator._calc_correlation_distance_with_nan
            )
            for idx, subset_segment in enumerate(subsets):
                if numpy.isnan(subset_distances[idx, 0]):
                    subset_distances[idx, 0] = nan_handler(subset_segment[2], short_segment[2])
        shift = subset_distances.argmin() # for debugging and evaluation
        # noinspection PyArgumentList
        distance = subset_distances.min()

        # overlapping offsets: -1 (left 1-byte overhang) and full_max_offset + 1 (right 1-byte overhang)
        if short_segment[1] > 1:
            if method == 'canberra':
                penalty = 1.0
            elif method == 'euclidean':
                penalty = 255.0
            elif method == 'sqeuclidean':
                penalty = 255.0 ** 2
            elif method in ('cosine', 'correlation'):
                penalty = 1.0 / short_segment[1]
            else:
                penalty = 1.0

            trunc_len = short_segment[1] - 1
            if not (trunc_len == 1 and method in ('correlation', 'correlate')):
                trunc_candidates = [
                    (
                        numpy.int64(-1),
                        short_segment[2][1:],
                        long_segment[2][0:trunc_len],
                    ),
                ]
                # Test the symmetric right-edge +1 overhang only when the sliding window reached the right edge
                if max_offset == full_max_offset:
                    trunc_candidates.append((
                        numpy.int64(full_max_offset + 1),
                        short_segment[2][:-1],
                        long_segment[2][long_segment[1] - trunc_len:],
                    ))

                for cand_shift, short_truncated, long_truncated in trunc_candidates:
                    trunc_method, long_trunc_matrix = DistanceCalculator.__prepare_values_matrix(
                        [(-1, trunc_len, long_truncated)], method
                    )
                    _, short_trunc_matrix = DistanceCalculator.__prepare_values_matrix(
                        [(-1, trunc_len, short_truncated)], method
                    )
                    raw_trunc_dist = scipy.spatial.distance.cdist(
                        long_trunc_matrix, short_trunc_matrix, trunc_method
                    )[0, 0]
                    if trunc_method in ('cosine', 'canberra', 'correlation') and numpy.isnan(raw_trunc_dist):
                        nan_handler = (
                            DistanceCalculator._calc_cosine_distance_with_nan
                            if trunc_method == 'cosine'
                            else DistanceCalculator._calc_canberra_distance_with_nan
                            if trunc_method == 'canberra'
                            else DistanceCalculator._calc_correlation_distance_with_nan
                        )
                        raw_trunc_dist = nan_handler(long_truncated, short_truncated)
                    truncated_distance = raw_trunc_dist + penalty

                    if truncated_distance < distance:
                        shift = cand_shift
                        distance = truncated_distance

        return method, shift, (short_segment[0], long_segment[0], distance)

    @staticmethod
    def sigmoid_threshold(x: float, shift=0.5):
        """
        Standard sigmoid threshold function to transform x.

        >>> DistanceCalculator.sigmoid_threshold(.42)
        np.float64(0.312261360...

        >>> DistanceCalculator.sigmoid_threshold(.23)
        np.float64(0.065083072...

        :param x: The (distance) value to transform.
        :param shift: The shift of the threshold between 0 and 1.
        :return: The transformed (distance) value.
        """
        return 1 / (1 + numpy.exp(-numpy.pi ** 2 * (x - shift)))

    @staticmethod
    def neutral_threshold(x: float):
        """
        Neutral dummy threshold function to NOT transform x.

        >>> DistanceCalculator.neutral_threshold(42.23)
        42.23

        :param x: The (distance) value NOT to transform.
        :return: The original (distance) value.
        """
        return x


    def _embed_and_calc_distances(self) -> \
            Iterator[Tuple[int, int, float]]:
        """
        Embed all shorter Segments into all larger ones and use the resulting pairwise distances to generate a
        complete distance list of all combinations of the into segment list regardless of their length.

        >>> from tabulate import tabulate
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> segments = generate_test_segments()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> print(tabulate([
        ...     [ min(segments[0].length, segments[1].length), segments[0].values, segments[1].values, distance_calc.pair_distance(segments[0], segments[1]) ],
        ...     [ min(segments[0].length, segments[2].length), segments[0].values, segments[2].values, distance_calc.pair_distance(segments[0], segments[2]) ],
        ...     [ min(segments[2].length, segments[3].length), segments[2].values, segments[3].values, distance_calc.pair_distance(segments[2], segments[3]) ],
        ...     [ min(segments[6].length, segments[0].length), segments[6].values, segments[0].values, distance_calc.pair_distance(segments[6], segments[0]) ],
        ...     [ min(segments[5].length, segments[7].length), segments[5].values, segments[7].values, distance_calc.pair_distance(segments[5], segments[7]) ],
        ...     [ min(segments[0].length, segments[3].length), segments[0].values, segments[3].values, distance_calc.pair_distance(segments[0], segments[3]) ],
        ...     [ min(segments[0].length, segments[4].length), segments[0].values, segments[4].values, distance_calc.pair_distance(segments[0], segments[4]) ],
        ...     [ min(segments[5].length, segments[6].length), segments[5].values, segments[6].values, distance_calc.pair_distance(segments[5], segments[6]) ],
        ...     [ min(segments[0].length, segments[7].length), segments[0].values, segments[7].values, distance_calc.pair_distance(segments[0], segments[7]) ],
        ...     [ min(segments[3].length, segments[4].length), segments[3].values, segments[4].values, distance_calc.pair_distance(segments[3], segments[4]) ],
        ...     [ min(segments[0].length, segments[8].length), segments[0].values, segments[8].values, distance_calc.pair_distance(segments[0], segments[8]) ],
        ... ], floatfmt=".2f"))
        -  ---------------------------  ------------  ----
        3  (1, 2, 3, 4)                 (2, 3, 4)     0.21
        3  (1, 2, 3, 4)                 (1, 3, 4)     0.30
        2  (1, 3, 4)                    (2, 4)        0.37
        3  (37, 5, 69)                  (1, 2, 3, 4)  0.73
        4  (20, 30, 37, 50, 69, 2, 30)  (0, 0, 0, 0)  1.00
        2  (1, 2, 3, 4)                 (2, 4)        0.44
        2  (1, 2, 3, 4)                 (2, 3)        0.40
        3  (20, 30, 37, 50, 69, 2, 30)  (37, 5, 69)   0.58
        4  (1, 2, 3, 4)                 (0, 0, 0, 0)  1.00
        2  (2, 4)                       (2, 3)        0.07
        4  (1, 2, 3, 4)                 (3, 2, 3, 4)  0.12
        -  ---------------------------  ------------  ----

        :return: List of Tuples
            (index of segment in self._segments), (segment length), (Tuple of segment analyzer values)
        """
        from concurrent.futures.process import BrokenProcessPool
        import time

        dissimilarity_count = 0
        length_groups = self.group_by_length()  # segment list is in format of self._quick_segments

        start_time = time.time()

        sorted_lengths_desc = list(reversed(sorted(length_groups.keys())))  # lengths, sorted by decreasing length

        if not parallelDistanceCalc:
            for outer_length in sorted_lengths_desc:
                for dissimilarity in self._outerloop(length_groups, outer_length, sorted_lengths_desc):
                    dissimilarity_count += 1
                    # split off the offset if present (None in case of equal length segments)
                    if dissimilarity[3] is not None:
                        self._offsets[(dissimilarity[0], dissimilarity[1])] = dissimilarity[3]
                    yield dissimilarity[0], dissimilarity[1], dissimilarity[2]
        else:
            import concurrent.futures
            domain = self._segments[0].analyzer.domain if len(self._segments) > 0 else (0.0, 255.0)
            workers = (cpu_count() - 1) if cpu_count() else 1
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:   # Process # Thread
                future_to_length = dict()
                for outer_length in sorted_lengths_desc:
                    future_to_length[executor.submit(
                        _outerloop_worker,
                        length_groups, outer_length, sorted_lengths_desc,
                        self._method, domain,
                        self.threshold_function, self.threshold_args,
                        self._relief_factor, self._offset_cutoff,
                        DistanceCalculator.debug
                    )] = outer_length
                results_by_length = dict()
                for future in concurrent.futures.as_completed(future_to_length.keys()):
                    try:
                        results_by_length[future_to_length[future]] = future.result()
                    except BrokenProcessPool as error:
                        failed_length = future_to_length[future]
                        logger.error(
                            "Process pool broken while calculating distances for outer_length %s: %s",
                            failed_length,
                            error,
                        )
                        if DistanceCalculator.debug and sys.stdin.isatty():
                            import IPython
                            print("Process failed. outer_length ", failed_length)
                            print()
                            IPython.embed()
                        raise error
                for outer_length in sorted_lengths_desc:
                    for dissimilarity in results_by_length[outer_length]:
                        dissimilarity_count += 1
                        # split off the offset if present (None in case of equal length segments)
                        if dissimilarity[3] is not None:
                            self._offsets[(dissimilarity[0], dissimilarity[1])] = dissimilarity[3]
                        yield dissimilarity[0], dissimilarity[1], dissimilarity[2]

        runtime = time.time() - start_time
        print("Calculated distances for {} segment pairs in {:.2f} seconds.".format(dissimilarity_count, runtime))


    def _outerloop(self, length_groups, outer_length, sorted_lengths_desc):
        """
        explicit function for the outer loop of _embed_and_calc_distances() for profiling it

        :return:
        """
        domain = self._segments[0].analyzer.domain if len(self._segments) > 0 else (0.0, 255.0)
        return _outerloop_worker(
            length_groups, outer_length, sorted_lengths_desc,
            self._method, domain,
            self.threshold_function, self.threshold_args,
            self._relief_factor, self._offset_cutoff,
            DistanceCalculator.debug
        )


    def _norm_factor(self, dimensions: int):
        """
        For a distance value with given number of dimensions, calculate the factor to normalize this distance.
        For further parameters for this calculation, it uses this objects configuration.

        :param dimensions: The number of dimensions of the shorter segment
        :return: Factor to multiply to the corresponding distance to normalize it to 1.
        """
        return norm_factor(self._method, dimensions, self._segments[0].analyzer.domain)


    @staticmethod
    def norm_factor(method: str, dimensions: int, analyzer_domain: Tuple[float, float]):
        """
        For a distance value with given parameters, calculate the factor to normalize this distance.
        This is static for cosine and correlation, but dynamic for canberra and euclidean measures.

        >>> DistanceCalculator.norm_factor("euclidean", 4, (0.0, 2.0))
        0.125
        >>> DistanceCalculator.norm_factor("canberra", 4, (0.0, 2.0))
        0.25
        >>> DistanceCalculator.norm_factor("cosine", 4, (0.0, 2.0))
        1.0

        :param method: distance calculation method. One of cosine, correlation, canberra, euclidean, sqeuclidean
        :param dimensions: The number of dimensions of the shorter segment
        :param analyzer_domain: the value domain of the used analyzer
        :return: Factor to multiply to the corresponding distance to normalize it to 1.
        """
        return norm_factor(method, dimensions, analyzer_domain)

    def neighbors(self, segment: AbstractSegment, subset: List[MessageSegment]=None) -> List[Tuple[int, float]]:
        # noinspection PyUnresolvedReferences
        """

        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.analyzers import Value
        >>>
        >>> bytedata = [
        ...     bytes([1, 2, 3, 4]),
        ...     bytes([   2, 3, 4]),
        ...     bytes([   1, 3, 4]),
        ...     bytes([   2, 4   ]),
        ...     bytes([   2, 3   ]),
        ...     bytes([20, 30, 37, 50, 69, 2, 30]),
        ...     bytes([        37,  5, 69       ]),
        ...     bytes([0, 0, 0, 0]),
        ...     bytes([3, 2, 3, 4])
        ...     ]
        >>> messages  = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(message) for message in messages]
        >>> segments  = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> neighbor_list = distance_calc.neighbors(segments[2], segments[3:7])
        >>> expected_distances = [distance_calc.pair_distance(segments[2], segments[3]),
        ...         distance_calc.pair_distance(segments[2], segments[4]),
        ...         distance_calc.pair_distance(segments[2], segments[5]),
        ...         distance_calc.pair_distance(segments[2], segments[6])]
        >>> neighbor_list
        [(0, np.float16(0.3677)), (1, np.float16(0.4146)), (3, np.float16(0.696)), (2, np.float16(0.7935))]
        >>> [expected_distances[a] for a, b in neighbor_list] == [a[1] for a in neighbor_list]
        True

        :param segment: Segment to get the neighbors for.
        :param subset: The subset of MessageSegments to use from this DistanceCalculator object, if any.
        :return: An ascendingly sorted list of neighbors of parameter segment
            from all the segments in this object (if subset is None)
            or from the segments in subset.
            The result is a list of tuples with
                * the index of the neighbor (from self.segments or the subset list, respectively) and
                * the distance to this neighbor
        """
        segment_index = self.segments_to_index([segment])[0]
        if subset:
            mask = self.segments_to_index(subset)
            assert len(mask) == len(subset)
        else:
            # mask self identity by "None"-value if applicable
            mask = list(range(segment_index)) + [None] + list(range(segment_index + 1, self._distances.shape[0]))

        candidate_distances = self._distances[:, segment_index]
        neighbors = sorted(
            [(neighbor_pos, candidate_distances[candidate_idx])
             for neighbor_pos, candidate_idx in enumerate(mask) if candidate_idx is not None],
            key=lambda entry: entry[1],
        )
        return neighbors

    @staticmethod
    def _check_cache_file(analysis_title: str, tokenizer: str, pcap_filename: str):
        from os.path import splitext, basename, exists, join
        from nemere.core import cacheFolder
        pcap_name = splitext(basename(pcap_filename))[0]
        cache_filename = 'cache-dc-{}-{}-{}.{}'.format(analysis_title, tokenizer, pcap_name, 'dc')
        cache_filename = join(cacheFolder, cache_filename)
        if not exists(cache_filename):
            return False, cache_filename
        else:
            return True, cache_filename

    @staticmethod
    def load_cached(analysis_title: str, tokenizer: str, pcap_filename: str) -> Tuple[
            List[Tuple[MessageSegment]], 'MessageComparator', 'DistanceCalculator'
    ]:
        """
        Loads a cached DistanceCalculator instance from the filesystem. If none is found or the requested parameters
        differ, return None.

        :return: A cached DistanceCalculator or None
        """
        import pickle
        from nemere.validation.dissectorMatcher import MessageComparator

        cache_exists, cache_filename = DistanceCalculator._check_cache_file(analysis_title, tokenizer, pcap_filename)

        if cache_exists:
            print("Load distances from cache file {}".format(cache_filename))
            segmented_messages, comparator, distance_calc = pickle.load(open(cache_filename, 'rb'))
            if not (isinstance(comparator, MessageComparator)
                    and isinstance(distance_calc, DistanceCalculator)
                    and isinstance(segmented_messages, List)
            ):
                raise TypeError("Cached objects in file " + cache_filename + " are of unexpected type.")
            return segmented_messages, comparator, distance_calc
        else:
            raise FileNotFoundError("Cache file " + cache_filename + " not found.")

    def save_cached(self, analysis_title: str, tokenizer: str,
                   comparator: 'MessageComparator', segmented_messages: List[Tuple[MessageSegment]]):
        """
        cache the DistanceCalculator and necessary auxiliary objects comparator and segmented_messages to the filesystem

        :param analysis_title:
        :param tokenizer:
        :param comparator:
        :param segmented_messages:
        :return:
        """
        import pickle
        cache_exists, cache_filename = DistanceCalculator._check_cache_file(
            analysis_title, tokenizer, comparator.specimens.pcap_file_name)
        if not cache_exists:
            with open(cache_filename, 'wb') as cache_file:
                pickle.dump((segmented_messages, comparator, self), cache_file, pickle.HIGHEST_PROTOCOL)
        else:
            raise FileExistsError("Cache file" + cache_filename + " already exists. Abort saving.")


    def find_medoid(self, segments: List[AbstractSegment]) -> AbstractSegment:
        """
        Find the medoid closest describing the given list of segments.

        :param segments: a list of segments that must be known to this template generator.
        :return: The MessageSegment from segments that is the list's medoid.
        """
        distance_submatrix = self.distances_subset(segments)
        medoid_index = distance_submatrix.sum(axis=1).argmin()
        return segments[medoid_index]

    def _manipulate_chars(self, char_match_gain = .5):
        """
        Manipulate (decrease) calculated distances for all char/char pairs.

        :param char_match_gain: Factor to multiply to each distance of a chars-chars pair in self.distance_matrix.
            try 0.33 or 0.5 or x
        :return:
        """
        from itertools import combinations
        from nemere.inference.segmentHandler import filter_chars

        assert all((isinstance(segment, AbstractSegment) for segment in self.segments))
        char_segments = filter_chars(self.segments)
        char_indices = self.segments_to_index(char_segments)

        # for all combinations of pairs from char_indices
        for index_a, index_b in combinations(char_indices, 2):
            # decrease distance by factor
            self._distances[index_a, index_b] = self._distances[index_a, index_b] * char_match_gain
            self._distances[index_b, index_a] = self._distances[index_b, index_a] * char_match_gain



class Template(AbstractSegment):
    """
    Represents a template for some group of similar MessageSegments.
    A Templates values are either the values of a medoid or the mean of values per vector component.
    """

    def __init__(self, values: Union[Tuple[Union[float, int]], MessageSegment],
                 base_segments: Iterable[AbstractSegment],
                 method='canberra'):
        """
        :param values: The values of the template (e. g. medoid or mean)
        :param base_segments: The Segments this template represents and is based on.
        :param method: The distance method to use for calculating further distances if necessary.
        """
        super().__init__()
        if isinstance(values, MessageSegment):
            self._values = values.values
            self.medoid = values
        else:
            self._values = values
            self.medoid = None
        self.base_segments = list(base_segments)  # list/cluster of MessageSegments this template was generated from.
        self.check_segments_analysis()
        self._method = method
        self.length = len(self._values)


    @property
    def bytes(self):
        if isinstance(self._values, numpy.ndarray):
            if any(numpy.isnan(self._values)):
                return None
            byte_ints = self._values.astype(int).tolist()
            # noinspection PyTypeChecker
            return bytes(byte_ints)
        if isinstance(self._values, Iterable):
            if any(numpy.isnan(self._values)):
                return None
            return bytes(self._values)
        return None


    @property
    def analyzer(self):
        return self.base_segments[0].analyzer


    def check_segments_analysis(self):
        """
        Validate that all base segments of this template are configured with the same type of analysis.

        :raises: ValueError if not all analysis types and parameters of the base segments are identical.
        :return: Doesn't return anything if all is well. Raises a ValueError otherwise.
        """
        for base_segment in self.base_segments[1:]:
            if type(self.base_segments[0].analyzer) != type(base_segment.analyzer) \
                    or self.base_segments[0].analyzer.analysis_params != base_segment.analyzer.analysis_params:
                error_detail = '\n{} mismatches {}'.format(type(self.base_segments[0].analyzer), type(base_segment)) \
                    if type(self.base_segments[0].analyzer) != type(base_segment.analyzer) \
                    else '\nArguments {} mismatch {}'.format(self.base_segments[0].analyzer.analysis_params,
                                                             base_segment.analyzer.analysis_params)
                raise ValueError('All segments a template is based on need to have the same analyzer type.'
                                 + error_detail)


    def distances_to(self):
        """
        Calculate the normalized distances to the template (cluster center, not medoid).

        Only supports single length segments and does not support a threshold function.

        :return: Array of distances
        """
        base_values = numpy.array([segment.values for segment in self.base_segments])
        assert base_values.shape[1] == self.values.shape[0], "cannot calc distances to mixed lengths segments"
        center_distances = scipy.spatial.distance.cdist(self.values.reshape((1, self.values.shape[0])),
                                               base_values, self._method)
        normalization_factor = norm_factor(self._method, len(self.values), self.base_segments[0].analyzer.domain)
        return normalization_factor * center_distances


    def distances_to_mixed_length(self, distance_calc: DistanceCalculator = None):
        # noinspection PyTypeChecker
        """
        Get distances to the medoid of this template.
        If no DistanceCalculator is given, does not support a threshold function.

        >>> from tabulate import tabulate
        >>> from scipy.spatial.distance import cdist
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> from nemere.inference.templates import DistanceCalculator, Template, parallelDistanceCalc
        >>> DistanceCalculator.debug = False
        >>> segment_list = generate_test_segments()
        >>> # test both implementations: using parallel dissimilarity calculation and one single process.
        >>> for use_parallel in [False, True]:
        ...     parallelDistanceCalc = use_parallel
        ...     distance_calc = DistanceCalculator(segment_list)
        ...     center = [1,3,7,9]  # "mean"
        ...     mean_template = Template(center, segment_list)
        ...     distances_to_center = mean_template.distances_to_mixed_length(distance_calc)
        ...     print("Dissimilarity to Segment 0:", cdist([center], [segment_list[0].values], "canberra")[0,0]/len(center))
        ...     print("     ... from the function:", distances_to_center[0][0])
        ...     print("Matches:",
        ...         round(cdist([center], [segment_list[0].values], "canberra")[0,0]/len(center), 2) == round(distances_to_center[0][0], 2)
        ...         )
        ...     print("Dissimilarities and offsets for a mean center:")
        ...     print(tabulate(distances_to_center))
        ...     center = segment_list[0]  # "medoid"
        ...     template = Template(center, segment_list)
        ...     print("Dissimilarities and offsets for a medoid center:")
        ...     print(tabulate(template.distances_to_mixed_length(distance_calc)))
        Calculated distances for 37 segment pairs in ... seconds.
        Dissimilarity to Segment 0: 0.24615384615384617
             ... from the function: 0.2461
        Matches: True
        Dissimilarities and offsets for a mean center:
        --------  --
        0.246...   0
        0.373...   0
        0.285...   0
        0.5...     1
        0.497...   0
        0.795...  -4
        0.682...   1
        1          0
        0.371...   0
        --------  --
        Dissimilarities and offsets for a medoid center:
        --------  --
        0          0
        0.214...   1
        0.301...   1
        0.440...   1
        0.397...   1
        0.794...  -4
        0.728...   2
        1          0
        0.125      0
        --------  --
        Calculated distances for 37 segment pairs in ... seconds.
        Dissimilarity to Segment 0: 0.24615384615384617
             ... from the function: 0.2461
        Matches: True
        Dissimilarities and offsets for a mean center:
        --------  --
        0.246...   0
        0.373...   0
        0.285...   0
        0.5...     1
        0.497...   0
        0.795...  -4
        0.682...   1
        1          0
        0.371...   0
        --------  --
        Dissimilarities and offsets for a medoid center:
        --------  --
        0          0
        0.214...   1
        0.301...   1
        0.440...   1
        0.397...   1
        0.794...  -4
        0.728...   2
        1          0
        0.125      0
        --------  --

        :param distance_calc: DistanceCalculator to look up precomputed distances and offsets
        :return: List of Tuples of distances and offsets: -n for center, +n for segment
        """
        if not (self.medoid and distance_calc):
            # Compute O(N) distances and offsets directly between the template center and each
            # base segment rather than building an O(N^2) all-pairs DistanceCalculator.
            if len(self.base_segments) == 0:
                return []
            base_analyzer = self.base_segments[0].analyzer
            domain = base_analyzer.domain
            center_vals = tuple(float(v) for v in self.values)
            center_len = len(center_vals)
            center_quick = (-1, center_len, center_vals)
            relief_factor = 0.33
            method = self._method

            cache_by_key: Dict[Tuple[int, Tuple[float, ...]], Tuple[numpy.float16, int]] = {}
            distances_and_offsets = []
            for idx, seg in enumerate(self.base_segments):
                seg_vals = tuple(float(v) for v in seg.values)
                seg_len = seg.length
                key = (seg_len, Template._canonical_feature_key(seg_vals))
                if key not in cache_by_key:
                    if seg_len == center_len:
                        raw_dist = DistanceCalculator.calc_distances(
                            [center_quick, (idx, seg_len, seg_vals)], method=method
                        )[0][2]
                        norm = norm_factor(method, center_len, domain)
                        cache_by_key[key] = (numpy.float16(raw_dist * norm), 0)
                    elif seg_len < center_len:
                        embedded = DistanceCalculator.embed_segment(
                            (idx, seg_len, seg_vals), center_quick, method
                        )
                        norm_inner = norm_factor(method, seg_len, domain)
                        ratio = (center_len - seg_len) / center_len
                        penalty = seg_len / center_len ** 2
                        emb_dist = embedded[2][2] * norm_inner
                        mixed = (
                            (1 - ratio) * emb_dist
                            + ratio
                            + ratio * penalty * (1 - emb_dist)
                            - relief_factor * ratio * (1 - emb_dist)
                        )
                        cache_by_key[key] = (numpy.float16(mixed), int(embedded[1]))
                    else:
                        embedded = DistanceCalculator.embed_segment(
                            center_quick, (idx, seg_len, seg_vals), method
                        )
                        norm_inner = norm_factor(method, center_len, domain)
                        ratio = (seg_len - center_len) / seg_len
                        penalty = center_len / seg_len ** 2
                        emb_dist = embedded[2][2] * norm_inner
                        mixed = (
                            (1 - ratio) * emb_dist
                            + ratio
                            + ratio * penalty * (1 - emb_dist)
                            - relief_factor * ratio * (1 - emb_dist)
                        )
                        cache_by_key[key] = (numpy.float16(mixed), -int(embedded[1]))
                distances_and_offsets.append(cache_by_key[key])
            return distances_and_offsets
        else:
            center = self.medoid

        # look up the distances between the base segments
        distances = distance_calc.distances_subset([center], self.base_segments)
        offsets = [0] * len(self.base_segments)
        medoid_index = distance_calc.segments_to_index([center])[0]
        global_indices = [distance_calc.segments_to_index([base_segment])[0] for base_segment in self.base_segments]
        # collect offsets
        # distance_calc.offsets[(short, long)] = off >= 0 means `short` starts at +off inside `long`.
        # Express every base segment's start relative to the medoid:
        # - medoid shorter than base_segment -> base_segment starts at -off relative to medoid
        # - base_segment shorter than medoid -> base_segment starts at +off relative to medoid
        for base_segment_idx, global_segment_idx in enumerate(global_indices):
            if (medoid_index, global_segment_idx) in distance_calc.offsets:
                offsets[base_segment_idx] = -distance_calc.offsets[(medoid_index, global_segment_idx)]
            if (global_segment_idx, medoid_index) in distance_calc.offsets:
                offsets[base_segment_idx] = distance_calc.offsets[(global_segment_idx, medoid_index)]
        distances_and_offsets = [(distances[0, idx], offsets[idx]) for idx in range(len(self.base_segments))]
        return distances_and_offsets


    def max_dist_to_medoid(self, distance_calc: DistanceCalculator = None):
        return max(self.distances_to_mixed_length(distance_calc))[0]


    def dist_to_nearest(self, segment: Union[MessageSegment, Sequence[MessageSegment]], distance_calc: DistanceCalculator = None):
        if isinstance(segment, Sequence):
            segments = segment
        else:
            segments = [segment]
        # noinspection PyArgumentList
        return distance_calc.distances_subset(segments, self.base_segments).min()

    @staticmethod
    def _canonical_feature_key(values: Iterable[Union[float, int]]) -> Tuple[Union[float, int], ...]:
        """
        Return a tuple of feature values where any NaN float/numpy.floating instance is normalized
        to the single math.nan singleton so tuple equality and dictionary hashing treat NaN positions
        as identical.
        """
        return tuple(
            math.nan if (isinstance(v, (float, numpy.floating)) and math.isnan(v)) else v
            for v in values
        )

    def __hash__(self):
        """
        :return: Hash-representation of the template based on the values of it.
            (Templates are considered equal if their values are equal!)
        """
        return hash(Template._canonical_feature_key(self.values))


    def to_color(self):
        """
        The colors are not collision resistant.

        :return: A fixed-length color-coded visual representation of this template,
            NOT representing the template value itself!
        """
        object_hash = hash(self)
        import nemere.visualization.bcolors as bcolors
        # Template
        return bcolors.colorize_str('{:02x}'.format(object_hash % 0xffff), object_hash % 0xff)

    def __repr__(self):
        if self.values is not None and isinstance(self.values, (list, tuple)) and len(self.values) > 3:
            display_values = str(self.values[:3])[:-1] + '...'
        else:
            display_values = str(self.values)

        return "Template {} bytes: {} | #base {}".format(self.length, display_values, len(self.base_segments))


class TypedTemplate(Template):
    """
    Template for the representation of a segment type.
    """

    def __init__(self, values: Union[Tuple[Union[float, int]], MessageSegment],
                 base_segments: Iterable[AbstractSegment],
                 method='canberra'):
        from nemere.inference.segments import TypedSegment
        from nemere.core.evaluationHelpers import unknown

        super().__init__(values, base_segments, method)
        field_types = {
            base_segment.fieldtype for base_segment in base_segments if isinstance(base_segment, TypedSegment)
        }
        field_type_count = len(field_types)
        if field_type_count == 1:
            self._fieldtype = field_types.pop()
        elif field_type_count > 1:
            self._fieldtype = "[mixed]"
        else:
            self._fieldtype = unknown

    @property
    def fieldtype(self) -> str:
        """
        :return: One of the types defined in ParsingConstants.TYPELOOKUP
        """
        return self._fieldtype

    @fieldtype.setter
    def fieldtype(self, value: str):
        """
        mark segment with its true type

        :param value: One of the types defined in ParsingConstants.TYPELOOKUP
        """
        self._fieldtype = value



class FieldTypeTemplate(TypedTemplate, FieldTypeMemento):
    """
    Template and Memento for collecting base segments representing a common field type.
    Also serves to commonly analyze the collective base segments, and thus, to determine characteristics of the
    field type. This way the class is the basis to verify a segment cluster's suitability as a type template in the
    first place.
    """

    def __init__(self, base_segments: Iterable[AbstractSegment], method='canberra'):
        """
        A new FieldTypeTemplate for the collection of base segments given.

        Per vector component, the mean, stdev, and the covariance matrix is calculated. Therefore the collection needs
        to be represented by a vector of one common vector space and thus a fixed number of dimensions.
        Thus for the calculation:
            * zero-only segments are ignored
            * nans are used for shorter segments at don't-care positions

        CAVEAT: components with a standard deviation of 0 receive a small deterministic diagonal variance (0.25 / 12.0,
                matching the variance of uniform [0, 0.5) scintillation) with zero off-diagonal covariance so that
                covariance inversion / decomposition does not collapse on constant positions while remaining
                completely deterministic and orthogonal to varying components.

        :param base_segments:
        :param method:
        """
        self.base_segments = list(base_segments)
        """:type List[AbstractSegment]"""
        self._base_offsets = dict()
        relevant_segments = [segment for segment in self.base_segments if set(segment.values) != {0}]
        segment_lengths = {segment.length for segment in relevant_segments}

        if len(segment_lengths) >= 1:
            # find the optimal shift/offset of each shorter segment to match the longest ones
            #   with shortest distance according to the method
            self._max_length = max(segment_lengths)
            # Better than the longest would be the most common length, but that would increase complexity a lot and
            #   we assume that for most use cases the longest segments will be the most frequent length.

            # tuples of indices, lengths, and values of the segments that all are the longest in the input
            max_length_segments = [
                (idx, segment.length, segment.values)
                for idx, segment in enumerate(relevant_segments, 1)
                if segment.length == self._max_length
            ]
            aligned_segments = list()
            for segment in relevant_segments:
                if segment.length == self._max_length:
                    # only-zero segments are irrelevant and max_length_segments are processed afterwards.
                    continue
                short_segment = (0, segment.length, tuple(segment.values))

                # embed_segment natively evaluates shifts in [0..max_offset] as well as +/-1 overlapping truncations
                embeddings = [
                    DistanceCalculator.embed_segment(short_segment, long_segment, method)
                    for long_segment in max_length_segments
                ]
                offsets = [int(embedding[1]) for embedding in embeddings]

                # count and select which of the offsets for segment is most common amongst max_length_segments when
                # using the dissimilarity as criterion for the best-match shift of the shorter segment within the set
                # of longest.
                offset_counts = Counter(offsets)
                self._base_offsets[segment] = offset_counts.most_common(1)[0][0]
                padded_vals = self.padded_values(segment)
                if debug:
                    from tabulate import tabulate
                    print(tabulate((max_length_segments[0][2], padded_vals)))
                aligned_segments.append(padded_vals)

            # for all max_length_segments that can be truncated by one byte and still have at least a length of 2:
            if len(max_length_segments) > 1 and self._max_length > 2:
                straight_distances = DistanceCalculator.calc_distances(max_length_segments, method=method)
                straight_dist_by_pair = {(entry[0], entry[1]): entry[2] for entry in straight_distances}
                if method == 'canberra':
                    trunc_penalty = 1.0
                elif method == 'euclidean':
                    trunc_penalty = 255.0
                elif method == 'sqeuclidean':
                    trunc_penalty = 255.0 ** 2
                elif method in ('cosine', 'correlation'):
                    trunc_penalty = 1.0 / self._max_length
                else:
                    trunc_penalty = 1.0

                # iterate the longest segments and determine if truncating by 1 byte at offset -1 (left)
                # or +1 (right) further reduces the dissimilarity against all other max_length_segments.
                for segment_idx, segment_length, segment_values in max_length_segments:

                    segment = relevant_segments[segment_idx - 1]
                    assert segment.values == segment_values, "Wrong segment selected during max_length_segments truncation."

                    other_max_segments = [
                        long_segment for long_segment in max_length_segments
                        if long_segment[0] != segment_idx
                    ]

                    def _eval_truncation(trunc_vals, expected_shift):
                        truncated_segment = (0, segment_length - 1, trunc_vals)
                        truncated_embeddings = [
                            DistanceCalculator.embed_segment(truncated_segment, long_segment, method)
                            for long_segment in other_max_segments
                        ]
                        truncated_vs_straight = [
                            (
                                embedding[2][2],
                                straight_dist_by_pair[
                                    (embedding[2][1], segment_idx)
                                    if (embedding[2][1], segment_idx) in straight_dist_by_pair
                                    else (segment_idx, embedding[2][1])
                                ],
                                embedding[2][1],
                                embedding[1],
                            )
                            for embedding in truncated_embeddings
                        ]
                        matches = (
                            all(td < sd - trunc_penalty for td, sd, _, _ in truncated_vs_straight)
                            and all(emb_shift == expected_shift for _, _, _, emb_shift in truncated_vs_straight)
                        )
                        total_dist = sum(td for td, _, _, _ in truncated_vs_straight)
                        return matches, total_dist, truncated_vs_straight, truncated_segment

                    left_matches, left_total, left_vs_straight, left_trunc = _eval_truncation(
                        tuple(segment_values[1:]), expected_shift=0
                    )
                    right_matches, right_total, right_vs_straight, right_trunc = _eval_truncation(
                        tuple(segment_values[:-1]), expected_shift=1
                    )

                    # DEBUG
                    if debug:
                        from tabulate import tabulate
                        for label, vs_straight, trunc_seg in (
                            (-1, left_vs_straight, left_trunc),
                            (1, right_vs_straight, right_trunc),
                        ):
                            for truncated_distance, straight_distance, long_idx, offset in vs_straight:
                                if truncated_distance < straight_distance - trunc_penalty:
                                    long_segment = next(
                                        max_len_segment for max_len_segment in max_length_segments
                                        if max_len_segment[0] == long_idx
                                    )
                                    if label == -1:
                                        comparison = [
                                            ["({})".format(segment_values[0])] + list(trunc_seg[2]),
                                            [""] + list(long_segment[2]),
                                        ]
                                    else:
                                        comparison = [
                                            [""] + list(trunc_seg[2]) + ["({})".format(segment_values[-1])],
                                            list(long_segment[2]) + [""],
                                        ]
                                    print("Offset", offset, "- truncated_distance", truncated_distance, "- straight_distance", straight_distance)
                                    print(tabulate(comparison))

                    if left_matches and (not right_matches or left_total <= right_total):
                        self._base_offsets[segment] = -1
                        padded_vals = self.padded_values(segment)
                        aligned_segments.append(padded_vals)
                    elif right_matches:
                        self._base_offsets[segment] = 1
                        padded_vals = self.padded_values(segment)
                        aligned_segments.append(padded_vals)
                    else:
                        aligned_segments.append(list(segment_values))

            else:
                aligned_segments.extend([list(segment_tuple[2]) for segment_tuple in max_length_segments])


            segment_values_array = numpy.array(aligned_segments)
        else:
            # handle situation when no base segment is relevant (all are zeros)
            self._mean = self._stdev = self._cov = None
            self._max_length = max({segment.length for segment in self.base_segments}) if len(self.base_segments) > 0 else 0
            for base_segment in self.base_segments:
                if base_segment.length == self._max_length:
                    self._mean = numpy.array(base_segment.values)
                    self._stdev = numpy.zeros(self._mean.shape)
                    self._cov = numpy.zeros((self._mean.shape[0], self._mean.shape[0]))
                    break
            if not (isinstance(self._mean, numpy.ndarray) and isinstance(self._stdev, numpy.ndarray)
                    and isinstance(self._cov, numpy.ndarray)):
                raise RuntimeError("This collection of base segments is not suited to generate a FieldTypeTemplate.")
            # noinspection PyTypeChecker
            super().__init__(self._mean, self.base_segments, method)
            return

        if segment_values_array.size == 0 or len(relevant_segments) == 0:
            raise RuntimeError("This collection of base segments is not suited to generate a FieldTypeTemplate.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            self._mean = numpy.nanmean(segment_values_array, 0)
            self._stdev = numpy.nanstd(segment_values_array, 0)

        if numpy.isnan(self._mean).any():
            self._mean = numpy.nan_to_num(self._mean, nan=0.0)
        if numpy.isnan(self._stdev).any():
            self._stdev = numpy.nan_to_num(self._stdev, nan=0.0)

        assert segment_values_array.shape == (len(relevant_segments), len(self._stdev))

        # pandas cov allows for nans, numpy not
        if segment_values_array.shape[0] > 1:
            values_df = DataFrame(segment_values_array.astype(float))
            self._cov = values_df.cov().to_numpy(copy=True)
            if numpy.isnan(self._cov).any():
                self._cov = numpy.nan_to_num(self._cov, nan=0.0)
            # For components with stdev == 0, assign deterministic analytical scintillation variance
            # Var(U(0, 0.5)) = 0.25 / 12.0 on the diagonal and zero off-diagonal covariances so constant
            # columns do not introduce random spurious correlations with variable columns.
            scintillation_var = 0.25 / 12.0
            for component_idx, component_stdev in enumerate(self._stdev):
                if component_stdev == 0:
                    self._cov[component_idx, :] = 0.0
                    self._cov[:, component_idx] = 0.0
                    self._cov[component_idx, component_idx] = scintillation_var
        else:
            # handle cases that result in a runtime warning of numpy,
            # since a single sequence of values cannot yield a cov.
            self._cov = numpy.empty((segment_values_array.shape[1], segment_values_array.shape[1]))
            self._cov[:] = numpy.nan
        self._picov = None  # fill on demand

        assert len(self._mean) == len(self._stdev) == len(self._cov.diagonal())
        super().__init__(self._mean, self.base_segments, method)


    def padded_values(self, segment: AbstractSegment = None):
        """
        :param segment: The base segment to get the padded values for,
            or None to return an array of all padded values of this Template
        :return: The values of the given base segment padded with nans to the length of the
            longest segment represented by this template.
        """
        if segment is None:
            return numpy.array([self.padded_values(base_segment) for base_segment in self.base_segments])

        shift = self._base_offsets[segment] if segment in self._base_offsets else 0
        # overlapping offset from -1 (left overhang) or past end (right overhang)
        left_trim = max(0, -shift)
        right_trim = max(0, shift + segment.length - self._max_length)
        segment_values = list(segment.values)[left_trim:segment.length - right_trim]
        left_pad = max(0, shift)
        right_pad = max(0, self._max_length - shift - segment.length)
        padded = [numpy.nan] * left_pad + segment_values + [numpy.nan] * right_pad
        return padded

    @property
    def base_offset_counts(self):
        """
        :return: The amounts of relative offset values.
        """
        return Counter([offset for offset in self._base_offsets.values()])

    def padded_position(self, segment: MessageSegment):
        """
        Only works with MessageSegments, i.e. Templates need to be resolved into their base segments
        when creating the FieldTypeTemplate.

        :return: The absolute positions (analog to offset and next_offset) of the padded values for the given segment.
            The values may be before the message start or after the message end!
        """
        offset = segment.offset - self._base_offsets.get(segment, 0)
        next_offset = offset + self._max_length
        return offset, next_offset

    @property
    def max_len(self):
        return self._max_length


class FieldTypeContext(FieldTypeTemplate):

    def __init__(self, base_segments: Iterable[MessageSegment], method='canberra'):
        """
        FieldTypeTemplate-subclass which, instead of a nan-padded offset alignment,
        fills shorter segments with the values of the message at the respective position.

        :param base_segments: Requires a List of MessageSegment not AbstractSegment!
            Templates must therefore be resolved beforehand!
        :param method: see :py:class:`FieldTypeTemplate`
        """
        super().__init__(base_segments, method)

    def padded_values(self, segment: MessageSegment = None):
        """
        :param segment: The base segment to get the padded values for,
            or None to return an array of all padded values of this Template
        :return: The values of the given base segment padded with values of the original message to the length of the
            longest segment represented by this template. If a padding would exceed the message data, pad with nans
        """
        if segment is None:
            # noinspection PyTypeChecker
            return numpy.array([self.padded_values(base_segment) for base_segment in self.base_segments])

        shift = self._base_offsets[segment] if segment in self._base_offsets else 0
        padded_offset = segment.offset - shift
        # if padding reaches before the start of the message
        if padded_offset < 0:
            prefix_padding = [numpy.nan] * -padded_offset
        else:
            prefix_padding = []
        padded_next = padded_offset + self._max_length
        # if padding reaches after the end of the message
        if padded_next > len(segment.analyzer.values):
            suffix_padding = [numpy.nan] * (padded_next - len(segment.analyzer.values))
        else:
            suffix_padding = []
        values = (
            prefix_padding
            + segment.analyzer.values[max(0, padded_offset):min(len(segment.analyzer.values), padded_next)]
            + suffix_padding
        )

        assert len(values) == self._max_length, "value padding failed"
        # overlapping offset from -1 (left overhang) or past end (right overhang)
        left_trim = max(0, -shift)
        right_trim = max(0, shift + segment.length - self._max_length)
        val_start = max(0, shift)
        val_end = min(self._max_length, shift + segment.length)
        assert tuple(values[val_start:val_end]) == segment.values[left_trim:segment.length - right_trim], (
            "value padding failed (shift={})".format(shift)
        )
        return values

    def base_offset(self, segment: MessageSegment):
        """The offset of the given segment from the relative base offset of all the base_segments in this object."""
        return self._base_offsets[segment] if segment in self._base_offsets else 0


class TemplateGenerator(object):
    """
    Generate templates for a list of segments according to their distance.
    """

    def __init__(self, distance_calc: DistanceCalculator, clusterer: 'AbstractClusterer'):
        """
        Find similar segments, group them, and return a template for each group.

        :param distance_calc: Segment distances to base the templates on.
        """
        self._distance_calc = distance_calc
        self._clusterer = clusterer

    @property
    def distance_calculator(self):
        return self._distance_calc

    @property
    def clusterer(self):
        return self._clusterer

    @staticmethod
    def generate_templates_for_clusters(
        distance_calc: DistanceCalculator, segment_clusters: Iterable[List[MessageSegment]], medoid=True
    ) -> List[Template]:
        """
        Find templates representing the message segments in the input clusters.

        :param distance_calc: Distance calculator to generate templates with
        :param medoid: Use medoid as template (supports mixed-length clusters) if true (default),
            use mean of segment values if false (supports only single-length clusters)
        :param segment_clusters: list of input clusters
        :return: list of templates for input clusters
        """
        templates = list()
        for cluster in segment_clusters:
            if not medoid:
                segment_values = numpy.array([segment.values for segment in cluster])
                center = numpy.mean(segment_values, 0)
            else:
                center = distance_calc.find_medoid(cluster)
            templates.append(Template(center, cluster))
        return templates


    def generate_templates(self) -> List[Template]:
        # noinspection PyUnresolvedReferences
        """
        Generate templates for all clusters. Triggers a new clustering run.

        >>> from pprint import pprint
        >>> from nemere.core.message import RawMessage
        >>> from nemere.core.loader import BaseLoader
        >>> from nemere.inference.analyzers import Value
        >>>
        >>> bytedata = [
        ...     bytes([1, 2, 3, 4]),
        ...     bytes([   2, 3, 4]),
        ...     bytes([   1, 3, 4]),
        ...     bytes([   2, 4   ]),
        ...     bytes([   2, 3   ]),
        ...     bytes([20, 30, 37, 50, 69, 2, 30]),
        ...     bytes([        37,  5, 69       ]),
        ...     bytes([70, 2, 3, 4]),
        ...     bytes([3, 2, 3, 4])
        ...     ]
        >>> messages  = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(message) for message in messages]
        >>> segments  = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> specimens = BaseLoader(messages)
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments, thresholdFunction=DistanceCalculator.neutral_threshold, thresholdArgs=None)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> clusterer = DBSCANsegmentClusterer(distance_calc, eps=1.0, min_samples=3)
        >>> template_generator = TemplateGenerator(distance_calc, clusterer)
        >>> templates = template_generator.generate_templates()
        DBSCAN epsilon: 1.000, minpts: 3
        >>> pprint([t.base_segments for t in templates])
        [[MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...,
          MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4),
          MessageSegment 3 bytes at (0, 3): 010304 | values: (1, 3, 4),
          MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4),
          MessageSegment 2 bytes at (0, 2): 0203 | values: (2, 3),
          MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...,
          MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69),
          MessageSegment 4 bytes at (0, 4): 46020304 | values: (70, 2, 3...,
          MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...]]
        >>> pprint(clusterer.get_clusters())
        {np.int64(0): [MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...,
               MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4),
               MessageSegment 3 bytes at (0, 3): 010304 | values: (1, 3, 4),
               MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4),
               MessageSegment 2 bytes at (0, 2): 0203 | values: (2, 3),
               MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...,
               MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69),
               MessageSegment 4 bytes at (0, 4): 46020304 | values: (70, 2, 3...,
               MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...]}

        :return: A list of Templates for all clusters.
        """
        # retrieve all clusters and omit noise for template generation.
        all_clusters = [cluster for label, cluster in self._clusterer.get_clusters().items() if label > -1]
        return TemplateGenerator.generate_templates_for_clusters(self._distance_calc, all_clusters)








# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # # # Clusterer classes # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

class AbstractClusterer(ABC):
    """
    Wrapper for any clustering implementation to select and adapt the autoconfiguration of the parameters.
    """
    def __init__(self, distance_calc: DistanceCalculator, segments: Sequence[MessageSegment] = None):
        """

        :param distance_calc:
        :param segments: subset of segments from distance_calc to cluster, use all segments in distance_calc if None
        """
        self._distance_calc = distance_calc  # type: DistanceCalculator
        if segments is None:
            self._distances = distance_calc.distance_matrix
            self._segments = distance_calc.segments
        else:
            self._segments = segments
            self._distances = self._distance_calc.distances_subset(segments)

    @property
    def segments(self):
        return self._segments

    @property
    def distance_calculator(self):
        return self._distance_calc

    def cluster_similar_segments(self, filter_noise=True) -> List[List[MessageSegment]]:
        """
        Find suitable discrimination between dissimilar segments.

        Works on representatives for segments of identical features.

        :param filter_noise: if False, the first element in the returned list of clusters
            always is the (possibly empty) noise.
        :return: clusters of similar segments
        """
        clusters = self.get_clusters()
        if filter_noise and -1 in clusters: # omit noise
            del clusters[-1]
        cluster_list = [clusters[label] for label in sorted(clusters.keys())]
        return cluster_list

    def get_clusters(self) -> Dict[int, List[MessageSegment]]:
        """
        Do the initialization of the clusterer and perform the clustering of the list of segments contained in the
        distance calculator.

        Works on representatives for segments of identical features.

        :return: A dict of labels to lists of segments with that label.
        """
        try:
            labels = self.get_cluster_labels()
        except ValueError as error:
            logger.error("Clustering failed for %d segments: %s", len(self._segments), error)
            print(self._segments)
            raise error
        assert isinstance(labels, numpy.ndarray)
        unique_labels = set(labels)

        segment_clusters = dict()
        for label in unique_labels:
            class_member_mask = (labels == label)
            segment_clusters[label] = [segment for segment in itertools.compress(self._segments, class_member_mask)]
        return segment_clusters

    @abstractmethod
    def get_cluster_labels(self) -> numpy.ndarray:
        """
        Cluster the entries in the similarities parameter
        and return the resulting labels.

        :return: (numbered) cluster labels for each segment in the order given in the (symmetric) distance matrix
        """
        raise NotImplementedError("This method needs to be implemented using a cluster algorithm.")

    def lowertriangle(self):
        """
        Distances is a symmetric matrix, and we often only need one triangle:
        :return: the lower triangle of the matrix, all other elements of the matrix are set to nan
        """
        dist = numpy.full(self._distances.shape, numpy.nan, dtype=self._distances.dtype)
        tril_i, tril_j = numpy.tril_indices(self._distances.shape[0])
        dist[tril_i, tril_j] = self._distances[tril_i, tril_j]
        return dist

    def _nearest_per_neighbor(self) -> List[Tuple[int, float]]:
        # noinspection PyUnresolvedReferences,PyProtectedMember
        """
        see also DistanceCalculator.neighbors()
        In comparison to the general implementation in DistanceCalculator, this one does not return a sorted list,
        but just the closest neighbor and its index for all segments.

        numpy.array([[0.0, 0.5, 0.8],[0.1, 0.0, 0.9],[0.7,0.3,0.0]]

        This test uses a non-symmetric matrix to detect bugs if any. This is NOT a use case example!
        >>> from pprint import pprint
        >>> from nemere.core.message import RawMessage
        >>> from nemere.core.loader import BaseLoader
        >>> from nemere.inference.analyzers import Value
        >>>
        >>> bytedata = [
        ...     bytes([1, 2, 3, 4]),
        ...     bytes([1, 2      ]),
        ...     bytes([3, 2, 3, 4])
        ...     ]
        >>> messages  = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(message) for message in messages]
        >>> segments  = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> specimens = BaseLoader(messages)
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 4 segment pairs in ... seconds.
        >>> clusterer = DBSCANsegmentClusterer(distance_calc, eps=1, min_samples=2)
        >>> print(clusterer._distances)
        [[0.     0.3975 0.125 ]
         [0.3975 0.     0.5483]
         [0.125  0.5483 0.    ]]
        >>> clusterer._nearest_per_neighbor()
        [(2, np.float16(0.125)), (0, np.float16(0.3975)), (0, np.float16(0.125))]

        :return: a list of the nearest neighbors of each segment in this clusterer object, omitting self identity.
        The position in the list is the index of the segment in the distance matrix.
        The result is a list of tuples with
            * the index of the neighbor (from the distance matrix) and
            * the distance to this neighbor
        """
        nearest_neighbors = list()
        for segment_idx in range(self._distances.shape[0]):
            # mask self identity by "None"-value
            mask = list(range(segment_idx)) + [None] + list(range(segment_idx + 1, self._distances.shape[0]))
            candidate_distances = self._distances[segment_idx]
            min_neighbor_idx = mask[0]
            for neighbor_idx in mask[1:]:
                if neighbor_idx is not None and (
                    min_neighbor_idx is None or candidate_distances[neighbor_idx] < candidate_distances[min_neighbor_idx]
                ):
                    min_neighbor_idx = neighbor_idx
            min_neighbor_dist = candidate_distances[min_neighbor_idx]
            nearest_neighbors.append((min_neighbor_idx, min_neighbor_dist))
        return nearest_neighbors


    def steepest_slope(self):
        from math import log

        log_segment_count = round(log(self._distances.shape[0]))

        # simple and (too) generic heuristic: MinPts ≈ ln(n)
        minpts = log_segment_count

        # find the first increase, in the mean of the first 2*log_segment_count nearest neighbor distances for all ks,
        # which is larger than the mean of those increases
        # Inspired by Fatma Ozge Ozkok, Mete Celik: "A New Approach to Determine Eps Parameter of DBSCAN Algorithm"
        neighbors_per_segment = [self._distance_calc.neighbors(segment) for segment in self._distance_calc.segments]
        # iterate all the k-th neighbors up to 2 * log(#neighbors)
        kth_neighbor_means = list()
        for k in range(0, len(neighbors_per_segment) - 1):
            nonzero_kth_distances = [
                segment_neighbors[k][1]
                for segment_neighbors in neighbors_per_segment
                if segment_neighbors[k][1] > 0
            ][:2 * log_segment_count]
            if len(nonzero_kth_distances) > 0:
                kth_neighbor_means.append(numpy.mean(nonzero_kth_distances))
            else:
                kth_neighbor_means.append(numpy.nan)

        # enumerate the means of deltas starting from an offset of log(#neighbors)
        mean_distance_deltas = numpy.ediff1d(kth_neighbor_means)
        delta_threshold = mean_distance_deltas.mean()
        for k, delta in enumerate(mean_distance_deltas[log_segment_count:], log_segment_count):
            if delta > delta_threshold:
                minpts = k + 1
                break

        steepest_slope_k = minpts
        # add standard deviation to mean-threshold for eps (see authors above)
        delta_threshold = mean_distance_deltas.mean() + 2 * mean_distance_deltas.std()
        for k, delta in enumerate(mean_distance_deltas[minpts - 1:], minpts - 1):
            if delta > delta_threshold:
                steepest_slope_k = k + 1
                break

        return minpts, steepest_slope_k

    @abstractmethod
    def __repr__(self):
        raise NotImplementedError("This method needs to be implemented giving the configuration of this clusterer.")



class HDBSCANsegmentClusterer(AbstractClusterer):
    """
    Hierarchical Density-Based Spatial Clustering of Applications with Noise

    https://github.com/scikit-learn-contrib/hdbscan
    """

    def __init__(self, distance_calc: DistanceCalculator, segments: Sequence[MessageSegment] = None, **kwargs):
        """

        :param distance_calc:
        :param kwargs: e. g. epsilon: The DBSCAN epsilon value, if it should be fixed.
            If not given (None), it is autoconfigured.
        """
        super().__init__(distance_calc, segments)

        if len(kwargs) == 0:
            self.min_cluster_size = self.steepest_slope()[0]
        elif 'min_cluster_size' in kwargs:
            self.min_cluster_size = kwargs['min_cluster_size']
        else:
            raise ValueError("Parameters for HDBSCAN without autoconfiguration missing. "
                             "Requires min_cluster_size.")
        self.min_samples = round(math.sqrt(len(distance_calc.segments)))

    def get_cluster_labels(self) -> numpy.ndarray:
        """
        Cluster the entries in the similarities parameter by DBSCAN
        and return the resulting labels.

        :return: (numbered) cluster labels for each segment in the order given in the (symmetric) distance matrix
        """
        from hdbscan import HDBSCAN

        if numpy.count_nonzero(self._distances) == 0:  # the distance matrix contains only identical segments
            return numpy.zeros_like(self._distances[0], int)

        hdbscan_model = HDBSCAN(metric='precomputed', allow_single_cluster=True, cluster_selection_method='leaf',
                         min_cluster_size=self.min_cluster_size,
                         min_samples=self.min_samples
                         )
        print("HDBSCAN min cluster size:", self.min_cluster_size, "min samples:", self.min_samples)
        hdbscan_model.fit(self._distances.astype(float))
        return hdbscan_model.labels_

    def __repr__(self):
        return 'HDBSCAN mcs {} ms {}'.format(self.min_cluster_size, self.min_samples)


class OPTICSsegmentClusterer(AbstractClusterer):
    """
    Ordering Points To Identify the Clustering Structure

    https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html#sklearn.cluster.OPTICS
    """

    def __init__(self, distance_calc: DistanceCalculator, segments: Sequence[MessageSegment] = None, **kwargs):
        """

        :param distance_calc:
        :param kwargs: e. g. epsilon: The DBSCAN epsilon value, if it should be fixed.
            If not given (None), it is autoconfigured.
        """
        super().__init__(distance_calc, segments)

        self.min_samples = round(math.sqrt(len(distance_calc.segments)))
        self.max_eps = .4
        if 'min_samples' in kwargs:
            self.min_samples = kwargs['min_samples']
        if 'max_eps' in kwargs:
            self.max_eps = kwargs['max_eps']

    def get_cluster_labels(self) -> numpy.ndarray:
        """
        Cluster the entries in the similarities parameter by OPTICS
        and return the resulting labels.

        :return: (numbered) cluster labels for each segment in the order given in the (symmetric) distance matrix
        """
        if numpy.count_nonzero(self._distances) == 0:  # the distance matrix contains only identical segments
            return numpy.zeros_like(self._distances[0], int)

        optics = OPTICS(metric='precomputed', min_samples=self.min_samples, max_eps=self.max_eps)
        print("OPTICS min samples:", self.min_samples, "max eps:", self.max_eps)
        optics.fit(self._distances)
        return optics.labels_

    def __repr__(self):
        return 'OPTICS ms {} maxeps {}'.format(self.min_samples, self.max_eps)


class DBSCANsegmentClusterer(AbstractClusterer):
    """
    Wrapper for DBSCAN from the sklearn.cluster module including autoconfiguration of the parameters.
    """

    def __init__(self, distance_calc: DistanceCalculator, segments: Sequence[MessageSegment] = None,
                 interp_method="spline", **kwargs):
        """
        :param distance_calc:
        :param segments: subset of segments from distance_calc to cluster, use all segments in distance_calc if None
        :param kwargs: e. g. epsilon: The DBSCAN epsilon value, if it should be fixed.
            If not given (None), it is autoconfigured.
            For autoconfiguration with Kneedle applied to the ECDF of dissimilarities,
            S is Kneedle's sensitivity parameter with a default of 0.8.
        """
        super().__init__(distance_calc, segments)

        self._cluster_label_cache = None
        self.kneelocator = None  # type: Union[None, KneeLocator]
        self.report_folder = kwargs.pop("report_folder", reportFolder)

        self.S = kwargs["S"] if "S" in kwargs else 0.8
        self.k = kwargs["k"] if "k" in kwargs else 0
        if len(kwargs) == 0 or "S" in kwargs or "k" in kwargs:
            self.min_samples, self.eps = self._autoconfigure(interp_method=interp_method)
        else:  # eps and min_samples given, preventing autoconfiguration
            if not 'eps' in kwargs or not 'min_samples' in kwargs:
                raise ValueError("Parameters for DBSCAN without autoconfiguration missing. "
                                 "Requires eps and min_samples.")
            self.min_samples, self.eps = kwargs['min_samples'], kwargs['eps']

    _SPARSE_RADIUS_MIN_N = 2048
    _SPARSE_RADIUS_CHUNK_SIZE = 512
    _SPARSE_RADIUS_MAX_DENSITY = 0.4

    @staticmethod
    def _build_dbscan_input(
        distances: numpy.ndarray,
        eps: float,
        *,
        sparse_min_n: int = _SPARSE_RADIUS_MIN_N,
        chunk_size: int = _SPARSE_RADIUS_CHUNK_SIZE,
        max_density: float = _SPARSE_RADIUS_MAX_DENSITY,
    ):
        """
        Validate ``distances`` for negative values and convert large precomputed
        matrices into a sorted sparse CSR radius graph (entries ``<= eps``,
        including explicit zeros) so scikit-learn ``DBSCAN(metric='precomputed')``
        avoids upcasting ``float16`` to dense ``float64`` (4x RAM) and dense
        ``O(n^2)`` neighbor allocations.

        Falls back to dense ``float32`` (or ``float64`` if already ``float64``)
        for small matrices or when the radius graph density exceeds ``max_density``.
        """
        from scipy.sparse import csr_matrix
        from sklearn.neighbors import sort_graph_by_row_values

        if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
            raise ValueError(f"Expected square 2D distance matrix, got shape {distances.shape}.")

        n = distances.shape[0]
        target_dtype = numpy.float64 if distances.dtype == numpy.float64 else numpy.float32
        eps_val = float(eps)

        def _raise_negative_diagnostics() -> None:
            neg_count = 0
            min_val = numpy.inf
            min_r, min_c = -1, -1
            for s in range(0, n, chunk_size):
                e = min(n, s + chunk_size)
                ch = numpy.asarray(distances[s:e], dtype=target_dtype)
                neg = ch < 0
                c_neg = int(numpy.count_nonzero(neg))
                if c_neg:
                    neg_count += c_neg
                    local_idx = int(numpy.argmin(ch))
                    r_off, c_off = divmod(local_idx, n)
                    val = float(ch[r_off, c_off])
                    if val < min_val:
                        min_val = val
                        min_r, min_c = s + r_off, c_off
            msg = (
                f"Negative values in distance matrix passed to DBSCAN "
                f"(shape={distances.shape}, dtype={distances.dtype}, "
                f"count_neg={neg_count}, min={min_val} at ({min_r}, {min_c}))."
            )
            logger.error(msg)
            raise ValueError(msg)

        if n < sparse_min_n:
            dense = numpy.asarray(distances, dtype=target_dtype)
            if dense.size > 0 and bool(numpy.any(dense < 0)):
                _raise_negative_diagnostics()
            return dense

        max_nnz = int(max_density * n * n)
        indptr = numpy.empty(n + 1, dtype=numpy.int64)
        indptr[0] = 0
        idx_chunks = []
        data_chunks = []
        total_nnz = 0
        too_dense = False

        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            chunk = numpy.asarray(distances[start:end], dtype=target_dtype)
            if chunk.size > 0 and bool(numpy.any(chunk < 0)):
                _raise_negative_diagnostics()
            if too_dense:
                continue
            mask = chunk <= eps_val
            row_counts = numpy.count_nonzero(mask, axis=1)
            chunk_nnz = int(row_counts.sum())
            if total_nnz + chunk_nnz > max_nnz:
                too_dense = True
                idx_chunks.clear()
                data_chunks.clear()
                continue
            numpy.cumsum(row_counts, out=indptr[start + 1 : end + 1])
            indptr[start + 1 : end + 1] += total_nnz
            total_nnz += chunk_nnz
            r, c = numpy.nonzero(mask)
            idx_chunks.append(c.astype(numpy.int32, copy=False))
            data_chunks.append(chunk[r, c])

        if too_dense:
            return numpy.asarray(distances, dtype=target_dtype)

        indices = numpy.concatenate(idx_chunks) if idx_chunks else numpy.empty(0, dtype=numpy.int32)
        data = numpy.concatenate(data_chunks) if data_chunks else numpy.empty(0, dtype=target_dtype)
        # Keep explicit zero entries (diagonal and identical off-diagonal pairs) intact.
        graph = csr_matrix((data, indices, indptr), shape=(n, n), dtype=target_dtype, copy=False)
        return sort_graph_by_row_values(graph, copy=False, warn_when_not_sorted=False)

    def get_cluster_labels(self, no_cache=False) -> numpy.ndarray:
        """
        Cluster the entries in the similarities parameter by DBSCAN
        and return the resulting labels.

        :return: (numbered) cluster labels for each segment in the order given in the (symmetric) distance matrix
        """
        if self._cluster_label_cache is not None and no_cache == False:
            return self._cluster_label_cache

        import sklearn.cluster

        if numpy.count_nonzero(self._distances) == 0:  # the distance matrix contains only identical segments
            return numpy.zeros_like(self._distances[0], int)

        dbscan = sklearn.cluster.DBSCAN(eps=self.eps, min_samples=self.min_samples, metric='precomputed')
        print("DBSCAN epsilon: {:0.3f}, minpts: {}".format(self.eps, int(self.min_samples)))
        dbscan_input = self._build_dbscan_input(self._distances, self.eps)
        dbscan.fit(dbscan_input)
        self._cluster_label_cache = dbscan.labels_
        return dbscan.labels_

    def __repr__(self):
        return 'DBSCAN eps {:0.3f} mpt {:0.0f}'.format(self.eps, self.min_samples) \
            if self.eps and self.min_samples \
            else 'DBSCAN unconfigured (need to set epsilon and min_samples)'

    def _autoconfigure(self, **kwargs):
        """
        Auto configure the clustering parameters epsilon and minPts regarding the input data

        :return: min_samples, epsilon
        """
        return self._autoconfigure_ecdf_kneedle(**kwargs)

    def _autoconfigure_mpc(self):
        """
        Auto configure the clustering parameters epsilon and minPts regarding the input data
        Maximum Positive Curvature

        :return: min_samples, epsilon
        """
        from nemere.core.baseAlgorithms import autoconfigure_dbscan
        neighbors = [self.distance_calculator.neighbors(segment) for segment in self.distance_calculator.segments]
        epsilon, min_samples, k = autoconfigure_dbscan(neighbors)
        print("eps {:0.3f} autoconfigured (MPC) from k {}".format(epsilon, k))
        return min_samples, epsilon

    def _maximum_positive_curvature(self):
        """
        Use implementation of utils.baseAlgorithms to determine the maximum positive curvature
        :return: k, min_samples
        """
        from nemere.core.baseAlgorithms import autoconfigure_dbscan
        _epsilon, min_samples, k = autoconfigure_dbscan(
            [self.distance_calculator.neighbors(segment) for segment in self.distance_calculator.segments])
        return k, min_samples

    def _autoconfigure_kneedle(self):
        """
        Auto configure the clustering parameters epsilon and minPts regarding the input data

        knee is too far right/value too small to be useful:
            the clusters are small/zero size and few, perhaps density function too uneven in this use case?
        So we added a margin. Here selecting
            low factors resulted in only few small clusters. The density function seems too uneven for DBSCAN/Kneedle.

        :return: minpts, epsilon
        """
        k, min_samples = self._maximum_positive_curvature()
        print("KneeLocator: dists of", self._distances.shape[0], "neighbors, k", k, "min_samples", min_samples)

        # get k-nearest-neighbor distances:
        neighbor_distances = self._knearestdistance(k)

        # knee by Kneedle algorithm: https://ieeexplore.ieee.org/document/5961514
        knee_locator = KneeLocator(range(len(neighbor_distances)), neighbor_distances, curve='convex', direction='increasing')
        knee_x = knee_locator.knee

        if isinstance(knee_x, int):
            epsilon = neighbor_distances[knee_x]
        else:
            print("Warning: Kneedle could not find a knee in {}-nearest distribution.".format(min_samples))
            epsilon = 0.0

        if not epsilon > 0.0:  # fallback if epsilon becomes zero
            tril_i, tril_j = numpy.tril_indices(self._distances.shape[0], k=-1)
            tril_vals = self._distances[tril_i, tril_j]
            if tril_vals.size > 0:
                epsilon = float(numpy.mean(tril_vals) + numpy.std(tril_vals))
            else:
                epsilon = 0.0

        return min_samples, epsilon

    kneey_threshold = 0.1
    spline_smooth = 0.03

    def _autoconfigure_ecdf_kneedle(self, interp_method="spline", recurse=True, trim=None):
        """

        >>> from kneed import KneeLocator
        >>> from scipy import interpolate
        >>> from itertools import chain
        >>> from tabulate import tabulate
        >>> import matplotlib.pyplot as plt
        >>>
        >>> from nemere.core.loader import SpecimenLoader
        >>> from nemere.inference.segmentHandler import bc_delta_gauss_message_segmentation
        >>> from nemere.core.baseAlgorithms import ecdf
        >>> from nemere.inference.templates import DistanceCalculator, DBSCANsegmentClusterer
        >>> from nemere.inference.analyzers import MessageAnalyzer, Value
        >>>
        >>> specimens = SpecimenLoader("data/deduped-orig/ntp_SMIA-20111010_deduped-100.pcap", 4)
        >>> segments_per_msg = MessageAnalyzer.convert_analyzers(bc_delta_gauss_message_segmentation(specimens, 1.2), Value)
        Segmentation by inflections of sigma-1.2-gauss-filtered bit-variance.
        >>> segments = list(chain.from_iterable(segments_per_msg))
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 448879 segment pairs in ... seconds.
        >>> clusterer = DBSCANsegmentClusterer(distance_calc, segments, S=24)
        DBSCANsegmentClusterer: eps 0.220 autoconfigured (Kneedle on ECDF with S 24) from k 3
        >>> print(clusterer.k)
        3
        >>> knee_locators = list()
        >>> for k in range(1,10):
        ...     neighbor_distances = clusterer._knearestdistance(k, True)
        ...     knn_ecdf = ecdf(neighbor_distances, True)
        ...     tck = interpolate.splrep(knn_ecdf[0], knn_ecdf[1], s=DBSCANsegmentClusterer.spline_smooth)
        ...     smoothed_ecdf_y = interpolate.splev(knn_ecdf[0], tck, der=0)
        ...     knee_locator = KneeLocator(knn_ecdf[0], smoothed_ecdf_y, S=clusterer.S, curve='concave', direction='increasing')
        ...     knee_locators.append(knee_locator)
        >>>     plt.plot(knn_ecdf[0], knn_ecdf[1], label=f"k = {k}")  # doctest: +SKIP
        >>>     plt.plot(knn_ecdf[0], smoothed_ecdf_y, label=f"k = {k} (smoothed)")  # doctest: +SKIP
        >>> knee_list = [(k, locator.all_knees) for k, locator in enumerate(knee_locators, 1)]
        >>> print(tabulate(knee_list))
        -  ---------------------------------
        1  {np.float64(0.18198265219634432)}
        2  {np.float64(0.19153717376373627)}
        3  {np.float64(0.22014531333645612)}
        4  {np.float64(0.237042781964657)}
        5  {np.float64(0.24426345351319875)}
        6  {np.float64(0.25393409495926683)}
        7  {np.float64(0.26533742331288346)}
        8  {np.float64(0.26987195740365116)}
        9  {np.float64(0.272273061748497)}
        -  ---------------------------------
        >>> plt.legend()  # doctest: +SKIP
        >>> plt.show()  # doctest: +SKIP


        :return: min samples and epsilon
        """
        from math import log
        import kneed
        from kneed import KneeLocator

        if len(self.segments) < 4:
            raise ClusterAutoconfException(f"No knee could be found: too few elements in input ({len(self.segments)}).")

        # only unique!
        min_samples = round(log(len(self.segments)))

        if self.k <= 0:
            self.k = self._select_k(min_samples)

        # only unique
        neighbor_distances = self._knearestdistance(self.k, True)
        knn_ecdf = ecdf(neighbor_distances, True)
        if isinstance(trim, float):
            full_cdf_len = len(knn_ecdf)
            trim_index = sum(knn_ecdf[0] < trim)
            knn_ecdf = (knn_ecdf[0][:trim_index], knn_ecdf[1][:trim_index])
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if kneed.__version__ < '0.7.0' or interp_method == 'polynomial':
                    knee_locator = KneeLocator(knn_ecdf[0], knn_ecdf[1], S=self.S, curve='concave', direction='increasing',
                                        interp_method='polynomial')  # polynomial prevents errors at the fringes
                                                                     # interp1d does not smooth fringes sufficiently
                else:
                    # somewhere between version 0.4.2 and 0.7 of the kneedle implementation, the behaviour at fringes
                    # changed significantly. polynomial_degree=5 does help but still the resulting knee is a little higher.
                    if isinstance(trim, float):
                        smooth = type(self).spline_smooth * trim_index / full_cdf_len
                    else:
                        smooth = type(self).spline_smooth
                    try:
                        tck = interpolate.splrep(knn_ecdf[0], knn_ecdf[1], s=smooth)
                        smoothed_ecdf_y = interpolate.splev(knn_ecdf[0], tck, der=0)
                        knee_locator = KneeLocator(
                            knn_ecdf[0], smoothed_ecdf_y, S=self.S, curve='concave', direction='increasing'
                        )
                    except TypeError:
                        # should be dealt with by the exception on less than 4 segments,
                        #   but just to be sure this fails controlled
                        raise ClusterAutoconfException(
                            f"No knee could be found: too few elements in input ({len(self.segments)}).")
                    # handle false knees at the left fringe due to interpolation
                    if knee_locator.all_knees_y and max(knee_locator.all_knees_y) < type(self).kneey_threshold:
                        if len(knee_locator.minima_indices) < 2 or len(knee_locator.maxima_indices) < 1:
                            raise ClusterAutoconfException("No knee could be found: left fringe error")
                        # start new kneedle from the middle between second to last minimum and last maximum on
                        trim_start_idx = knee_locator.maxima_indices[-1] - knee_locator.minima_indices[-2]
                        trimmed_x = knn_ecdf[0][trim_start_idx:]
                        trimmed_y = smoothed_ecdf_y[trim_start_idx:]
                        knee_locator = KneeLocator(trimmed_x, trimmed_y, S=self.S, curve='concave', direction='increasing')
                        print(f"Fringe corrected to {trimmed_x[0]:.3f} in ECDF for Kneedle."
                              f" - minima_indices {knee_locator.minima_indices} - maxima_indices {knee_locator.maxima_indices}")
                # finally in case, no knee or no probable knee (y < .3 / norm_knee_y)
                if knee_locator.knee is None or not knee_locator.all_knees_y or max(knee_locator.all_knees_y) < 0.3 or knee_locator.norm_knee_y == 0:
                    if recurse:
                        self.k = self._sharpest_knee(min_samples)
                        return self._autoconfigure_ecdf_kneedle(recurse=False, trim=trim)
                    else:
                        if knee_locator.knee is None:
                            error_message = "No knee could be found."
                        else:
                            error_message = "No knee could be found: knee {:.3f} and norm_knee_y {:.3f}".format(
                                knee_locator.knee, knee_locator.norm_knee_y)
                        # # # #
                        import matplotlib.pyplot as plt
                        try:
                            knee_locator.plot_knee()
                            plt.plot(knn_ecdf[0], knn_ecdf[1], label="raw ECDF")
                            target_dir = getattr(self, "report_folder", reportFolder)
                            if target_dir:
                                os.makedirs(target_dir, exist_ok=True)
                                plt.savefig(os.path.join(target_dir, "knee-exception.pdf"))
                        except (OSError, RuntimeError, ValueError, TypeError) as plot_error:
                            logger.warning("Could not save knee exception plot: %s", plot_error)
                        finally:
                            plt.close()
                        # # # #
                        raise ClusterAutoconfException(error_message)
        except ValueError as error:
            logger.warning("ECDF Kneedle calculation failed: %s", error)
            raise ClusterAutoconfException("No knee could be found. Original exception was:\n  " + str(error))
        # use the rightmost of multiple knees
        if len(knee_locator.all_knees) > 1:
            epsilon = max(knee_locator.all_knees)
        else:
            epsilon = knee_locator.knee
        self.kneelocator = knee_locator

        print("DBSCANsegmentClusterer: eps {:0.3f} autoconfigured (Kneedle on ECDF with S {}) from k {}".format(epsilon, self.S, self.k))
        return min_samples, epsilon


    def autoconfigure_evaluation(self, filename: str, mark_eps: float = False):
        """
        Auto configure the clustering parameters epsilon and minPts regarding the input data

        :return: minpts, epsilon
        """
        import numpy
        import matplotlib.pyplot as plt
        from math import ceil, log
        from scipy.ndimage.filters import gaussian_filter1d
        from kneed import KneeLocator

        from nemere.core.baseAlgorithms import ecdf

        sigma = log(len(self.segments)) / 2
        min_curvature = 1
        min_k = None
        min_x = None
        for candidate_k in range(0, ceil(log(len(self.segments) ** 2))):
            neighbor_distances = self._knearestdistance(candidate_k)
            knn_ecdf = ecdf(neighbor_distances, True)
            smoothed_knn = gaussian_filter1d(knn_ecdf[1], sigma)
            second_derivative = numpy.diff(smoothed_knn, 2) / numpy.diff(knn_ecdf[0])[1:]
            peak_idx = second_derivative.argmin()
            if min_curvature > second_derivative[peak_idx]:
                print(candidate_k, min_curvature)
                min_curvature = second_derivative[peak_idx]
                min_k = candidate_k
                min_x = knn_ecdf[0][peak_idx + 1]

        k = min_k
        # noinspection PyStatementEffect
        min_x
        min_samples = sigma * 2

        neighbor_distances = self._knearestdistance(k)
        knn_ecdf = ecdf(neighbor_distances, True)
        knee_locator = KneeLocator(knn_ecdf[0], knn_ecdf[1], curve='concave', direction='increasing')
        epsilon = knee_locator.knee * 0.8

        print("selected k = {}; epsilon = {:.3f}; min_samples = {:.0f}".format(k, epsilon, min_samples))


        # # # # # # # # # # # # # # # # # # # # # # # # # # # #
        # plots of k-nearest-neighbor distance histogram and "knee"
        plt.rc('legend', frameon=False)
        fig = plt.gcf()
        fig.set_size_inches(16, 9)

        num_k = 100
        min_k = max(0, k - num_k // 2)
        max_k = min(len(self.segments) - 1, k + num_k // 2)
        for candidate_k in range(min_k, max_k):
            alpha = 1 if candidate_k == k else .4
            neighbor_distances = self._knearestdistance(candidate_k)
            knn_ecdf = ecdf(neighbor_distances, True)

            if candidate_k == k:
                smoothed_knn = gaussian_filter1d(knn_ecdf[1], sigma)
                second_derivative = numpy.diff(smoothed_knn, 2)
                first_derivative = numpy.diff(smoothed_knn)
                peak_idx = first_derivative.argmax()
                slope_threshold = 0.1 * numpy.diff(knn_ecdf[0]).mean() * sum(first_derivative)
                left_bound = next(left_idx for left_idx in range(peak_idx, -1, -1) if first_derivative[left_idx] < slope_threshold or left_idx == 0)
                right_bound = next(
                    right_idx for right_idx in range(peak_idx, len(knn_ecdf[0]) - 1)
                    if first_derivative[right_idx] < slope_threshold or right_idx == len(knn_ecdf[0]) - 2
                )

                derivative_scale = 0.05

                plt.plot(knn_ecdf[0], knn_ecdf[1], alpha=alpha, label=candidate_k, color='lime')
                plt.plot(knn_ecdf[0], smoothed_knn, label="$g(\\cdot)$", color='red')
                plt.plot(
                    knn_ecdf[0][1:],
                    derivative_scale * first_derivative / numpy.diff(knn_ecdf[0]),
                    linestyle="dashed",
                    color='blue',
                    label="$\\Delta(g(\\cdot))$",
                )
                plt.plot(knn_ecdf[0][2:], 20 * second_derivative, linestyle="-.", color='violet', label="$\\Delta^2(g(\\cdot))$")
                plt.scatter(
                    knn_ecdf[0][left_bound + 1],
                    derivative_scale * first_derivative[left_bound] / (knn_ecdf[0][left_bound + 1] - knn_ecdf[0][left_bound]),
                    label="a = {:.3f}".format(knn_ecdf[0][left_bound + 1]),
                )
                plt.scatter(
                    knn_ecdf[0][right_bound + 1],
                    derivative_scale * first_derivative[right_bound] / (knn_ecdf[0][right_bound + 1] - knn_ecdf[0][right_bound]),
                    label="b = {:.3f}".format(knn_ecdf[0][right_bound + 1]),
                )
                plt.axvline(knn_ecdf[0][second_derivative.argmin()], color='indigo', label="$min(\\Delta^2(\\cdot))$")

            else:
                plt.plot(knn_ecdf[0], knn_ecdf[1], alpha=alpha)
        plt.axvline(epsilon, label="alt eps {:.3f}".format(epsilon), linestyle="dashed", color='lawngreen')
        if mark_eps:
            plt.axvline(mark_eps, label="applied eps {:.3f}".format(mark_eps), linestyle="-.", color='orchid')

        plt.tight_layout(rect=[0, 0, 1, .95])
        plt.legend()
        plt.savefig(filename)

        plt.close('all')
        plt.clf()

        return min_samples, epsilon


    def _knearestmean(self, k: int):
        """
        it gives no significantly better results than the direct k-nearest distance,
        but requires more computation.

        :param k: range of neighbors to be selected
        :return: The mean of the k-nearest neighbors for all the distances of this clusterer instance.
        """
        neighbor_distance_means = list()
        for segment_idx in range(self._distances.shape[0]):
            mean_distance = numpy.mean(
                sorted(self._distances[:, segment_idx])[1:k + 1])  # shift by one: ignore self identity
            neighbor_distance_means.append((segment_idx, mean_distance))
        neighbor_distance_means = sorted(neighbor_distance_means, key=lambda entry: entry[1])
        return [entry[1] for entry in neighbor_distance_means]


    def _knearestdistance(self, k: int, only_unique=False):
        """
        :param k: neighbor to be selected
        :param only_unique: if set to true, and distance_calc.segments contains Templates that pool some of the self.segments,
            use the pooled distances only between unique segments,
        :return: The distances of the k-nearest neighbors for all distances of this clusterer instance.
        """
        if only_unique and isinstance(self.distance_calculator, DelegatingDC):
            segments = self.distance_calculator.segments
        else:
            segments = self.segments

        if not k < len(segments) - 1:
            raise IndexError("k={} exeeds the number of neighbors.".format(k))
        neighbor_distances = [self._distance_calc.neighbors(segment)[k][1] for segment in segments]
        return sorted(neighbor_distances)


    @staticmethod
    def _kneebyruleofthumb(neighbor_distances):
        """
        according to the paper
        (!? this is the wrong reference ?!) https://www.sciencedirect.com/science/article/pii/S0169023X06000218

        result is far (too far) left of the actual knee

        :param neighbor_distances: k-nearest-neighbor distances
        :return: x coordinate of knee point on the distance distribution of the parameter neighbor_distances
        """
        # smooth distances to prevent ambiguities about what a "knee" in the L-curve is
        from scipy.ndimage.filters import gaussian_filter1d
        smoothed_distances = gaussian_filter1d(
            neighbor_distances,
            numpy.log(len([dist for dist in neighbor_distances if dist > 0.001 * max(neighbor_distances)])),
        )

        # approximate 2nd derivative and get its max
        knee_x = numpy.array(
                [smoothed_distances[i + 1] + smoothed_distances[i - 1] - 2 * smoothed_distances[i]
                 for i in range(1, len(smoothed_distances) - 1)]
            ).argmax()
        return int(round(knee_x))

    def _select_k(self, max_k) -> int:
        """Searching for the sharpest knee in the ks up to max_k."""
        return self._sharpest_knee(max_k)

    def _sharpest_knee(self, max_k) -> int:
        """
        Determine the sharpest of the knees for the k-NN ECDFs for ks between 2 and self.k
        We define sharpness by the value of the y_difference at the maximum.

        :return: The k (as in in k-NN ECDF) with the sharpest knee.
        """
        sharpest = (max_k, 0)
        found_knee = False
        for k in range(2, max_k + 1):
            try:
                neighbor_distances = self._knearestdistance(k, True)
                knn_ecdf = ecdf(neighbor_distances, True)
                tck = interpolate.splrep(knn_ecdf[0], knn_ecdf[1], s=type(self).spline_smooth)
                smoothed_ecdf_y = interpolate.splev(knn_ecdf[0], tck, der=0)
                knee_locator = KneeLocator(knn_ecdf[0], smoothed_ecdf_y, S=self.S, curve='concave', direction='increasing')
            except (TypeError, IndexError, ValueError) as e:
                raise ClusterAutoconfException(
                    f"No knee could be found: too few unique elements in input ({len(self.segments)})."
                ) from e
            if len(knee_locator.maxima_indices) == 0:
                continue
            found_knee = True
            max_y_diff = knee_locator.y_difference[knee_locator.maxima_indices[-1]]
            if max_y_diff > sharpest[1]:
                sharpest = (k, max_y_diff)
        if not found_knee:
            raise ClusterAutoconfException(
                f"No knee could be found: too few unique elements in input ({len(self.segments)})."
            )
        return sharpest[0]

    def prevent_large_cluster(self):
        """Prevent a large cluster > 60 % of non-noise by searching for a smaller epsilon."""
        if self.kneelocator is None:
            raise ValueError(
                "preventLargeCluster() requires a knee-autoconfigured clusterer (kneelocator is None)."
            )
        cluster_labels = self.get_cluster_labels()
        # if one cluster is larger than 60% of all non-noise segments...
        if type(self).largest_cluster_exceeds(cluster_labels, 0.6):
            print("Cluster larger 60% found. Trim the knncdf to the knee.")
            self.min_samples, self.eps = self._autoconfigure_ecdf_kneedle(trim=self.kneelocator.knee)
            # force re-clustering without cache
            cluster_labels = self.get_cluster_labels(True)

    @staticmethod
    def largest_cluster_exceeds(cluster_labels, threshold):
        cluster_sizes = Counter(cluster_labels)
        non_noise_sizes = [size for label, size in cluster_sizes.items() if label != -1]
        if not non_noise_sizes:
            return False
        return max(non_noise_sizes) > sum(non_noise_sizes) * threshold


class DBSCANadjepsClusterer(DBSCANsegmentClusterer):
    """
    DBSCANsegmentClusterer with adjustment of the auto-configured epsilon to fix systematic deviations of the optimal
    epsilon value for heuristically determined segments with NEMESYS and zero-segmenter.

    The adjustment is aware of changes in the implementation of the kneed module between versions
    lower than and from version 0.7.
    """
    epsfrac = 3  # done: 5, 4,
    epspivot = 0.15

    def __init__(self, distance_calc: DistanceCalculator, segments: Sequence[MessageSegment] = None, **kwargs):
        super().__init__(distance_calc, segments, **kwargs)

    def _autoconfigure_ecdf_kneedle(self, **kwargs):
        min_samples, auto_eps = super()._autoconfigure_ecdf_kneedle(**kwargs)
        if kneed.__version__ < '0.7.0':
            # reduce k if no realistic eps is detected
            if auto_eps < 0.05:
                self.k //= 2
                self.min_samples, auto_eps = self._autoconfigure(**kwargs)
            # adjust epsilon
            adjusted_eps = auto_eps + auto_eps / type(self).epsfrac * (1 if auto_eps < type(self).epspivot else -1)
        else:
            # adjust epsilon, depending on the sharpness of the knee:
            # the sharper (higher max_y_diff), the farther to the "right"
            max_y_diff = self.kneelocator.y_difference[self.kneelocator.maxima_indices[-1]]
            assert max_y_diff in self.kneelocator.y_difference_maxima
            # polyfit after iterated best epsilon
            eps_factor = 16 * max_y_diff ** 2 - 10 * max_y_diff + 1.8
            adjusted_eps = eps_factor * auto_eps
            print(f"DBSCANadjepsClusterer: eps adjusted to {adjusted_eps:.3f} by {eps_factor:.2f} based on y_dmax {max_y_diff:.2f}")
        return min_samples, adjusted_eps

    def _select_k(self, max_k) -> int:
        """Searching sharpest knee in the ks up to max_k."""
        return self._sharpest_knee(max_k)



# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # END # # Clusterer classes # # # # # # # # # END # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #




"""
Methods/properties (including super's)

* working on/returning raw segment indices:
    * raw_segments@ / _raw_segments

* working on/returning representative's indices:
    * segments@ / _segments
    * _quick_segments
    * _offsets / offsets@
    * _segment_to_index
    * distance_matrix@ / _distances
    * similarity_matrix()
    * group_by_length()

* returning translation from segment to representative's indices:
  * segments_to_index()
  * internally: pair_distance() / distances_subset()
  * internally: neighbors
  * internally: find_medoid
"""
class DelegatingDC(DistanceCalculator):
    """
    Subclass to encapsulate (and redirect if necessary) segment lookups to representatives.
    This reduces the size of the matrix (considerably) by the amount of duplicate feature values
    and other segment types for which hypothesis-driven distance values are more appropriate (like textual fields).
    """

    def __init__(self, segments: Sequence[MessageSegment], reliefFactor=.33, manipulateChars = True):
        """
        Determine the distance between the given segments using representatives
        to delegate groups of similar segments to.

        >>> from tabulate import tabulate
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> DistanceCalculator.debug = False
        >>> distance_calc = DistanceCalculator(segments)
        Calculated distances for 45 segment pairs in ... seconds.
        >>> delegating_dc = DelegatingDC(segments)
        Calculated distances for 23 segment pairs in ... seconds.
        >>> print(tabulate(enumerate(delegating_dc.segments)))
        -  ----------------------------------------------------------------
        0  MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...
        1  MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4)
        2  MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69)
        3  MessageSegment 4 bytes at (0, 4): 00000000 | values: (0, 0, 0...
        4  MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...
        5  Template 2 bytes: (2, 4) | #base 2
        6  Template 7 bytes: (20, 30, 37... | #base 3
        -  ----------------------------------------------------------------
        >>> print(tabulate(enumerate(distance_calc.segments)))
        -  -------------------------------------------------------------------------
        0  MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...
        1  MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4)
        2  MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4)
        3  MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4)
        4  MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...
        5  MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...
        6  MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69)
        7  MessageSegment 4 bytes at (0, 4): 00000000 | values: (0, 0, 0...
        8  MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...
        9  MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...
        -  -------------------------------------------------------------------------

        :param segments: List of segments to calculate pairwise distances from.
        :param reliefFactor: Increase the non-linearity of the dimensionality penalty for mismatching segment lengths.
        """
        self._raw_segments = segments

        # prior to insert entries into the matrix, filter segments
        # for special treatment and generate templates for them
        unique_segments, deduplicating_templates, self.representative_map = DelegatingDC._templates_for_duplicates(segments)
        """
        :var self.representative_map: Mapping from each segment to its representative's index in (the later) self._segments
        """

        filtered_segments = unique_segments + deduplicating_templates
        super().__init__(filtered_segments, reliefFactor=reliefFactor, manipulateChars=manipulateChars)

        # assert symmetric matrix
        assert numpy.array_equal(self.distance_matrix, self.distance_matrix.T)



    @staticmethod
    def _templates_for_duplicates(segments: Sequence[MessageSegment]) -> Tuple[
           List[AbstractSegment], List[Template], Dict[MessageSegment, int]]:
        # noinspection PyProtectedMember,PyUnresolvedReferences
        """
        Filter segments that are identical regarding their feature vector and replace them by templates.

        >>> from pprint import pprint
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> dedup_result = DelegatingDC._templates_for_duplicates(segments)
        >>> pprint(dedup_result[0])
        [MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...,
         MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4),
         MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69),
         MessageSegment 4 bytes at (0, 4): 00000000 | values: (0, 0, 0...,
         MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...]
        >>> pprint(dedup_result[1])
        [Template 2 bytes: (2, 4) | #base 2, Template 7 bytes: (20, 30, 37... | #base 3]
        >>> pprint([sorted(((k, dedup_result[2][k]) for k in dedup_result[2].keys()), key=lambda x: x[1])])
        [[(MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4), 5),
          (MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4), 5),
          (MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...,
           6),
          (MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...,
           6),
          (MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...,
           6)]]


        :param segments: Segments to filter
        :return: A tuple of two lists and a dict containing:
            1. The segments found to be unique according to their feature vectors
            2. The representatives of the segments that are duplicates according to their feature vectors
            3. The mapping of each duplicate segment to its representative's index
                in self.segments and self.distance_matrix
        """
        # filter out identical segments
        unique_features = dict()
        for segment in segments:
            feature_values = Template._canonical_feature_key(segment.values)
            if feature_values not in unique_features:
                unique_features[feature_values] = list()
            unique_features[feature_values].append(segment)
        filtered_segments = [group[0] for _feature, group in unique_features.items() if len(group) == 1]
        duplicates = {feature: group for feature, group in unique_features.items() if len(group) > 1}

        # generate template for each duplicate list
        has_typed_segments = False
        for segment in segments:
            if isinstance(segment, TypedSegment):
                has_typed_segments = True
        if has_typed_segments:
            templates = [TypedTemplate(feature, group) for feature, group in duplicates.items()]
        else:
            templates = [Template(feature, group) for feature, group in duplicates.items()]

        unique_count = len(filtered_segments)
        mapping = {
            segment: template_idx + unique_count
            for template_idx, template in enumerate(templates)
            for segment in template.base_segments
        }  # type: Dict[MessageSegment, int]
        """
        Mapping from each segment to (index in templates) + len(filtered_segments)
        """

        return filtered_segments, templates, mapping

    @staticmethod
    def _templates_for_all_zeros(segments: Iterable[MessageSegment]):
        # filter out segments that contain no relevant byte data, i. e., all-zero byte sequences
        filtered_segments = [segment for segment in segments if segment.bytes.count(b'\x00') != len(segment.bytes)]

        # filter out segments that resulted in no relevant feature data, i. e.,
        # (0, .., 0) | (nan, .., nan) | or a mixture of both
        # noinspection PyUnusedLocal
        filtered_segments = [
            segment for segment in filtered_segments
            if numpy.count_nonzero(segment.values) - numpy.count_nonzero(numpy.isnan(segment.values)) > 0
        ]
        raise NotImplementedError()

    @staticmethod
    def _templates_for_paddings(segments: Iterable[MessageSegment]):
        raise NotImplementedError()

    def segments_to_index(self, segment_list: Iterable[AbstractSegment]):
        # noinspection PyUnresolvedReferences
        """
        Look up the indices of the given segments.
        Resolves MessageSegments directly and Templates generated of similar segments to their representative's index
        in the similarity matrix.

        >>> from tabulate import tabulate
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> distance_calc, delegating_dc = __testing_generate_test_dc_and_ddc(segments)
        >>> # segments and their representatives resolved by segments_to_index()
        >>> resolved_pairs = [
        ...     (seg, delegating_dc.segments[idx])
        ...     for idx, seg in zip(delegating_dc.segments_to_index(segments), segments)
        ... ]
        >>> # validates that each segment is referenced in its representative's Template's base_segments
        >>> all([seg in rep.base_segments for seg, rep in resolved_pairs if isinstance(rep, Template)])
        True
        >>> # validates that each segment that is directly contained in the DelegatingDC is correctly resolved
        >>> all([seg == rep for seg, rep in resolved_pairs if not isinstance(rep, Template)])
        True

        :param segment_list: List of segments
        :return: List of indices for the given segments
        """
        return [
            self._segment_to_index[segment] if segment in self._segment_to_index else self.representative_map[segment]
            for segment in segment_list
        ]

    @property
    def segments(self):
        """
        >>> from tabulate import tabulate
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> distance_calc, delegating_dc = __testing_generate_test_dc_and_ddc(segments)
        >>> print("ddc:", len(delegating_dc.segments), "dc:", len(distance_calc.segments))
        ddc: 7 dc: 10
        >>> print(tabulate(enumerate(delegating_dc.segments[-1].base_segments)))
        -  -------------------------------------------------------------------------
        0  MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...
        1  MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...
        2  MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37...
        -  -------------------------------------------------------------------------



        :return: All unique segments and representatives for "feature-identical" segments in this object.
        """
        return self._segments

    @property
    def raw_segments(self):
        """
        The original list of segments this DelegatingDC instance was created from.

        >>> from tabulate import tabulate
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> distance_calc, delegating_dc = __testing_generate_test_dc_and_ddc(segments)
        >>> delegating_dc.raw_segments == segments
        True

        :return: All raw segments in this object.
        """
        return self._raw_segments

    def pair_distance(self, segment_a: MessageSegment, segment_b: MessageSegment) -> numpy.float64:
        """
        Retrieve the distance between two segments, resolving representatives internally if necessary.

        >>> from tabulate import tabulate
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> distance_calc, delegating_dc = __testing_generate_test_dc_and_ddc(segments)
        >>> delegating_dc.pair_distance(segments[0], segments[9])
        np.float16(0.125)
        >>> distance_calc.pair_distance(segments[0], segments[9])
        np.float16(0.125)

        :param segment_a: First segment
        :param segment_b: Second segment
        :return: Distance between segment_a and segment_b
        """
        index_a = (
            self._segment_to_index[segment_a]
            if segment_a in self._segment_to_index
            else self.representative_map[segment_a]
        )
        index_b = (
            self._segment_to_index[segment_b]
            if segment_b in self._segment_to_index
            else self.representative_map[segment_b]
        )
        return self._distances[index_a, index_b]

    def representatives_subset(self, segments_a: Sequence[MessageSegment], segments_b: Sequence[MessageSegment] = None) \
            -> Tuple[numpy.ndarray, List[AbstractSegment], List[AbstractSegment]]:
        # noinspection PyUnresolvedReferences
        """
        Retrieve a matrix of pairwise distances for two lists of segments, making use also of representatives if any.

        >>> from tabulate import tabulate
        >>> from itertools import combinations
        >>> # generate toy values
        >>> segments = __testing_generate_test_segments_with_duplicates()
        >>> distance_calc, delegating_dc = __testing_generate_test_dc_and_ddc(segments)
        >>> segment_half = delegating_dc.raw_segments[5:]
        >>> # retrieve a subset with unresolved representatives
        >>> repr_matrix, repr_segments_a, repr_segments_b = delegating_dc.representatives_subset(segment_half)
        >>> repr_segments_b is None
        True
        >>> # generate all possible combinations of toy subset "segment_half" and retrieve baseline distances for validation
        >>> combis = list(combinations(segment_half, 2))
        >>> baseline_dists = [distance_calc.pair_distance(a, b) for a, b in combis]
        >>> # map of toy segment list to indices of segments or representatives in repr_matrix/repr_segments_a
        >>> subset_indices_map = {seg: repr_segments_a.index(seg) if seg in repr_segments_a else
        ...    [idx for idx, rep in enumerate(repr_segments_a) if isinstance(rep, Template) and seg in rep.base_segments][0]
        ...     for seg in segment_half}
        >>> repr_distances = [repr_matrix[subset_indices_map[a], subset_indices_map[b]] for a, b in combis]
        >>> repr_distances == baseline_dists
        True

        :param segments_a: List of row segments
        :param segments_b: List of column segments
        :return: Matrix of distances: segments_a are rows, segments_b are columns.
        """
        row_index_map, row_representatives = self.__gen_transformator(segments_a)
        if segments_b is None:
            col_representatives = row_representatives
            col_index_map = row_index_map
        else:
            col_index_map, col_representatives = self.__gen_transformator(segments_b)

        row_source_indices = [None] * len(row_representatives)
        for source_idx, target_idx in row_index_map.items():
            row_source_indices[target_idx] = source_idx

        if segments_b is None:
            col_source_indices = row_source_indices
        else:
            col_source_indices = [None] * len(col_representatives)
            for source_idx, target_idx in col_index_map.items():
                col_source_indices[target_idx] = source_idx

        if len(row_source_indices) == 0 or len(col_source_indices) == 0:
            distance_submatrix = MemmapDC.large_filled((len(row_representatives), len(col_representatives)))
        else:
            distance_submatrix = numpy.ascontiguousarray(
                self._distances[numpy.ix_(row_source_indices, col_source_indices)]
            )

        return distance_submatrix, row_representatives, (col_representatives if segments_b is not None else None)

    def __gen_transformator(self, segments_subset: Sequence[MessageSegment]):
        """
        Generate a dictionary that points from the indices in self.segments to new indices in a list compressed to only
        hold the segments from segments_subset. This is aware of representatives.

        :param segments_subset: Input list of segments
        :return: For self.segments and segments_subset as inputs, the method returns:
            0. index_transform, i. e. (index from self.segments) -> (index from resolved_segments)
            1. resolved_segments, with segments resolved to representatives/templates if applicable.
        """
        direct_segment_indices = {
            segment: self._segment_to_index[segment]
            for segment in segments_subset
            if segment in self._segment_to_index
        }
        representative_indices = {
            segment: self.representative_map[segment]
            for segment in segments_subset
            if segment in self.representative_map
        }
        unique_representative_indices = list(set(representative_indices.values()))
        direct_indices = list(direct_segment_indices.values())
        resolved_segments = [self.segments[idx] for idx in direct_indices + unique_representative_indices]
        representative_transform = {
            orig_idx: new_idx
            for new_idx, orig_idx in enumerate(unique_representative_indices, start=len(direct_indices))
        }
        index_transform = {
            self._segment_to_index[self.segments[orig_idx]]: new_idx
            for new_idx, orig_idx in enumerate(direct_indices)
        }
        index_transform.update(representative_transform)
        return index_transform, resolved_segments


# noinspection PyAbstractClass
class MemmapDC(DelegatingDC):
    max_mem_matrix = 750000
    if parallelDistanceCalc:
        max_mem_matrix /= cpu_count()

    @staticmethod
    def _get_distance_matrix(distances: Iterable[Tuple[int, int, float]], segment_count: int) -> numpy.ndarray:
        """Memmap-backed variant of :meth:`DistanceCalculator._get_distance_matrix`."""
        from tempfile import NamedTemporaryFile
        from nemere.inference.segmentHandler import matrix_from_tpairs

        tempfile = NamedTemporaryFile()
        distances_swap = numpy.memmap(tempfile.name, dtype=numpy.float16, mode="w+", shape=(segment_count, segment_count))

        distance_matrix = matrix_from_tpairs(distances, range(segment_count),
                                  incomparable=-1, simtrx=distances_swap)
        return distance_matrix


    @staticmethod
    def large_filled(shape: Tuple[int, int], filler=1):
        if shape[0] * shape[1] > MemmapDC.max_mem_matrix:
            from tempfile import NamedTemporaryFile
            tempfile = NamedTemporaryFile()
            matrix = numpy.memmap(tempfile.name, dtype=numpy.float16, mode="w+", shape=shape)
            matrix.fill(filler)
        elif filler == 1:
            matrix = numpy.ones(shape, dtype=numpy.float16)
        elif filler == 0:
            matrix = numpy.zeros(shape, dtype=numpy.float16)
        else:
            matrix = numpy.empty(shape, dtype=numpy.float16)
            matrix.fill(filler)
        return matrix


def __testing_generate_test_segments_with_duplicates():
    """
    Generates dummy segments with duplicates for testing.

    :return: List of message segments.
    """
    from nemere.core.baseAlgorithms import segments_from_bytes
    bytedata = [
        bytes([1, 2, 3, 4]),
        bytes([2, 3, 4]),
        bytes([2, 4]),
        bytes([2, 4]),
        bytes([20, 30, 37, 50, 69, 2, 30]),
        bytes([20, 30, 37, 50, 69, 2, 30]),
        bytes([37, 5, 69]),
        bytes([0, 0, 0, 0]),
        bytes([20, 30, 37, 50, 69, 2, 30]),
        bytes([3, 2, 3, 4])
    ]
    return segments_from_bytes(bytedata)

def __testing_generate_test_dc_and_ddc(segments: List[MessageSegment]):
    """
    Generates a DistanceCalculator and a DelegatingDC from the segments parameter for testing.

    :param segments: List of message segments.
    :return: Instances of DistanceCalculator and DelegatingDC from the same segments for comparison.
    """
    import os
    import sys
    stdout = sys.stdout
    devnull = open(os.devnull, 'w')
    sys.stdout = devnull

    DistanceCalculator.debug = False
    distance_calc = DistanceCalculator(segments)
    delegating_dc = DelegatingDC(segments)

    sys.stdout = stdout
    return distance_calc, delegating_dc
