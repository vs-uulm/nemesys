import itertools
from typing import Tuple, Dict, List, Sequence, Union, OrderedDict, Optional
import time
from os import cpu_count
import os

import numpy
from hdbscan import HDBSCAN
from sklearn.cluster import DBSCAN
from scipy.special import comb

from nemere.core.message import AbstractMessage, RawMessage

from nemere.alignment.hirschbergAlignSegments import HirschbergOnSegmentSimilarity
from nemere.inference.segmentHandler import matrix_from_tpairs
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import DistanceCalculator, MemmapDC


parallelAlignment = True
"""
activate parallel/multi-processor calculation of message alignments
in alignment.alignMessages.SegmentedMessages#_nwScores
"""

_worker_shm = None
_worker_hirsch = None


def _init_nwscore_worker(shm_name, shape, dtype, score_gap, score_match, score_mismatch, is_memmap_path=False):
    global _worker_shm, _worker_hirsch
    from nemere.alignment.hirschbergAlignSegments import HirschbergOnSegmentSimilarity
    if is_memmap_path:
        matrix = numpy.memmap(shm_name, dtype=dtype, mode='r', shape=shape)
    else:
        from multiprocessing import shared_memory
        _worker_shm = shared_memory.SharedMemory(name=shm_name)
        matrix = numpy.ndarray(shape, dtype=dtype, buffer=_worker_shm.buf)
    _worker_hirsch = HirschbergOnSegmentSimilarity(
        matrix,
        score_gap=score_gap,
        score_match=score_match,
        score_mismatch=score_mismatch,
        similaritiesScoreDomain=True
    )


def _calc_nwscores_chunk(pairs_chunk):
    """
    pairs_chunk: List[Tuple[int, int, int, List[int], List[int]]] -> (c, idx0, idx1, seq0, seq1)
    returns: List[Tuple[int, int, int, float]] -> (c, idx0, idx1, score)
    """
    global _worker_hirsch
    results = []
    for c, idx0, idx1, segseq0, segseq1 in pairs_chunk:
        score = _worker_hirsch.nw_score(segseq0, segseq1)[-1]
        results.append((c, idx0, idx1, score))
    return results


class SegmentedMessages(object):
    def __init__(self, dc: DistanceCalculator, segmentedMessages: Sequence[Tuple[MessageSegment]]):
        self._score_match = None
        self._score_mismatch = None
        self._score_gap = None

        self._dc = dc
        # For performance reasons, adjust the value domain of the segment similarity matrix to the score domain here
        # for use in the methods (i. e., _nwScores)
        self._segmentSimilaritiesScoreDomain = HirschbergOnSegmentSimilarity.score_domain_similarity_matrix(
            # convert dc.distanceMatrix from being a distance to a similarity measure
            self._dc.similarity_matrix())
        self._segmentedMessages = segmentedMessages  # type: Sequence[Tuple[MessageSegment]]
        self._similarities = self._calc_similarity_matrix()
        self._distances = self._calc_distance_matrix(self._similarities)

    @property
    def messages(self):
        return self._segmentedMessages

    @property
    def distances(self):
        return self._distances

    @property
    def dc(self):
        return self._dc

    def _nw_scores(self) -> List[Tuple[Tuple[MessageSegment], Tuple[MessageSegment], float]]:
        """
        Calculate the pairwise Needleman-Wunsch alignment score of the segmented messages.

        :return:
        """
        combcount = int(comb(len(self._segmentedMessages), 2))
        combcstep = max(1, int(combcount/100))

        print("Calculate message alignment scores for {} messages and {} pairs".format(
            len(self._segmentedMessages), combcount), end=' ')
        timeBegin = time.time()
        self._score_gap = HirschbergOnSegmentSimilarity.SCORE_GAP
        self._score_match = HirschbergOnSegmentSimilarity.SCORE_MATCH
        self._score_mismatch = HirschbergOnSegmentSimilarity.SCORE_MISMATCH

        # Precompute indexed representations of all messages (O(M) instead of O(M^2))
        indexed_messages = [self._dc.segments_to_index(msg) for msg in self._segmentedMessages]

        workers = (cpu_count() - 1) if cpu_count() else 1
        use_parallel = parallelAlignment and len(self._segmentedMessages) > 10 and workers > 1

        if not use_parallel:
            hirsch = HirschbergOnSegmentSimilarity(
                self._segmentSimilaritiesScoreDomain, similaritiesScoreDomain=True)
            nwscores = list()
            for c, (idx0, idx1) in enumerate(itertools.combinations(range(len(self._segmentedMessages)), 2)):
                msg0 = self._segmentedMessages[idx0]
                msg1 = self._segmentedMessages[idx1]
                segseq0 = indexed_messages[idx0]
                segseq1 = indexed_messages[idx1]
                nwscores.append((msg0, msg1, hirsch.nw_score(segseq0, segseq1)[-1]))
                if c % 1000 == 0:
                    print(" .", end="", flush=True)
        else:
            from multiprocessing import shared_memory
            import concurrent.futures
            from concurrent.futures.process import BrokenProcessPool

            shm = None
            is_memmap = isinstance(self._segmentSimilaritiesScoreDomain, numpy.memmap) and \
                        getattr(self._segmentSimilaritiesScoreDomain, 'filename', None) is not None and \
                        os.path.exists(self._segmentSimilaritiesScoreDomain.filename)

            try:
                if is_memmap:
                    shm_target = self._segmentSimilaritiesScoreDomain.filename
                else:
                    matrix_arr = numpy.ascontiguousarray(self._segmentSimilaritiesScoreDomain)
                    shm = shared_memory.SharedMemory(create=True, size=matrix_arr.nbytes)
                    shm_arr = numpy.ndarray(matrix_arr.shape, dtype=matrix_arr.dtype, buffer=shm.buf)
                    shm_arr[:] = matrix_arr[:]
                    shm_target = shm.name

                init_args = (
                    shm_target,
                    self._segmentSimilaritiesScoreDomain.shape,
                    self._segmentSimilaritiesScoreDomain.dtype,
                    self._score_gap,
                    self._score_match,
                    self._score_mismatch,
                    is_memmap
                )

                chunk_size = max(50, combcount // (workers * 20))
                chunks = []
                current_chunk = []
                for c, (idx0, idx1) in enumerate(itertools.combinations(range(len(self._segmentedMessages)), 2)):
                    current_chunk.append((c, idx0, idx1, indexed_messages[idx0], indexed_messages[idx1]))
                    if len(current_chunk) >= chunk_size:
                        chunks.append(current_chunk)
                        current_chunk = []
                if current_chunk:
                    chunks.append(current_chunk)

                nwscores_ordered = [None] * combcount
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_init_nwscore_worker,
                    initargs=init_args
                ) as executor:
                    futures = [executor.submit(_calc_nwscores_chunk, chunk) for chunk in chunks]
                    completed_chunks = 0
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            chunk_res = future.result()
                            for c, idx0, idx1, score in chunk_res:
                                nwscores_ordered[c] = (self._segmentedMessages[idx0], self._segmentedMessages[idx1], score)
                            completed_chunks += 1
                            if completed_chunks % max(1, len(chunks) // 10) == 0:
                                print(" .", end="", flush=True)
                        except BrokenProcessPool as e:
                            print(f"\nProcess pool failed: {e}")
                            raise e

                nwscores = nwscores_ordered
            finally:
                if shm is not None:
                    try:
                        shm.close()
                        shm.unlink()
                    except Exception:
                        pass

        print()
        print("finished in {:.2f} seconds.".format(time.time() - timeBegin))
        return nwscores

    def _calc_similarity_matrix(self) -> numpy.ndarray:
        """
        Calculates the similarity matrix for the segmented messages.

        >>> from nemere.inference.analyzers import Value
        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.templates import DistanceCalculator
        >>> from nemere.alignment.alignMessages import SegmentedMessages
        >>> # noinspection PyUnresolvedReferences
        >>> bytedata = [bytes([1, 2, 3, 4]), bytes([2, 3, 4]), bytes([1, 3, 4]), bytes([2, 4]), bytes([2, 3]),
        ...             bytes([20, 30, 37, 50, 69, 2, 30]), bytes([37, 5, 69]), bytes([0, 0, 0, 0]), bytes([3, 2, 3, 4])]
        >>> messages = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(msg) for msg in messages]
        >>> segments = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> DistanceCalculator.debug = False
        >>> dc = DistanceCalculator(segments)  # doctest: +ELLIPSIS
        Calculated distances for ...
        >>> m0 = segments[:3]
        >>> m1 = segments[3:5]
        >>> m2 = segments[5:9]
        >>> sm = SegmentedMessages(dc, [m0, m1, m2])  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        Calculate message alignment scores for 3 messages and 3 pairs ...
        finished in ... seconds.
        Calculate message similarity from alignment scores...
        >>> sm._similarities  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        array([[3. ..., 0.2622..., 0.95... ],
               [0.2622..., 2. ..., 0.6025...],
               [0.95... , 0.6025..., 4. ...]]...)

        :return:
        """
        nwscores = self._nw_scores()
        print("Calculate message similarity from alignment scores...")
        similarityMatrix = matrix_from_tpairs(
            nwscores, self._segmentedMessages, incomparable=min(self._score_gap, self._score_match, self._score_mismatch))
        # The maximal self-score of a sequence is reached when aligned with itself.
        # Its score is the sum of its element matches.
        for i, msg in enumerate(self._segmentedMessages):
            indices = self._dc.segments_to_index(msg)
            # The diagonal of self._segmentSimilaritiesScoreDomain contains the score_match for each element.
            similarityMatrix[i, i] = sum(self._segmentSimilaritiesScoreDomain[indices, indices])
        return similarityMatrix

    def _calc_distance_matrix(self, similarityMatrix: numpy.ndarray, messages: Sequence[Tuple[MessageSegment]] = None) -> numpy.ndarray:
        """
        Calculates the message distance matrix from the message similarity matrix.
        Distances are in the interval [0, 100].

        >>> from nemere.inference.analyzers import Value
        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.templates import DistanceCalculator
        >>> from nemere.alignment.alignMessages import SegmentedMessages
        >>> # noinspection PyUnresolvedReferences
        >>> bytedata = [bytes([1, 2, 3, 4]), bytes([2, 3, 4]), bytes([1, 3, 4]), bytes([2, 4]), bytes([2, 3]),
        ...             bytes([20, 30, 37, 50, 69, 2, 30]), bytes([37, 5, 69]), bytes([0, 0, 0, 0]), bytes([3, 2, 3, 4])]
        >>> messages = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(msg) for msg in messages]
        >>> segments = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> DistanceCalculator.debug = False
        >>> dc = DistanceCalculator(segments)  # doctest: +ELLIPSIS
        Calculated distances for ...
        >>> m0 = segments[:3]
        >>> m1 = segments[3:5]
        >>> m2 = segments[5:9]
        >>> sm = SegmentedMessages(dc, [m0, m1, m2])  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        Calculate message alignment scores for 3 messages and 3 pairs ...
        finished in ... seconds.
        Calculate message similarity from alignment scores...
        >>> sm.distances  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        array([[ 0. ..., 43.44..., 34.16...],
               [43.44...,  0. ..., 34.93...],
               [34.16..., 34.93...,  0. ...]])

        :param similarityMatrix:
        :param messages:
        :return: Distance matrix for messages
        """
        sim_f64 = similarityMatrix.astype(numpy.float64, copy=False)
        minScore = float(min(self._score_gap, self._score_match, self._score_mismatch))
        diag = numpy.diagonal(sim_f64)
        target_messages = messages if messages is not None else self._segmentedMessages
        if len(target_messages) == sim_f64.shape[0]:
            lens = numpy.array([len(m) for m in target_messages], dtype=numpy.float64)
        else:
            lens = numpy.ones(sim_f64.shape[0], dtype=numpy.float64)

        maxScore = numpy.minimum(diag[:, None], diag[None, :])
        base = minScore * numpy.minimum(lens[:, None], lens[None, :])

        denom = maxScore - base
        with numpy.errstate(divide='ignore', invalid='ignore'):
            distanceMatrix = 100.0 - 100.0 * ((sim_f64 - base) / denom)
            distanceMatrix[denom == 0] = 0.0

        if isinstance(distanceMatrix, numpy.ndarray) and distanceMatrix.min() < 0:
            distanceMatrix = numpy.clip(distanceMatrix, a_min=0.0, a_max=None)
        assert distanceMatrix.min() >= 0, "prevent negative values for highly mismatching messages"
        return distanceMatrix

    def cluster_message_types_hdbscan(self, min_cluster_size=2) -> Tuple[Dict[int, List[Tuple[MessageSegment]]], numpy.ndarray, HDBSCAN]:
        """
        HDBSCAN clustering of messages using the pairwise distances calculated before.

        :param min_cluster_size: Minimum number of elements in a cluster (see HDBSCAN parameter)
        :return: Mapping of cluster label to message, cluster label for each message, HDBSCAN object
        """
        clusterer = HDBSCAN(metric='precomputed', min_cluster_size=min_cluster_size)
        clusterer.fit(self._distances.astype(numpy.float64))

        # create dict of clusters
        messageClusters = dict()
        for label, msg in zip(clusterer.labels_, self._segmentedMessages):
            messageClusters.setdefault(label, list()).append(msg)
        return messageClusters, clusterer.labels_, clusterer

    def cluster_message_types_dbscan(self, eps=0.5, min_samples=2) -> Tuple[Dict[int, List[Tuple[MessageSegment]]], numpy.ndarray, DBSCAN]:
        """
        DBSCAN clustering of messages using the pairwise distances calculated before.

        :param eps: Epsilon (see DBSCAN parameter)
        :param min_samples: min_samples (see DBSCAN parameter)
        :return: Mapping of cluster label to message, cluster label for each message, DBSCAN object
        """
        clusterer = DBSCAN(metric='precomputed', eps=eps, min_samples=min_samples)
        clusterer.fit(self._distances.astype(numpy.float64))

        # create dict of clusters
        messageClusters = dict()
        for label, msg in zip(clusterer.labels_, self._segmentedMessages):
            messageClusters.setdefault(label, list()).append(msg)
        return messageClusters, clusterer.labels_, clusterer

    def similarities_subset(self, clusterI: Sequence[Tuple[MessageSegment]], clusterJ: Sequence[Tuple[MessageSegment]] = None):
        """
        Returns the subset of the message similarity matrix representing the similarities between the elements in clusterI
        and the elements in clusterJ.
        If clusterJ is None, the square submatrix of pairwise similarities in clusterI is returned.

        :param clusterI: A sequence of segmented messages
        :param clusterJ: A sequence of segmented messages
        :return: A similarity matrix for the messages in clusterI and clusterJ
        """
        try:
            msg2idx = {msg: idx for idx, msg in enumerate(self._segmentedMessages)}
            idx_i = [msg2idx[seg] for seg in clusterI]
            if clusterJ is not None:
                idx_j = [msg2idx[seg] for seg in clusterJ]
            else:
                idx_j = idx_i
        except TypeError:
            msg2idx = {id(msg): idx for idx, msg in enumerate(self._segmentedMessages)}
            idx_i = [msg2idx[id(seg)] for seg in clusterI]
            if clusterJ is not None:
                idx_j = [msg2idx[id(seg)] for seg in clusterJ]
            else:
                idx_j = idx_i

        if len(idx_i) == 0 or len(idx_j) == 0:
            return MemmapDC.large_filled((len(idx_i), len(idx_j)))

        return numpy.ascontiguousarray(self._similarities[numpy.ix_(idx_i, idx_j)])

    def align_message_type(self, msgcluster: List[Tuple[MessageSegment]]) \
            -> Tuple[numpy.ndarray, List[Tuple[Union[None, MessageSegment]]]]:
        """
        Align all messages in a cluster.

        >>> from nemere.inference.analyzers import Value
        >>> from nemere.core.message import RawMessage
        >>> from nemere.inference.templates import DistanceCalculator
        >>> from nemere.alignment.alignMessages import SegmentedMessages
        >>> # noinspection PyUnresolvedReferences
        >>> bytedata = [bytes([1, 2, 3, 4]), bytes([2, 3, 4]), bytes([1, 3, 4]), bytes([2, 4]), bytes([2, 3]),
        ...             bytes([20, 30, 37, 50, 69, 2, 30]), bytes([37, 5, 69]), bytes([0, 0, 0, 0]), bytes([3, 2, 3, 4])]
        >>> messages = [RawMessage(bd) for bd in bytedata]
        >>> analyzers = [Value(msg) for msg in messages]
        >>> segments = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
        >>> DistanceCalculator.debug = False
        >>> dc = DistanceCalculator(segments)  # doctest: +ELLIPSIS
        Calculated distances for ...
        >>> m0 = tuple(segments[:3])
        >>> m1 = tuple(segments[3:5])
        >>> m2 = tuple(segments[5:9])
        >>> sm = SegmentedMessages(dc, [m0, m1, m2])  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        Calculate message alignment scores for 3 messages and 3 pairs ...
        finished in ... seconds.
        Calculate message similarity from alignment scores...
        >>> clualn, segaln = sm.align_message_type([m0, m1, m2])
        >>> clualn  # doctest: +NORMALIZE_WHITESPACE
        array([[ 5,  6,  7,  8],
               [ 0,  1, -1,  2],
               [-1,  3, -1,  4]])
        >>> segaln  # doctest: +ELLIPSIS, +NORMALIZE_WHITESPACE
        [(MessageSegment 7 bytes at (0, 7): 141e253245021e | values: (20, 30, 37..., MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69), MessageSegment 4 bytes at (0, 4): 00000000 | values: (0, 0, 0..., MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...), (MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3..., MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4), None, MessageSegment 3 bytes at (0, 3): 010304 | values: (1, 3, 4)), (None, MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4), None, MessageSegment 2 bytes at (0, 2): 0203 | values: (2, 3))]

        :param msgcluster:
        :return:
        """
        if len(msgcluster) == 1:
            return numpy.array([self._dc.segments_to_index(msgcluster[0])]), [tuple(msgcluster[0])]

        # calculate the sum of distances from each message to each other message in the cluster
        # subdist = self.distancesSubset(msgcluster)
        subdist = self._calc_distance_matrix(self.similarities_subset(msgcluster), messages=msgcluster)
        sumOfDistances = [sum(row) for row in subdist]
        # find the most central element in the cluster (the "most common message")
        commonidx = sumOfDistances.index(min(sumOfDistances))
        commonmsg = self._dc.segments_to_index(msgcluster[commonidx])

        # calculate distances of each element in the cluster to the "common element"
        distToCommon = [(idx, dst) for idx, dst in enumerate(subdist[commonidx]) if idx != commonidx]
        # sort the elements of the cluster by their distance to the common element
        distToCommon.sort(key=lambda x: x[1])

        # calculate alignments to commonmsg
        subhirsch = HirschbergOnSegmentSimilarity(self._dc.similarity_matrix())
        clusteralignment = numpy.array([commonmsg], dtype=numpy.int64)
        # simple progressive alignment
        for idx, dst in distToCommon:
            gappedcommon = clusteralignment[0].tolist()  # make a copy of the line (otherwise we modify the referred line afterwards!)
            # replace all gaps introduced in commonmsg by segment from the next closest aligned at this position
            for alpos, alseg in enumerate(clusteralignment[0]):
                if alseg == -1:
                    for gapaligned in clusteralignment[:,alpos]:
                        if gapaligned > -1:
                            gappedcommon[alpos] = gapaligned
                            break
            commonaligned, currentaligned = subhirsch.align(gappedcommon, self._dc.segments_to_index(msgcluster[idx]))

            # add gap in already aligned messages
            for gappos, seg in enumerate(commonaligned):
                if seg == -1:
                    clusteralignment = numpy.insert(clusteralignment, gappos, -1, axis=1)

            # add the new message, aligned to all others via the common one, to the end of the matrix
            clusteralignment = numpy.append(clusteralignment, [currentaligned], axis=0)

        alignedsegments = list()
        for (msgidx, dst), aln in zip([(commonidx, 0)] + distToCommon, clusteralignment):
            segiter = iter(msgcluster[msgidx])
            segalnd = list()
            for segidx in aln:
                if segidx > -1:
                    segalnd.append(next(segiter))
                else:
                    segalnd.append(None)
            alignedsegments.append(tuple(segalnd))

        return clusteralignment, alignedsegments

    def neighbors(self):
        neighbors = list()
        for idx, dists in enumerate(self._distances):  # type: int, numpy.ndarray
            neighbors.append(sorted([(i, d) for i, d in enumerate(dists) if i != idx], key=lambda x: x[1]))
        return neighbors

    def autoconfigure_dbscan(self):
        """
        Auto configure the clustering parameters epsilon and minPts regarding the input data

        :return: minpts, epsilon
        """
        from nemere.core.baseAlgorithms import autoconfigure_dbscan
        # can we omit k = 0 ?
        # No - recall and even more so precision deteriorates for dns and dhcp (1000s)
        epsilon, min_samples, k = autoconfigure_dbscan(self.neighbors())
        print("eps {:0.3f} autoconfigured from k {}".format(epsilon, k))
        return epsilon, min_samples


class TypeIdentificationByAlignment(object):
    """
    Message Type Idenfication as described in NEMETYL, the INFOCOM 2020 paper
      NEMETYL: NEtwork MEssage TYpe identification by aLignment.

    Similar fields are then aligned to determine a score that is used as affinity value (dissimilarities) of messages
    for clustering. The clusters are refined by splitting and merging on heuristics.
    """

    def __init__(self, dc: DistanceCalculator, segmentedMessages: Sequence[Tuple[MessageSegment]],
                 tokenizer: str, messagePool: OrderedDict[AbstractMessage, RawMessage],
                 mismatchGrace: float = 0.2,
                 chainMergeRatio: float = 0.66,
                 maxGapRatio: float = 0.4,
                 dynStaDistThreshold: float = 0.7,
                 staMismatchDistThreshold: float = 0.1,
                 mmg: Tuple[int, int, int] = (0, -1, 5)):
        """
        Initialize the TYL instance to hold all results in its attributes.
        clusterAlignSplitMerge() must be called to perform the inference.

        :param dc:
        :param segmentedMessages:
        :param tokenizer:
        :param messagePool:
        :param mismatchGrace: Mismatch tolerance for segment pairwise distance in cluster merging.
        :param chainMergeRatio: Maximum fraction of total clusters a single merge chain may encompass.
        :param maxGapRatio: Maximum allowed ratio of gaps in aligned field classes.
        :param dynStaDistThreshold: Distance threshold for DYN-STA matching conditions.
        :param staMismatchDistThreshold: Pairwise distance threshold to detect static field value conflicts.
        :param mmg: Mismatch / gap penalty parameters tuple for Hirschberg alignment.
        """
        self._dc, self._segmentedMessages = dc, segmentedMessages
        self._tokenizer, self._messagePool = tokenizer, messagePool
        self.mismatch_grace = mismatchGrace
        self.chain_merge_ratio = chainMergeRatio
        self.max_gap_ratio = maxGapRatio
        self.dyn_sta_dist_threshold = dynStaDistThreshold
        self.sta_mismatch_dist_threshold = staMismatchDistThreshold
        self.mmg = mmg
        self.sm = None  # type: Union[None, SegmentedMessages]
        self.eps = None  # type: Union[None, float]
        self.message_tup_clusters = None  # type: Union[None, Dict[int, List[Tuple[MessageSegment]]]]
        self.message_obj_clusters = None  # type: Union[None, Dict[int, List[RawMessage]]]
        self.labels = None  # type: Union[None, numpy.ndarray]
        self.clusterer = None  # type: Union[None, DBSCAN]
        self.aligned_clusters = None  # type: Union[None, Dict[int, List[Tuple[MessageSegment]]]]

        self.dist_calc_messages_time = None  # type: Union[None, float]
        self.cluster_params_autoconf_time = None  # type: Union[None, float]
        self.cluster_messages_time = None  # type: Union[None, float]
        self.align_messages_time = None  # type: Union[None, float]

    @property
    def _is_nemesys(self):
        return self._tokenizer[:7] == "nemesys"

    @property
    def _is_tshark(self):
        return self._tokenizer == "tshark"

    def cluster_messages(self):
        """
        Calculate Alignment-Score and CLUSTER messages
        """
        print("Calculate distance for {} messages...".format(len(self._segmentedMessages)))

        self.dist_calc_messages_time = time.time()
        self.sm = SegmentedMessages(self._dc, self._segmentedMessages)
        self.dist_calc_messages_time = time.time() - self.dist_calc_messages_time

        print('Clustering messages...')
        self.cluster_params_autoconf_time = time.time()
        self.eps, min_samples = self.sm.autoconfigure_dbscan()
        self.cluster_params_autoconf_time = time.time() - self.cluster_params_autoconf_time
        if self._is_nemesys:
            self.eps *= .8
        self.cluster_messages_time = time.time()
        self.message_tup_clusters, self.labels, self.clusterer = \
            self.sm.cluster_message_types_dbscan(eps=self.eps, min_samples=3)
        # messageClusters, labels, clusterer = sm.clusterMessageTypesHDBSCAN()
        self.cluster_messages_time = time.time() - self.cluster_messages_time

        # clusters as label to message object mapping
        self.message_obj_clusters = {lab : [self._messagePool[element[0].message] for element in segseq]
                            for lab, segseq in self.message_tup_clusters.items()}
        # # # # # # # # # # # # # # # # # # # # # # # #

    def align_cluster_members(self, max_workers: Optional[int] = None):
        """
        ALIGN cluster members concurrently across disjoint clusters.

        :param max_workers: Optional maximum number of concurrent workers for parallel alignment of clusters.
        """
        assert isinstance(self.sm, SegmentedMessages) and isinstance(self.message_tup_clusters, dict), \
            "clusterMessages() must have run before alignClusterMembers()" 

        self.align_messages_time = time.time()
        self.aligned_clusters = dict()
        # alignedClustersHex = dict()
        print("Align each cluster...")
        clusters_to_align = list(self.message_tup_clusters.items())
        if len(clusters_to_align) <= 1 or (max_workers is not None and max_workers <= 1):
            for clunu, msgcluster in clusters_to_align:  # type: int, List[Tuple[MessageSegment]]
                clusteralignment, alignedsegments = self.sm.align_message_type(msgcluster)
                self.aligned_clusters[clunu] = alignedsegments
        else:
            import concurrent.futures
            workers = max_workers if max_workers is not None else min(32, (os.cpu_count() or 1) + 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_clunu = {
                    executor.submit(self.sm.align_message_type, msgcluster): clunu
                    for clunu, msgcluster in clusters_to_align
                }
                for future in concurrent.futures.as_completed(future_to_clunu):
                    clunu = future_to_clunu[future]
                    clusteralignment, alignedsegments = future.result()
                    self.aligned_clusters[clunu] = alignedsegments
        print()
        self.align_messages_time = time.time() - self.align_messages_time
        # # # # # # # # # # # # # # # # # # # # # # # #

    def split_clusters(self, **kwargs):
        """
        SPLIT clusters based on fields without rare values

        :param kwargs: if kwargs are set, they are used to activate CVS output at RelaxedExoticClusterSplitter.
            see nemere.alignment.clusterSplitting.ClusterSplitter.activateCVSout()
        """
        assert isinstance(self.aligned_clusters, dict) and isinstance(self.message_tup_clusters, dict) \
               and isinstance(self.sm, SegmentedMessages), "alignClusterMembers() must have run before splitClusters()"

        from nemere.alignment.clusterSplitting import RelaxedExoticClusterSplitter
        cSplitter = RelaxedExoticClusterSplitter(6 if not self._is_tshark else 3,
                                    self.aligned_clusters, self.message_tup_clusters, self.sm)
        if kwargs:
            cSplitter.activate_csv_out(**kwargs)
        # IN-PLACE split of clusters in alignedClusters and messageClusters
        cSplitter.split()
        # update dependent vars
        self.labels = cSplitter.labels
        self.message_obj_clusters = {lab: [self._messagePool[element[0].message] for element in segseq]
                              for lab, segseq in self.message_tup_clusters.items()}
        # # # # # # # # # # # # # # # # # # # # # # # #
        return "split"

    def merge_clusters(self):
        """
        Check for cluster MERGE candidates
        """
        assert isinstance(self.aligned_clusters, dict) and isinstance(self.message_tup_clusters, dict) \
               and isinstance(self._dc, DistanceCalculator), "splitClusters() must have run before mergeClusters()"

        from nemere.alignment.clusterMerging import ClusterMerger
        print("Check for cluster merge candidates...")
        # ClusterMerger
        clustermerger = ClusterMerger(
            self.aligned_clusters, self._dc, self.message_tup_clusters,
            mismatchGrace=self.mismatch_grace,
            chainMergeRatio=self.chain_merge_ratio,
            maxGapRatio=self.max_gap_ratio,
            dynStaDistThreshold=self.dyn_sta_dist_threshold,
            staMismatchDistThreshold=self.sta_mismatch_dist_threshold,
            mmg=self.mmg,
        )
        self.message_tup_clusters = clustermerger.merge(self._is_nemesys)
        self.message_obj_clusters = {lab: [self._messagePool[element[0].message] for element in segseq]
                              for lab, segseq in self.message_tup_clusters.items()}
        map2label = {msg: lab for lab, msglist in self.message_obj_clusters.items() for msglist in [msglist] for msg in msglist}
        self.labels = numpy.array([map2label[self._messagePool[msg[0].message]] for msg in self._segmentedMessages])

        # Realign merged cluster chains against the consensus matrix
        print("Realign merged clusters...")
        newAlignedClusters = dict()
        realign_needed = []
        for clunu, msgcluster in self.message_tup_clusters.items():
            if clunu in self.aligned_clusters and len(msgcluster) == len(self.aligned_clusters[clunu]):
                newAlignedClusters[clunu] = self.aligned_clusters[clunu]
            else:
                realign_needed.append((clunu, msgcluster))

        if len(realign_needed) <= 1:
            for clunu, msgcluster in realign_needed:
                clusteralignment, alignedsegments = self.sm.align_message_type(msgcluster)
                newAlignedClusters[clunu] = alignedsegments
        else:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future_to_clunu = {
                    executor.submit(self.sm.align_message_type, msgcluster): clunu
                    for clunu, msgcluster in realign_needed
                }
                for future in concurrent.futures.as_completed(future_to_clunu):
                    clunu = future_to_clunu[future]
                    clusteralignment, alignedsegments = future.result()
                    newAlignedClusters[clunu] = alignedsegments
        self.aligned_clusters = newAlignedClusters

        # # # # # # # # # # # # # # # # # # # # # # # #
        return "split+merged"

    def cluster_align_split_merge(self, max_workers: Optional[int] = None):
        """
        This is the main function that implements all steps of the NEMETYL method.
        Find all results in this obejct instances attributes.
        If intermediate results are required, run clusterMessages(), alignClusterMembers(), splitClusters()
        and mergeClusters() yourself and capture self.messageTupClusters, self.messageObjClusters, and self.labels that
        are updated after each step..

        :param max_workers: Optional maximum number of concurrent workers for parallel alignment of clusters.
        """
        # Calculate Alignment-Score and CLUSTER messages
        self.cluster_messages()
        # ALIGN cluster members
        self.align_cluster_members(max_workers=max_workers)
        # SPLIT clusters based on fields without rare values (internally realigns split subclusters)
        self.split_clusters()
        # Check for cluster MERGE candidates (realigns merged cluster chains against consensus matrix)
        self.merge_clusters()
