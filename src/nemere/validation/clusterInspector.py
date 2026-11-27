import math
import os
from collections import Counter
from collections.abc import MutableSequence
from itertools import combinations, chain
from typing import List, Iterable, Sequence, Tuple, Union

import scipy.stats
import numpy, pandas, re
from networkx import Graph
from networkx.algorithms.components.connected import connected_components
from tabulate import tabulate

from nemere.inference.segmentHandler import segments_to_types, filter_chars
from nemere.inference.segments import MessageSegment, TypedSegment, AbstractSegment
from nemere.inference.templates import DelegatingDC, AbstractClusterer, Template, TypedTemplate, FieldTypeTemplate
from nemere.core.loader import SpecimenLoader
from nemere.core.evaluationHelpers import StartupFilecheck
from nemere.core.baseAlgorithms import ecdf, tril
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.multiPlotter import MultiMessagePlotter


class ClusterLabel(object):
    """
    Helper to generate cluster labels from cluster properties.
    """
    def __init__(self, clusterNumber: Union[None, str, int] = None):
        self.cluster_number = None  # type: Union[None, str]
        if clusterNumber is None:
            self.is_noise = True  # type: bool
        else:
            self.is_noise = False
            if isinstance(clusterNumber, int):
                self.cluster_number = f"{clusterNumber:02d}"
            else:
                self.cluster_number = clusterNumber

        self.analysis_title = None  # type: Union[None, str]
        self.lengths_string = None  # type: Union[None, str]
        self.most_frequent_types = None  # type: Union[None, Sequence[Tuple[str, int]]]
        self.cluster_size = None  # type: Union[None, str]
        self.max_dist = None  # type: Union[None, float]

    def __repr__(self):
        """
        Generates a string representation of this label, based on the information present in the instance.
        Options are:
            * if its noise (isNoise): lengthsString and clusterSize
            * non-noise: lengthsString, clusterSize, clusterNumber, and maxDist
                * optionally with analysisTitle being "split", "merged", or "singular"
                * optionally with mostFrequentTypes
            * otherwise just "tf" followed by clusterNumber
        """
        if self.is_noise:
            if self.lengths_string is not None and self.cluster_size is not None:
                return 'Noise: {} Seg.s ({} bytes)'.format(self.cluster_size, self.lengths_string)
            else:
                return "Noise"
        if self.lengths_string is not None and self.cluster_size is not None \
                and self.cluster_number is not None and self.max_dist is not None:
            if self.analysis_title in ("split", "merged", "singular"):
                prepend = self.analysis_title + " "
            else:
                prepend = ""
            # prevent overflowing plots
            clusterNumber = self.cluster_number
            if len(self.cluster_number) > 17:
                clusterSplit = self.cluster_number.split("+")
                if len(clusterSplit) > 4:
                    clusterNumber = "+".join(clusterSplit[:2] + ["..."] + clusterSplit[-2:])
            if self.most_frequent_types is not None:
                return prepend + 'Cluster #{} ({:.2f} {}): {} Seg.s ($d_{{max}}$={:.3f}, {} bytes)'.format(
                    clusterNumber,
                    self.most_frequent_ratio,
                    self.most_frequent_types[0][0],
                    self.cluster_size,
                    self.max_dist,
                    self.lengths_string)
            return prepend + 'Cluster #{}: {} Seg.s ($d_{{max}}$={:.3f}, {} bytes)'.format(
                clusterNumber,
                self.cluster_size,
                self.max_dist,
                self.lengths_string)
        else:
            return f"tf{self.cluster_number}"

    def to_string(self):
        """More classical string representation than `__repr__()`"""
        if self.is_noise:
            if self.analysis_title and self.lengths_string and self.cluster_size:
                return '{} ({} bytes), Noise: {} Seg.s'.format(self.analysis_title, self.lengths_string, self.cluster_size)
            else:
                return "Noise"
        if self.analysis_title and self.lengths_string and self.cluster_size and self.cluster_number \
                and self.cluster_size and self.max_dist:
            if self.most_frequent_types:
                return '{} ({} bytes), Cluster #{} ({:.2f} {}): {} Seg.s ($d_{{max}}$={:.3f})'.format(
                    self.analysis_title,
                    self.lengths_string,
                    self.cluster_number,
                    self.most_frequent_ratio,
                    self.most_frequent_types[0][0],
                    self.cluster_size,
                    self.max_dist)
            return '{} ({} bytes), Cluster #{}: {} Seg.s ($d_{{max}}$={:.3f})'.format(
                self.analysis_title,
                self.lengths_string,
                self.cluster_number,
                self.cluster_size,
                self.max_dist)
        else:
            return f"tf{self.cluster_number}"

    @property
    def most_frequent_ratio(self) -> Union[None, float]:
        """
        :return: The most frequent field type in the cluster. Requires `self.mostFrequentTypes` to be set.
        """
        if isinstance(self.most_frequent_types, Sequence):
            return self.most_frequent_types[0][1] / sum(s for t, s in self.most_frequent_types)
        return None


class SegmentClusterCauldron(object):
    """
    Container class for results of the clustering of segments.
    """
    noise: List[AbstractSegment]
    clusters: List[List[AbstractSegment]]

    def __init__(self, clusterer: AbstractClusterer, analysisTitle: str):
        """
        Cluster segments according to the dissimilarities of their feature vectors.
        Keep and label segments classified as noise.

        Start post processing of clusters (splitting, merging, singular/regular clusters, ...) after the desired
        preparation of clusters (e.g., by extractSingularFromNoise, appendCharSegments, ...) by calling
        `clustersOfUniqueSegments()`
        before advanced function are available.

        :param clusterer: Clusterer object that contains all the segments to be clustered
        :type analysisTitle: the string to be used as label for the result
        """
        self._analysisTitle = analysisTitle
        self.clusterer = clusterer

        print("Clustering segments...")
        self.noise, *self.clusters = clusterer.cluster_similar_segments(False)
        if any(isinstance(seg, Template) for seg in clusterer.segments):
            distinct = "distinct "
        else:
            dc = self.clusterer.distance_calculator
            self.noise = list({ dc.segments[dc.segments_to_index([tSegment])[0]] for tSegment in self.noise })
            distinct = ""
        print("{} clusters generated from {} {}segments".format(len(self.clusters), len(clusterer.segments), distinct))
        self.uniseg_clusters  = None  # type: Union[None, SegmentClusters]
        self.regular_clusters = None  # type: Union[None, SegmentClusters]
        self.singular_clusters    = None  # type: Union[None, SegmentClusters]
        self.original_regular_clusters = None  # type: Union[None, SegmentClusters]

    def extract_singular_from_noise(self):
        """
        Extract "large" templates from noise that should rather be its own cluster.
        Works in place, i.e. changing the contained cluster containers.
        """
        from nemere.inference.templates import Template

        for idx, seg in reversed(list(enumerate(self.noise.copy()))):  # type: int, MessageSegment
            freqThresh = math.log(len(self.clusterer.segments))
            if isinstance(seg, Template):
                if len(seg.base_segments) > freqThresh:
                    self.clusters.append([self.noise.pop(idx)])  # .baseSegments

    def append_char_segments(self, charSegments: List[AbstractSegment]):
        """Append the given char segments to the cluster container."""
        if len(charSegments) > 0:
            self.clusters.append(charSegments)

    @staticmethod
    def truncate_list(values: Iterable, maxLen=5):
        """Truncate a list of values if its longer than maxLen by adding ellipsis dots."""
        output = [str(v) for v in values]
        if len(output) > maxLen:
            return output[:2] + ["..."] + output[-2:]
        return output

    # # # # # # # # # # # # # # # # # # # # # # # # # # #

    def clusters_of_unique_segments(self):
        """
        Consolidate cluster contents so that the same value in different segments is only represented once per cluster.
        The clusters are also stored in the instance as property `self.unisegClusters`

        :return: structure of `TypedSegmentClusterCauldron.segments_to_clustered_types`
        """
        segmentClusters = [   # identical to the second iteration of TypedSegmentClusterCauldron.segments_to_clustered_types()
            ( self._cluster_label(segs), type(self)._segments_labels(segs) )
            for segs in self.clusters
        ]
        dc = self.clusterer.distance_calculator
        self.uniseg_clusters = SegmentClusters(dc)
        for cLabel, elements in segmentClusters:
            # Consolidates multiple (raw) segments into their respective representative templates in dc.segments,
            # while using a set to preserve distinct field-type labels if identical-value raw segments have different types.
            uniqueSegments = {(sLabel, dc.segments[dc.segments_to_index([tSegment])[0]])
                              for sLabel, tSegment in elements}
            self.uniseg_clusters.append((cLabel, sorted(uniqueSegments, key=lambda x: x[1].values)))
        self._regular_and_singular_clusters()
        return [(self.analysis_label(), self.uniseg_clusters.clusters)]

    def _regular_and_singular_clusters(self):
        """
        Fill lists with clusters that contain at least three distinct values (regular) and less (singular).
        """
        self.regular_clusters = SegmentClusters(self.clusterer.distance_calculator)
        self.singular_clusters = SegmentClusters(self.clusterer.distance_calculator)
        for uc in self.uniseg_clusters:
            if len({seg[1].bytes for seg in uc[1]}) > 3:
                self.regular_clusters.append(uc)
            else:
                self.singular_clusters.append(uc)
        # redundantly store regular clusters before any mering and splitting
        self.original_regular_clusters = SegmentClusters(self.clusterer.distance_calculator)
        self.original_regular_clusters.extend(self.regular_clusters)
        self.regular_clusters.merge_on_density()
        self.regular_clusters.split_on_occurrence()
        self.uniseg_clusters = SegmentClusters(self.clusterer.distance_calculator)
        self.uniseg_clusters.extend(self.regular_clusters)
        self.uniseg_clusters.extend(self.singular_clusters)

    def analysis_label(self):
        """Generate a label for the analysis the clusters in self are the result of."""
        segLengths = set()
        if self.noise:
            segLengths.update({seg.length for seg in self.noise})
        for segs in self.clusters:
            segLengths.update({seg.length for seg in segs})

        return '{} ({} bytes) {}'.format(
            self._analysisTitle,
            next(iter(segLengths)) if len(segLengths) == 1 else 'mixedamount',
            self.clusterer if self.clusterer else 'n/a')

    @staticmethod
    def _segments_labels(cluster: List[AbstractSegment]):
        """Generate an empty label for each segment in the given cluster. Used by subclasses.
        The order of segments is NOT retained!"""
        labeledSegments = [(None, seg) for seg in cluster]
        return labeledSegments

    def _cluster_label(self, cluster: List[AbstractSegment]):
        """
        Generate a label for the given cluster, containing its index number some statistics.
        The method recognizes any known cluster and the noise per identity of the list of Segments.
        """
        segLenStr = " ".join(SegmentClusterCauldron.truncate_list({seg.length for seg in cluster}))
        # the label for noise is a bit different than for the others
        if cluster == self.noise:
            cLabel = ClusterLabel()
            cLabel.analysis_title = self._analysisTitle
            cLabel.lengths_string = segLenStr
            cLabel.cluster_size = len(self.noise)
            return cLabel
        else:
            # raises a ValueError if cluster is not known
            cLabel = ClusterLabel(self.clusters.index(cluster))
            cLabel.analysis_title = self._analysisTitle
            cLabel.lengths_string = " ".join(SegmentClusterCauldron.truncate_list({seg.length for seg in cluster}))
            cLabel.cluster_size = len(cluster)
            cLabel.max_dist = self.clusterer.distance_calculator.distances_subset(cluster).max()
            return cLabel

    def export_as_templates(self):
        """
        :return: List of field type templates generated from the clusters in this cauldron.
        """
        fTypeTemplates = list()
        for i in self.regular_clusters.cluster_indices:
            # generate FieldTypeTemplates (padded nans) - Templates as is
            ftype = FieldTypeTemplate(self.uniseg_clusters.cluster_elements(i))
            ftype.fieldtype = self.uniseg_clusters.cluster_label(i)
            fTypeTemplates.append(ftype)
        # treat all singular clusters as one
        singularElements = [element for i in self.singular_clusters.cluster_indices
                            for element in self.singular_clusters.cluster_elements(i)]
        if len(singularElements) > 0:
            singularLabel = ClusterLabel(
                "+".join(self.singular_clusters[i][0].cluster_number for i in self.singular_clusters.cluster_indices))
            singularLabel.analysis_title = "singular"
            singularLabel.cluster_size = sum(
                len(e.base_segments) if isinstance(e, Template) else 1 for e in singularElements)
            # noinspection PyArgumentList
            singularLabel.max_dist = self.clusterer.distance_calculator.distances_subset(singularElements).max()
            singularLabel.lengths_string = " ".join(SegmentClusterCauldron.truncate_list({
                seg.length for seg in singularElements}))
            ftype = FieldTypeTemplate(singularElements)
            ftype.fieldtype = str(singularLabel)
            fTypeTemplates.append(ftype)
        return fTypeTemplates


class TypedSegmentClusterCauldron(SegmentClusterCauldron):
    """
    Container class for results of the clustering of segments and the evaluation of the clustering result.
    """
    noise: List[TypedSegment]
    clusters: List[List[TypedSegment]]

    def __init__(self, clusterer: AbstractClusterer, analysisTitle: str):
        """
        Cluster segments according to the dissimilarities of their feature vectors.
        Keep and label segments classified as noise.

        :param clusterer: Clusterer object that contains all the segments to be clustered
        :type analysisTitle: the string to be used as label for the result
        """
        assert all(isinstance(seg, TypedSegment) for seg in clusterer.segments), \
            "This class is used for evaluating the result quality. Thus, its necessary to use segments that are " \
            "annotated with there true data type. See annotateFieldTypes()"
        super().__init__(clusterer,analysisTitle)

    def segments_to_clustered_types(self):
        """
        :return: List/Tuple structure of annotated analyses, clusters, and segments.
        List [ of
            Tuples (
                 "analysis label",
                 List [ of cluster
                    Tuples (
                        "cluster label",
                        List [ of segment
                            Tuples (
                                "segment label (e. g. field type)",
                                MessageSegment object
                            )
                        ]
                    )
                ]
            )
        ]
        """
        segmentClusters = list()
        if self.noise:
            segmentClusters.append((
                self._cluster_label(self.noise),
                type(self)._segments_labels(self.noise)
            ))
        for segs in self.clusters:
            segmentClusters.append((
                self._cluster_label(segs),
                type(self)._segments_labels(segs)
            ))
        return [(self.analysis_label(), segmentClusters)]

    @staticmethod
    def _segments_labels(cluster: List[TypedSegment]):
        """Generate a label for each segment in the given cluster. The order of segments is NOT retained!"""
        typeGroups = segments_to_types(cluster)
        labeledSegments = list()
        for ftype, tsegs in typeGroups.items():  # [label, segments]
            occurence = len(tsegs)
            labeledSegments.extend([(
                "{}: {} Seg.s".format(ftype, occurence),
                tseg
            ) for tseg in tsegs])
        return labeledSegments

    def _cluster_label(self, cluster: List[TypedSegment]):
        """
        Generate a label for the given cluster, containing its index number some statistics.
        The method recognizes any known cluster and the noise per identity of the list of Segments.
        """
        cLabel = super()._cluster_label(cluster)
        if cluster != self.noise:
            cLabel.most_frequent_types = TypedSegmentClusterCauldron.get_most_frequent_types(cluster)
        return cLabel

    @staticmethod
    def get_most_frequent_types(cluster: List[TypedSegment]):
        """
        Determine the most frequent field types from the given list of typed segments.
        :param cluster: List of typed segments
        :return: Sorted list of most frequent types as tuples of a type and its count.
        """
        typeGroups = segments_to_types(cluster)
        return sorted(((ftype, len(tsegs)) for ftype, tsegs in typeGroups.items()),
                                   key=lambda x: -x[1])

    def label4segment(self, seg: AbstractSegment) -> Union[bool, str]:
        """
        Prepare string label of seg for usage in plot legend. Returns False if no information about
        the segment is present in this instance.
        """
        # simple case: directly in one cluster
        if seg in self.noise:
            return str(self._cluster_label(self.noise))
        for i in self.uniseg_clusters.cluster_indices:
            if seg in self.uniseg_clusters.cluster_elements(i):
                return self.uniseg_clusters.cluster_label(i)
        # complex case: seg is a template (that was not in a cluster directly)
        #  and we need to check all groups/clusters for the basesegments of the template (seg).
        if isinstance(seg, Template):
            inGroup = None  # type: Union[None, str]
            for bs in seg.base_segments:
                if bs in self.noise:
                    inGroup = str(self._cluster_label(self.noise))
                for i in self.uniseg_clusters.cluster_indices:
                    if bs in self.uniseg_clusters.cluster_elements(i):
                        name = self.uniseg_clusters.cluster_label(i)
                        if inGroup is None or inGroup == name:
                            inGroup = name
                        else:
                            return "[mixed]"
            if inGroup is not None:
                return inGroup
            else:
                # not anywhere to be found
                return False
        # not anywhere to be found
        return False

class SegmentClusterContainer(MutableSequence):
    """Container for clusters of unique segments."""

    _il3q = 99
    """parameter: percentile q to remove extreme outliers from dissimilarities (for std calc)"""
    _il3t = .4
    """parameter: threshold for the ratio of stds to indicate a linear chain"""
    _il4t = 3.
    """
    parameter: threshold for the ratio of the increase of the matrix traces of the sorted dissimilarity matrix
    in direction of the largest extent of the cluster"""

    def __init__(self, dc: DelegatingDC):
        """
        Initialize an empty container for segment clusters.
        :param dc: Distance calculator that contains entries for all segments that will be contained in any clusters
            that will be added to this container.
        """
        self._clusters = list()  # type: List[Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]]
        self._distanceCalculator = dc

    @staticmethod
    def _consolidate_cluster_elements(
        o: Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]
    ) -> Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]:
        """
        Consolidate duplicate segment entries within a cluster entry.
        If the same segment appears multiple times with identical labels, keep it once;
        if its labels differ, replace the duplicates with a single ``("[mixed]", seg)`` entry.
        """
        c_label, elements = o
        seg_counts = Counter(seg for _, seg in elements)
        if all(cnt == 1 for cnt in seg_counts.values()):
            return c_label, list(elements)

        duplicate_segs = [seg for seg, cnt in seg_counts.items() if cnt > 1]
        consolidated = list(elements)
        for t_seg in duplicate_segs:
            matching_indices = [idx for idx, (_, seg) in enumerate(consolidated) if seg == t_seg]
            matching_labels = {consolidated[idx][0] for idx in matching_indices}
            for idx in reversed(matching_indices):
                del consolidated[idx]
            merged_label = next(iter(matching_labels)) if len(matching_labels) == 1 else "[mixed]"
            consolidated.append((merged_label, t_seg))
        return c_label, consolidated

    def _merge_if_existing(self, o: Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]) -> bool:
        """
        Check if a cluster with the same elements as ``o[1]`` already exists in this container.
        If found, update any element labels that differ between ``o[1]`` and the existing cluster to ``"[mixed]"``.

        :return: True if an existing cluster was matched and updated in place, False otherwise.
        """
        incoming_segs = [seg for _, seg in o[1]]
        incoming_labels = {seg: lab for lab, seg in o[1]}
        for cluster_idx in self.cluster_indices:
            existing_elements = self._clusters[cluster_idx][1]
            existing_segs = [seg for _, seg in existing_elements]
            if len(existing_segs) == len(incoming_segs) and set(existing_segs) == set(incoming_segs):
                for elem_idx, (lab, seg) in enumerate(existing_elements):
                    if incoming_labels.get(seg) != lab:
                        existing_elements[elem_idx] = ("[mixed]", seg)
                return True
        return False

    def insert(self, index: int, o: Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]) -> None:
        """
        Insert the entry o before for the cluster with the given index.
        Consolidates duplicate segments with differing labels to ``[mixed]`` and avoids inserting duplicate clusters.

        :param index: Cluster index.
        :param o: Cluster tuple structure.
        """
        consolidated = self._consolidate_cluster_elements(o)
        if self._merge_if_existing(consolidated):
            return
        self._clusters.insert(index, consolidated)

    def __getitem__(self, i: int) -> Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]:
        """
        Return the entry for the cluster with the given index.

        :param i: Cluster index.
        :return: Cluster tuple structure.
        """
        return self._clusters.__getitem__(i)

    def __setitem__(self, i: int, o: Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]) -> None:
        """
        Set/replace the entry for the cluster with the given index with o.
        Consolidates duplicate segments with differing labels to ``[mixed]``. If ``o[1]`` already matches
        the elements of cluster ``i``, updates differing element labels to ``[mixed]`` in place.

        :param i: Cluster index.
        :param o: Cluster tuple structure.
        """
        consolidated = self._consolidate_cluster_elements(o)
        existing_elements = self._clusters[i][1]
        existing_segs = [seg for _, seg in existing_elements]
        incoming_segs = [seg for _, seg in consolidated[1]]
        if len(existing_segs) == len(incoming_segs) and set(existing_segs) == set(incoming_segs):
            incoming_labels = {seg: lab for lab, seg in consolidated[1]}
            for elem_idx, (lab, seg) in enumerate(existing_elements):
                if incoming_labels.get(seg) != lab:
                    existing_elements[elem_idx] = ("[mixed]", seg)
            return
        self._clusters.__setitem__(i, consolidated)

    def __delitem__(self, i: int) -> None:
        """
        Remove the cluster with the given index from this container.
        :param i: Cluster index.
        """
        self._clusters.__delitem__(i)

    def __len__(self) -> int:
        """
        :return: Number of clusters in this container.
        """
        return self._clusters.__len__()

    def __contains__(self, o: Tuple[ClusterLabel, List[Tuple[str, TypedSegment]]]):
        """
        Check if o exists in this container.

        :param o: Cluster tuple structure.
        :return: True if the given cluster o exists in this container.
        """
        return self._clusters.__contains__(o)

    def cluster_contains(self, i: int, o: Tuple[str, TypedSegment]):
        """
        Check if the entry o exists in the cluster given by the index.

        :param i: Cluster index.
        :param o: Cluster elements.
        :return: True if o is in the cluster with the given index, False otherwise.
        """
        for lab, ele in self._clusters[i][1]:
            if lab == o[0] and ele.values == o[1].values:
                return True
        return False

    def cluster_index_of_segment(self, segment: TypedSegment):
        """
        :param segment: Segment to search for.
        :return: Index of the cluster that contains the given segment,
          None if the segment is not in any of the clusters of this container.
        """
        for ci in self.cluster_indices:
            if segment in self.cluster_elements(ci):
                return ci
        return None

    def cluster_label(self, i: int) -> str:
        """
        :param i: Cluster index.
        :return: Label of the cluster with the given index.
        """
        return str(self._clusters[i][0])

    def cluster_elements(self, i: int) -> List[TypedSegment]:
        """
        :param i: Cluster index.
        :return: List of segments contained in the cluster with the given index.
        """
        return [b for a,b in self._clusters[i][1]]

    @property
    def clusters(self):
        """
        :return: Raw list of clusters in this container.
        """
        return self._clusters

    def dc_sub_matrix(self, i: int):
        """
        :param i: Cluster index.
        :return: Dissimilarity matrix for the cluster with the given index.
        """
        return self._distanceCalculator.distances_subset(self.cluster_elements(i))

    def __repr__(self):
        """
        :return: Textual representation of this cluster container.
        """
        return "\n".join(self.cluster_label(i) for i in self.cluster_indices)

    # # # # # # # # # # # # # # # # # # # # # # # # # # #

    def _mod_cluster_label(self, subc: List[Tuple[str, Union[AbstractSegment, Template]]],
                         hasGT: bool, clusterNumber: str, analysisTitle: str):
        """
        Prepare a new cluster label for the given cluster subc from its properties.

        :param subc: Cluster to create a label for.
        :param hasGT: Flag to indicate if ground truth information should be used. Requires TypedSegment in subc.
        :param clusterNumber: Cluster index.
        :param analysisTitle: Title of the analysis to use in the label.
        :return: Label for the cluster with the given index.
        """
        cLabel = ClusterLabel(clusterNumber)
        cLabel.analysis_title = analysisTitle
        cLabel.lengths_string = " ".join(SegmentClusterCauldron.truncate_list({seg.length for l, seg in subc}))
        cLabel.cluster_size = sum(len(e.base_segments) if isinstance(e, Template) else 1 for e in subc)
        # noinspection PyArgumentList
        cLabel.max_dist = self._distanceCalculator.distances_subset([seg for l, seg in subc]).max()
        if hasGT:
            # noinspection PyTypeChecker
            typedSegs = [seg for l, seg in subc]  # type: List[TypedSegment]
            cLabel.most_frequent_types = TypedSegmentClusterCauldron.get_most_frequent_types(typedSegs)
        return cLabel

    def split_on_occurrence(self):
        """
        Split clusters if they have extremely polarized occurrences
        (e.g., many unique values, very few very high occurring values).
        As pivot use `ln(occSum)`. (Determination of a knee has some false positives
            and is way too complex for its benefit).
        """
        splitClusters = list()
        rankThreshold = 95
        for i in self.cluster_indices:
            # if rank > 95 and std > ln(occSum) split at ln(occSum)
            pivot = math.log(self.occurrence_sum(i))
            if self.occurrence_ln_percent_rank(i) > rankThreshold \
                    and numpy.std(self.occurrences(i)) > pivot:
                hasGT = False
                if all(isinstance(seg, (TypedSegment, TypedTemplate)) for seg in self.cluster_elements(i)):
                    hasGT = True
                # perform the splitting
                subcA = list()  # type: List[Tuple[str, Union[AbstractSegment, Template]]]
                subcB = list()  # type: List[Tuple[str, Union[AbstractSegment, Template]]]
                for l,e in self[i][1]:
                    if isinstance(e, Template) and len(e.base_segments) > pivot:
                        subcA.append((l,e))
                    else:
                        subcB.append((l,e))

                cLabel = self._mod_cluster_label(subcA, hasGT, f"{self[i][0].cluster_number}s0", "split")
                splitClusters.append( (cLabel, subcA) )

                cLabel = self._mod_cluster_label(subcB, hasGT, f"{self[i][0].cluster_number}s1", "split")
                splitClusters.append( (cLabel, subcB ) )
            else:
                splitClusters.append(self[i])
        self._clusters = splitClusters
        return splitClusters

    def merge_on_density(self):
        """Merge nearby (single-linked) clusters with very similar densities."""
        import warnings

        epsilonDensityThreshold = 0.01
        neighborDensityThreshold = 0.002

        # median values for the 1-nearest neighbor ("minimum" dissimilarity).
        minmedians = [numpy.median([self._distanceCalculator.neighbors(ce, self.cluster_elements(i))[1][1]
                                  for ce in self.cluster_elements(i)])
                    for i in self.cluster_indices]
        maxdists = [self.max_dist(i) for i in self.cluster_indices]

        trils = [self.tril_flat(i) for i in self.cluster_indices]
        cpDists = { (i, j): self._distanceCalculator.distances_subset(self.cluster_elements(i), self.cluster_elements(j))
            for i, j in combinations(self.cluster_indices, 2) }

        # In case of empty dissimilarities, the median may be requested from an empty list.
        #   This is no problem, thus ignore.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            vals = list()
            for i, j in combinations(self.cluster_indices, 2):
                # density in $\epsilon$-neighborhood around nearest points between similar clusters
                #   $\epsilon$-neighborhood: link segments (closest in two clusters) s_lc_ic_j
                #   d(s_lc_ic_j, s_k) <= $\epsilon$ for all (s_k in c_i) != s_lc_ic_j
                # the nearest points ("link segments") between the clusters
                coordmin = numpy.unravel_index(cpDists[(i, j)].argmin(), cpDists[(i, j)].shape)
                # index of the smaller cluster
                smallCluster = i if maxdists[i] < maxdists[j] else j
                # extent of the smaller cluster
                smallClusterExtent = maxdists[smallCluster]
                # density as median dissimilarity in $\epsilon$-neighborhood with smallClusterExtent as $\epsilon$
                dists2linki = numpy.delete(self.dc_sub_matrix(i)[coordmin[0]], coordmin[0])
                dists2linkj = numpy.delete(self.dc_sub_matrix(j)[coordmin[1]], coordmin[1])
                densityi = numpy.median(dists2linki[dists2linki <= smallClusterExtent / 2])
                densityj = numpy.median(dists2linkj[dists2linkj <= smallClusterExtent / 2])

                vals.append((
                    (i,j),                                # 0: indices tuple
                    trils[i].mean(), None, minmedians[i], # 1*, 2, 3*: of dissimilarities in cluster i
                    None,                                 # 4
                    trils[j].mean(), None, minmedians[j], # 5*, 6, 7*: of dissimilarities in cluster j
                    cpDists[(i, j)].min(),                # 8*: min of dissimilarities between i and j
                    None,                                 # 9
                    densityi,                             # 10*: density within epsilon around link segment in i
                    densityj                              # 11*: density within epsilon around link segment in j
                ))

        # merge cluster conditions: areVeryCloseBy and linkHasSimilarEpsilonDensity or areSomewhatCloseBy and haveSimilarDensity
        areVeryCloseBy =                [bool(v[8] < v[1] or v[8] < v[5]) for v in vals]
        linkHasSimilarEpsilonDensity =  [bool(abs(v[10] - v[11]) < epsilonDensityThreshold) for v in vals]
        # closer as the mean between both cluster's "densities" normalized to the extent of the cluster
        areSomewhatCloseBy =            [bool(v[8] < numpy.mean([v[3] / v[1], v[7] / v[5]])) for v in vals]
        haveSimilarDensity =            [bool(abs(v[3] - v[7]) < neighborDensityThreshold) for v in vals]

        # filter pairs of clusters to merge that
        #  areVeryCloseBy and linkHasSimilarEpsilonDensity
        #  or areSomewhatCloseBy and haveSimilarDensity
        toMerge = [
            ij[0] for ij, ca1, ca2, cb1, cb2 in
            zip(vals, areVeryCloseBy, linkHasSimilarEpsilonDensity, areSomewhatCloseBy, haveSimilarDensity)
            if ca1 and ca2 or cb1 and cb2
        ]

        # determine chains of merging candidates by graph analysis
        dracula = Graph()
        dracula.add_nodes_from(self.cluster_indices)
        dracula.add_edges_from(toMerge)
        connectedDracula = list(connected_components(dracula))

        # now actually merge
        mergedClusters = list()  # type: List[Tuple[ClusterLabel, List[Tuple[str, AbstractSegment]]]]
        for connected in connectedDracula:
            if len(connected) == 1:
                mergedClusters.append(self[next(iter(connected))])
            else:
                mc = list()  # type: List[Tuple[str, TypedSegment]]
                cnums = list()
                for cid in connected:
                    cnums.append(self[cid][0].cluster_number)
                    mc.extend(self[cid][1])

                cLabel = self._mod_cluster_label(mc,
                                               all(isinstance(seg, (TypedSegment, TypedTemplate)) for seg in mc),
                                               "+".join(cnums), "merged")
                mergedClusters.append( ( cLabel, mc ) )
        self._clusters = mergedClusters
        return mergedClusters

    # # # # # # # # # # # # # # # # # # # # # # # # # # #

    def tril_flat(self, i: int) -> numpy.ndarray:
        """
        :param i: cluster index
        :return: The values of the lower triangle of the dissimilarity matrix of the given cluster omitting the diagonal
            as a list.
        """
        return tril(self.dc_sub_matrix(i))

    def occurrences(self, i: int) -> List[int]:
        """
        Count distinct values in a cluster.

        You may put this list in a Counter:
        >>> from collections import Counter
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> from nemere.inference.templates import DelegatingDC
        >>> from nemere.validation.clusterInspector import SegmentClusterContainer
        >>> segments = generate_test_segments()
        >>> dc = DelegatingDC(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> someclusters = SegmentClusterContainer(dc)
        >>> someclusters.append(("Sample Cluster", list(("Some Type", s) for s in segments)))
        >>> cnt = Counter(someclusters.occurrences(0))
        >>> # noinspection PyUnresolvedReferences
        >>> sum(a*b for a,b in cnt.items()) == someclusters.occurrence_sum(0)
        True

        :param i: Cluster index
        :return: The numbers of occurrences of distinct values (not the values themselves!)
        """
        return [len(e.base_segments) if isinstance(e, Template) else 1 for e in self.cluster_elements(i)]

    def occurrence_sum(self, i: int):
        """
        The sum of occurrences equals the true number of segments including value duplicates.

        :param i: Cluster index
        :return: The sum of occurrences of all values.
        """
        return sum(self.occurrences(i))

    def occurrence_ln_percent_rank(self, i: int):
        """
        "%rank of ln(sum(occ))": is a measure of the occurrence and value diversity.
        The percent-rank (80% means that 80% of the scores in a are below the given score) for the occurrences
        with the score ln(#elements).

        :param i:
        :return: percent rank
        """
        lnsumocc = math.log(self.occurrence_sum(i))  # ln of amount of all values (also identical ones)
        return scipy.stats.percentileofscore(self.occurrences(i), lnsumocc)

    def distinct_values(self, i: int):
        """
        :param i: Cluster index
        :return: Number of differing values
        """
        return len(self.cluster_elements(i))

    def traverse_via_nearest(self, i: int):
        """
        Path through the cluster hopping from nearest neighbor to nearest neighbor that has not already been visited.
        All segments contained in the cluster with index i are visited this way.

        >>> from tabulate import tabulate
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> from nemere.inference.templates import DelegatingDC
        >>> from nemere.validation.clusterInspector import SegmentClusterContainer
        >>> segments = generate_test_segments()
        >>> dc = DelegatingDC(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> someclusters = SegmentClusterContainer(dc)
        >>> someclusters.append(("Sample Cluster", list(("Some Type", s) for s in segments)))
        >>> path = zip(*someclusters.traverse_via_nearest(0))
        >>> print(tabulate(path))
        ----------------------------------------------------------------  ---------
        MessageSegment 4 bytes at (0, 4): 00000000 | values: (0, 0, 0...  1
        MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...  0.125
        MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...  0.214355
        MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4)      0.111084
        MessageSegment 3 bytes at (0, 3): 010304 | values: (1, 3, 4)      0.367676
        MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4)           0.0714111
        MessageSegment 2 bytes at (0, 2): 0203 | values: (2, 3)           0.700684
        MessageSegment 3 bytes at (0, 3): 250545 | values: (37, 5, 69)    0.57666
        ----------------------------------------------------------------  ---------

        :param i: Cluster index
        :return: The path as a list of segments and the dissimilarities along this path
        """
        idxA, idxC, segA, segC = self.remotest_segments(i)
        distances = self.dc_sub_matrix(i)
        numpy.fill_diagonal(distances, numpy.nan)
        segmentReference = self.cluster_elements(i)
        if Counter(segmentReference).most_common(1)[0][1] > 1:
            raise ValueError("Duplicate element in cluster.")
        df = pandas.DataFrame(distances, index=segmentReference, columns=segmentReference)

        segB = segA
        path = [segA]
        distsAlongPath = list()
        while df.shape[0] > 1:
            nearest = df[segB].idxmin(0)
            path.append(nearest)
            distsAlongPath.append(df.at[segB, nearest])
            df.drop(segB, axis=0, inplace=True)
            df.drop(segB, axis=1, inplace=True)
            assert all(numpy.isnan(numpy.diag(df)))  # be sure we removed symmetrical
            segB = nearest
        return path, numpy.array(distsAlongPath)

    def max_dist(self, i: int):
        """
        :param i: Cluster index
        :return: The maximum dissimilarity between any two segments in cluster i.
        """
        if self.distinct_values(i) < 2:
            # If cluster contains only one template, we define the (maximum) dissimilarity to itself to be zero.
            #   (Less than 1 template/segment should not happen, but we handle it equally and do not fail,
            #   should it happen.)
            return 0
        dist = self.tril_flat(i)  # type: numpy.ndarray
        # noinspection PyArgumentList
        return dist.max()

    def remotest_segments(self, i: int):
        """
        Determine the segment with the maximum sum of dissimilarities to all other segments (A)
        and the segment farthest away from this (C).

        >>> from pprint import pprint
        >>> from tabulate import tabulate
        >>> from nemere.core.baseAlgorithms import generate_test_segments
        >>> from nemere.inference.templates import DistanceCalculator
        >>> from nemere.validation.clusterInspector import SegmentClusterCauldron
        >>> from nemere.inference.templates import DBSCANsegmentClusterer
        >>>
        >>> segments = generate_test_segments()
        >>> dc = DelegatingDC(segments)
        Calculated distances for 37 segment pairs in ... seconds.
        >>> clusterer = DBSCANsegmentClusterer(dc, segments)
        DBSCANsegmentClusterer: eps 0.476 autoconfigured (Kneedle on ECDF with S 0.8) from k 2
        >>> cauldron = SegmentClusterCauldron(clusterer, "DocTest")
        Clustering segments...
        DBSCAN epsilon: 0.476, minpts: 2
        1 clusters generated from 9 segments
        >>> listOfClusters = cauldron.clusters_of_unique_segments()
        >>> pprint(listOfClusters)
        [('DocTest (mixedamount bytes) DBSCAN eps 0.476 mpt 2',
          [(Cluster #00: 6 Seg.s ($d_{max}$=0.440, 2 3 4 bytes),
            [(None, MessageSegment 4 bytes at (0, 4): 01020304 | values: (1, 2, 3...),
             (None, MessageSegment 3 bytes at (0, 3): 010304 | values: (1, 3, 4)),
             (None, MessageSegment 2 bytes at (0, 2): 0203 | values: (2, 3)),
             (None, MessageSegment 3 bytes at (0, 3): 020304 | values: (2, 3, 4)),
             (None, MessageSegment 2 bytes at (0, 2): 0204 | values: (2, 4)),
             (None,
              MessageSegment 4 bytes at (0, 4): 03020304 | values: (3, 2, 3...)])])]
        >>> vals = list()
        >>> for i in range(len(cauldron.regular_clusters)):
        ...     idxA, idxC, segA, segC = cauldron.regular_clusters.remotest_segments(i)
        ...     cxDistances = cauldron.regular_clusters.dc_sub_matrix(i)
        ...     directAC = cxDistances[idxA, idxC]
        ...     vals.append((
        ...         cauldron.regular_clusters.cluster_label(i),
        ...         cauldron.regular_clusters.max_dist(i),
        ...         directAC,
        ...         cauldron.regular_clusters.max_dist(i) == directAC  # mostly but not always True
        ...     ))
        >>> print(tabulate(vals))
        ---------------------------------------------------  -------  -------  -
        Cluster #00: 6 Seg.s ($d_{max}$=0.440, 2 3 4 bytes)  0.44043  0.44043  1
        ---------------------------------------------------  -------  -------  -

        :param i: Cluster index
        :return: The two segments as MessageSegment and the index in the cluster elements list self.clusterElements(i).
        """
        distances = self.dc_sub_matrix(i)  # type: numpy.ndarray
        idxA = distances.sum(0).argmax()
        idxC = distances[idxA].argmax()
        segA = self.cluster_elements(i)[idxA]
        segC = self.cluster_elements(i)[idxC]
        return idxA, idxC, segA, segC

    def element_lengths(self, i: int) -> numpy.ndarray:
        """
        :param i: Cluster index.
        :return: The lengths in bytes of the elements in cluster i.
        """
        segLens = numpy.array(list({e.length for e in self.cluster_elements(i)}))
        return segLens

    def char_segment_count(self, i: int):
        """
        :param i: Cluster index.
        :return: Number of character segments in cluster i.
        """
        return len(filter_chars(self.cluster_elements(i)))

    @staticmethod
    def most_frequent_types(cluster: List[Tuple[str, TypedSegment]]):
        """
        :param cluster: Cluster as a list of labels and typed segments.
        :return: Sorted list of the most frequent types extraced from the element labels.
        """
        segLabelExtractor = re.compile(r"(\w*): (\d*) Seg.s")
        allLabels = {l for l,e in cluster}
        typeStats = [next(segLabelExtractor.finditer(l)).groups() for l in allLabels]
        mostFrequentTypes = sorted(((ftype, int(tsegs)) for ftype, tsegs in typeStats),
                                   key=lambda x: -x[1])
        return mostFrequentTypes

    def distances_sorted_by_largest_extent(self, i: int):
        """
        :param i: Cluster index.
        :return: Dissimilarities of all elements in the cluster with index i
            sorted by the dissimilarity from the remotest segment in the cluster.
        """
        smi = self.dc_sub_matrix(i)
        dfari = smi[self.remotest_segments(i)[0]]
        cmi = self.cluster_elements(i)
        idxi = sorted(range(len(cmi)), key=lambda x: dfari[x])
        sfari = [cmi[e] for e in idxi]
        return self._distanceCalculator.distances_subset(sfari)

    def trace_mean_diff(self, i: int):
        """
        Difference of the first and the mean of all other diffs of all $k$-traces (sums of the
            $k$th superdiagonals) of the sorted dissimilarity matrix for the segments in this cluster.
            It is sorted by the dissimilarity from the remotest segment in the cluster.

        :param i: Cluster index.
        :return: Dissimilarity difference value.
        """
        #
        #
        sortedSMi = self.distances_sorted_by_largest_extent(i)
        trMeans = [sortedSMi.trace(k) / (sortedSMi.shape[0] - k) for k in range(sortedSMi.shape[0])]
        return trMeans[1] / numpy.diff(trMeans[1:]).mean()
        # plt.pcolormesh(sortedSMi)
        # plt.title(cauldron.regularClusters.clusterLabel(i))
        # plt.show()
        # print(cauldron.regularClusters.clusterLabel(i))

    # # # # # # # # # # # # # # # # # # # # # # # # # # #

    def shape_indicators(self, i: int):
        """
        Heuristic indicators of whether the cluster with index i is linear-chain or chaotic/globular-blob shaped.

        The heuristics are:
        * indiLinear1: indicates a probable linear chain if the dissimilarities along one path through the cluster
            are less than the maximum of all dissimilarities multiplied with the path length through the cluster.
        * indiLinear3: indicates a probable linear chain if the ratio between
            the standard deviation of all dissimilarities and the standard deviation of dissimilarities along a path
            through the cluster is below the threshold `_il3t`.
        indiChaotic: indicates a probable blob/chaotic cluster if the dissimilarities along one path through the cluster
            are greater than the maximum of all dissimilarities multiplied with the path length through the cluster.

        :param i: Cluster index.
        :return: Tuple of three Boolean indicators. The two first for linear chained, the third for chaotic.
        """
        path, distsAlongPath = self.traverse_via_nearest(i)
        maxD = self.max_dist(i)
        distList = self.tril_flat(i)

        # deal with extreme outliers for indiLinear3
        distMask = distList < numpy.percentile(distList, type(self)._il3q)
        diapMask = distsAlongPath < numpy.percentile(distsAlongPath, type(self)._il3q)
        # standard deviation of all dissimilarities without extreme outliers (outside 99-percentile)
        distStdwoO = numpy.std(distList[distMask], dtype=numpy.float64)
        # standard deviation of dissimilarities along path without extreme outliers (outside 99-percentile)
        diapStdwoO = numpy.std(distsAlongPath[diapMask], dtype=numpy.float64)

        indiLinear1 = bool(sum(distsAlongPath) < maxD * math.log(len(path)))  # indicates probable linear chain
        indiLinear3 = bool(diapStdwoO / distStdwoO < type(self)._il3t)  # indicates probable linear chain
        indiChaotic = bool(sum(distsAlongPath) > maxD * 1.2 * math.log(len(path)))  # indicates probable blob/chaotic cluster

        return indiLinear1, indiLinear3, indiChaotic

    def indi_linear1(self, i: int):
        """
        One of multiple heuristic indicators of whether the cluster with index i is linear-chain shaped.
        see `self.shapeIndicators()`

        :param i: Cluster index.
        :return: True if the heuristic indicates a linear-chain shaped cluster, False otherwise.
        """
        return self.shape_indicators(i)[0]

    def indi_linear3(self, i: int):
        """
        One of multiple heuristic indicators of whether the cluster with index i is linear-chain shaped.
        see `self.shapeIndicators()`

        :param i: Cluster index.
        :return: True if the heuristic indicates a linear-chain shaped cluster, False otherwise.
        """
        return self.shape_indicators(i)[1]

    def indi_linear4(self, i: int):
        """
        One of multiple heuristic indicators of whether the cluster with index i is linear-chain shaped.
        Checks whether the difference of the first and the mean of all other diffs of all $k$-traces
        are below threshold `self._il4t`.

        :param i: Cluster index.
        :return: True if the heuristic indicates a linear-chain shaped cluster, False otherwise.
        """
        return self.trace_mean_diff(i) < self._il4t

    def indi_chaotic(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i is chaotic/globular-blob shaped.
        see `self.shapeIndicators()`

        :param i: Cluster index.
        :return: True if the heuristic indicates a chaotic/globular-blob shaped cluster, False otherwise.
        """
        return self.shape_indicators(i)[2]

    def is_addr(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i contains address fields.

        :param i: Cluster index.
        :return: True if the heuristic indicates the named field types to be prevalent in the cluster i,
            False otherwise.
        """
        return self.occurrence_ln_percent_rank(i) < 35
            # don't care about shape
            #  and self.shapeIndicators(i)[1:] == (True, False)  # don't care about indicator 1

    def is_sequence(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i contains sequential numbering fields.

        :param i: Cluster index.
        :return: True if the heuristic indicates the named field types to be prevalent in the cluster i,
            False otherwise.
        """
        return 70 <= self.occurrence_ln_percent_rank(i) <= 92.5 \
               and self.indi_linear4(i) == True and self.indi_chaotic(i) == False

    def is_id_flags_int(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i contains identifier, flags, or arbitrary integer fields.

        :param i: Cluster index.
        :return: True if the heuristic indicates the named field types to be prevalent in the cluster i,
            False otherwise.
        """
        return self.occurrence_ln_percent_rank(i) > 85 \
               and all(2 <= self.element_lengths(i)) and all(self.element_lengths(i) <= 4)

    def is_timestamp(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i contains timestamp fields.

        :param i: Cluster index.
        :return: True if the heuristic indicates the named field types to be prevalent in the cluster i,
            False otherwise.
        """
        return self.occurrence_ln_percent_rank(i) > 95 \
               and self.indi_linear4(i) == False and self.indi_chaotic(i) == True \
               and all(3 <= self.element_lengths(i)) and all(self.element_lengths(i) <= 8)

    def is_payload(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i contains payload fields.
        Currently only considers character sequences as payload.

        :param i: Cluster index.
        :return: True if the heuristic indicates the named field types to be prevalent in the cluster i,
            False otherwise.
        """
        # CHARS        [ or (BYTES > 8) ]
        return self.char_segment_count(i) / len(self.cluster_elements(i)) > .80 # \
               # or all(self.elementLengths(i) > 8)

    def is_pad(self, i: int):
        """
        Heuristic indicator of whether the cluster with index i contains padding fields.

        :param i: Cluster index.
        :return: True if the heuristic indicates the named field types to be prevalent in the cluster i,
            False otherwise.
        """
        valCnt = Counter(chain.from_iterable(e.values for e in self.cluster_elements(i)))
        mcVal, mcCnt = valCnt.most_common(1)[0]
        # most common is null byte and nulls are almost the exclusive content
        return mcVal == 0 and mcCnt / sum(valCnt.values()) > .95

    @property
    def cluster_indices(self):
        """
        :return: Range of all valid cluster indices in this container.
        """
        return range(len(self))

    def semantic_type_hypotheses(self):
        """
        :return: String value of the most probably field type according to the heuristic about the semantics
            of the fields in the clusters of this container.
            A dict of indices mapped to the semantic hypthesis for the respective cluster
        """
        hypo = dict()
        for i in self.cluster_indices:
            if self.is_pad(i):
                hypo[i] = "pad"
            elif self.distinct_values(i) <= 3:
                hypo[i] = None          # Flags/Addresses? see singular cluster rules for flags/id/addr
            elif self.is_payload(i):     # prio 0
                hypo[i] = "payload"
            elif self.is_timestamp(i):   # prio 2 (swapped to 1)
                hypo[i] = "timestamp"
            elif self.is_id_flags_int(i):  # prio 1 (swapped to 2)
                hypo[i] = "id/flags/int"
            elif self.is_sequence(i):    # prio 3
                hypo[i] = "addr/seq"  # "sequence"  TODO try to use distribution of values (equally distributed dissimilarities?)
            elif self.is_addr(i):        # prio 4
                hypo[i] = "addr/seq"  # "addr"
            else:
                hypo[i] = None
        return hypo


class SegmentClusters(SegmentClusterContainer):
    """
    Extension of the container for clusters of unique segments with further kinds of cluster properties to be evaluated.
    This may support future work to identify semnatics of field types and thus also contains a number of helper
    functions to plot and print cluster properties, representations, and hypothesis statistics.
    """

    def plot_distances(self, i: int, specimens: SpecimenLoader, comparator=None, report_folder: str = None):
        """
        Plot the dissimilarities between all segments of the given cluster in this container as Topology Plots.

        :param i: Cluster index.
        :param specimens: SpecimenLoader object to determine the source of the data
            for retaining the correct link to the evaluated trace.
        :param comparator: Compare to ground truth, if available.
        :param report_folder: Optional output directory for the saved figure.
        """
        if len(self.cluster_elements(i)) < 2:
            print("Too few elements to plot in", self.cluster_label(i), "Ignoring it.")
            return
        dists = self.dc_sub_matrix(i)
        postfix = ""
        fnLabels = None
        if comparator:
            fnLabels = [set([comparator.lookup_field(bs)[1] for bs in seg.base_segments]
                            if isinstance(seg, Template) else [comparator.lookup_field(seg)[1]]) for seg in dists]
            fnLabels = [next(iter(fl)) if len(fl) == 1 else repr(fl)[1:-1].replace("'", "") for fl in fnLabels]
            postfix = "-fnLabeled"
        sdp = DistancesPlotter(specimens, f"distances-cluster{i}" + postfix, False)
        if comparator:
            sdp.plot_manifold_distances(self.cluster_elements(i), dists, numpy.array(fnLabels))
        else:
            idxA, idxC, segA, segC = self.remotest_segments(i)
            labels = [None]*len(self.cluster_elements(i))
            labels[idxA] = "A"
            labels[idxC] = "C"
            sdp.plot_manifold_distances(self.cluster_elements(i), dists, numpy.array(labels))
        sdp.axes_flat[1].set_title(self.cluster_label(i))
        if report_folder is not None:
            os.makedirs(report_folder, exist_ok=True)
        sdp.write_or_show_figure(plotfolder=report_folder)

    def plot_distributions(self, specimens: SpecimenLoader):
        """
        Plot the dissimilarity distribution density per cluster in this container.

        :param specimens: SpecimenLoader object to determine the source of the data
            for retaining the correct link to the evaluated trace.
        """
        plotTitle = "Distances Distribution Density per Cluster"
        mmp = MultiMessagePlotter(specimens, plotTitle, math.ceil(len(self)))
        subTitles = list()
        # spn: sub plot number, clu: cluster
        for spn in range(len(self)):
            cl = self.cluster_label(spn)
            subTitles.append(cl)

            dist = self.tril_flat(spn)
            cnts, bins, _ = mmp.axes[spn].hist(dist, bins=30)
            # mmp.axes[spn].legend()

            mu, sigma = scipy.stats.norm.fit(dist)
            bestfit = scipy.stats.norm.pdf(bins, mu, sigma)
            yscale = sum(cnts) / sum(bestfit)
            mmp.axes[spn].plot(bins, bestfit*yscale)
        mmp.name_each_ax(subTitles)
        mmp.write_or_show_figure()

    def plot_principal_components(self, specimens: SpecimenLoader, sampleSize=None):
        """
        Print up to the first ten eigenvalues of the covariance matrix of the dissimilarities per cluster.

        :param specimens: For instantiating the plotter class and thus to determine the source of the data
            for retaining the correct link to the evaluated trace.
        :param sampleSize: If not None, enforce comparable results by random subsampling of clusters to
            sampleSize and ignoring smaller clusters.
        """
        plotTitle = "Eigenvalues per Cluster"
        mmp = MultiMessagePlotter(specimens, plotTitle, math.ceil(len(self)))
        subTitles = list()
        vals = list()
        for i in range(len(self)):
            cl = self.cluster_label(i)
            subTitles.append(cl)
            if sampleSize is not None:
                if len(self.cluster_elements(i)) < sampleSize:
                    print("Ignoring cluster", cl, "with element count", len(self.cluster_elements(i)))
                    continue
                dists = self._distanceCalculator.distances_subset(
                    numpy.random.choice(self.cluster_elements(i), sampleSize, False))
            else:
                dists = self.dc_sub_matrix(i)
            cov = numpy.cov(dists)
            eigenValuesAndVectors = numpy.linalg.eigh(cov)
            vals.append((cl, *eigenValuesAndVectors[0][10::-1]))
            mmp.plot_to_subfig(i, eigenValuesAndVectors[0][10::-1])
        print(tabulate(vals))
        mmp.name_each_ax(subTitles)
        mmp.write_or_show_figure()

    def shapiro(self, i: int):
        """
        Perform the Shapiro-Wilk test for normality on cluster i.

        Result: Probably no test for normal distribution will work. Clusters with few elements tend to become false
        positives while in any case the densities in the histograms will be truncated at 0 and the cluster "boundary".

        :param i: Cluster index.
        :return: True if the Shapiro-Wilk test passes, False otherwise.
        """
        dists = self.tril_flat(i)
        subsDists = numpy.random.choice(dists, 5000, False) if len(dists) > 5000 else dists
        # noinspection PyUnresolvedReferences
        return scipy.stats.shapiro(subsDists)[1] > 0.05

    def skewedness(self, i: int):
        """
        Calculate a measure for the skewedness of the given cluster cluster.
        The used skewedness measure is `(mode - mean)/stdev`.

        :param i: Cluster index.
        :return: Tuple of mode, median, mean, standard deviation, and skewedness
            calculated from the dissimilarities in the cluster i.
        """
        dists = self.tril_flat(i)
        # noinspection PyUnresolvedReferences
        mode = scipy.stats.mode(dists).mode[0]
        median = numpy.median(dists)
        mean = numpy.mean(dists)
        stdev = numpy.std(dists)
        skn = (mode - median) / stdev
        return mode, median, mean, stdev, skn

    def occurrence_percentile(self, i: int, q=95):
        """
        Percentile with the given q of the value occurrence frequencies in cluster i.

        :param i: Cluster index.
        :param q: Quantile.
        :return: The percentile value.
        """
        return numpy.percentile(numpy.array(self.occurrences(i)), q)

    def eig_eigw(self, i: int, rank=1):
        """
        Deprecated.

        :param i: Cluster index.
        :return: Direct eigenvalues up to rank.
        """
        dists = self.dc_sub_matrix(i)
        return numpy.absolute(scipy.linalg.eigh(dists)[0])[:rank]

    def eig_has_direction(self, i: int):
        """
        Deprecated.

        :param i: Cluster index.
        :return: True if given cluster with index i has a "direction" in terms of a "significantly large"
            first eigenvalue relative to the maximal dissimilarity.
        """
        dirFactThresh = 5
        ew = self.eig_eigw(i,2)
        # ew0diff1 = ew[0] > 2 * ev[1]  # this distinguishes nothing helpful
        ew0snf = ew[0] > dirFactThresh * self.max_dist(i)
        return ew0snf # and ew0diff1

    def pc_percentile(self, i: int, q=85):
        """
        Percentile with the given q of the principle component scores (eigenvalues)
        of the covariance matrix of cluster with index i.

        :param i: Cluster index.
        :param q: Quantile.
        :return: The percentile value.
        """
        dists = self.dc_sub_matrix(i)
        cov = numpy.cov(dists)
        eigenValuesAndVectors = numpy.linalg.eigh(cov)
        return numpy.percentile(eigenValuesAndVectors[0], q)

    def pc_stats(self, i: int, q=95):
        """
        Set of principle component statistics for cluster i including the percentile of princile component scores
        for the given quantile q.
        Useful for checking the three-sigma rule of thumb with quantiles: 68–**95**–99.7.

        :param i: Cluster index.
        :param q: Quantile.
        :return: Tuple of
            * The cluster label,
            * ratio of the sum of the first two and the last two scores (eigenvalues),
            * the percentile of the scores above of the given quantile q,
            * the sum of scores above of the given quantile q,
            * the variance of dissimilarities concentrated on first PCs,
            * and the number of differing values in the cluster i.
        """
        eigenValuesAndVectors = numpy.linalg.eigh(numpy.cov(self.dc_sub_matrix(i)))
        p95 = self.pc_percentile(i, q)
        pcS = sum(eigenValuesAndVectors[0] > p95)  # larger 1: "has extent"
        return (
            self.cluster_label(i),
            sum(eigenValuesAndVectors[0][:-2]) / sum(eigenValuesAndVectors[0][-2:]),
            p95,
            pcS,
            pcS / self.distinct_values(i),  # value > 0.1: ratio of significant PCs among all components,
            # works as indicator for shape in nbns, not for smb
            # interpretation: variance of dissimilarities concentrated on first PCs.
            self.distinct_values(i)
        )

    def entropy(self, i: int):
        """Not implemented."""
        raise NotImplementedError()

    def ecdf(self, i: int):
        """
        :param i: Cluster index.
        :return: The empirical cummulative distribution function of the cluster i.
        """
        dist = self.tril_flat(i)  # type: numpy.ndarray
        return ecdf(list(dist))

    def plot_ecdfs(self, specimens: SpecimenLoader):
        """
        Plot the empirical cummulative distribution function of the cluster i.

        :param specimens: SpecimenLoader object to determine the source of the data
            for retaining the correct link to the evaluated trace.
        """
        plotTitle = "Empirical Cumulated Distribution Function per Cluster"
        mmp = MultiMessagePlotter(specimens, plotTitle, math.ceil(len(self)))
        subTitles = list()
        for spn in range(len(self)):
            cl = self.cluster_label(spn)
            print(cl)
            subTitles.append(cl)

            ecdValues = self.ecdf(spn)
            mmp.axes[spn].plot(*ecdValues)
        mmp.name_each_ax(subTitles)
        mmp.write_or_show_figure()

    def triangular_distances(self, i: int):
        """
        Evaluate triangle inequality for the remotest elements in the given cluster.

        :param i: Cluster index.
        :return: Values of how much longer the detour over any B is than the direct path A--C in the cluster i.
        """
        idxA, idxC, segA, segC = self.remotest_segments(i)
        distances = self.dc_sub_matrix(i)
        directAC = distances[idxA,idxC]

        viaB = distances[idxA] + distances[idxC]
        assert viaB[idxA] == directAC  # this is path A--A--C
        assert viaB[idxC] == directAC  # this is path A--C--C
        viaB[idxC] = numpy.nan
        viaB[idxA] = numpy.nan

        detourB = viaB - directAC  # how much longer than the direct path A--C are we for each B?
        return detourB
        # TODO how to compare to a single threshold (as a tuned parameter)?

    def shape_stats(self, filechecker: StartupFilecheck, doPrint=False, output_dir: str = None):
        """
        Collects the different shape statistics that are the basis for sematic heuristics
        of the clusters in this container. Writes the cluster shape statistics to a CSV and returns it as a list.

        :param filechecker: Use the filechecker class to determine a suitable report folder to write the CSV to.
        :param doPrint: Flag to request the statistics table to be printed to the console in addition.
        :param output_dir: Optional override directory (defaults to ``filechecker.reportFullPath``).
        :return: The statistics as multi-dimensional list.
        """
        """filechecker.pcapstrippedname"""
        from tabulate import tabulate
        import csv

        vals = list()
        for i in range(len(self)):
            if self.distinct_values(i) < 2:
                print("Omit cluster with less than two elements", self.cluster_label(i), "(id/flags?)")
                continue

            idxA, idxC, segA, segC = self.remotest_segments(i)
            path, distsAlongPath = self.traverse_via_nearest(i)
            maxD = self.max_dist(i)
            distList = self.tril_flat(i)

            # deal with extreme outliers for indiLinear3
            distMask = distList < numpy.percentile(distList, type(self)._il3q)
            diapMask = distsAlongPath < numpy.percentile(distsAlongPath, type(self)._il3q)
            # standard deviation of all dissimilarities without extreme outliers (outside 99-percentile)
            distStdwoO = numpy.std(distList[distMask], dtype=numpy.float64)
            # standard deviation of dissimilarities along path without extreme outliers (outside 99-percentile)
            diapStdwoO = numpy.std(distsAlongPath[diapMask], dtype=numpy.float64)

            # indicates probable linear chain
            indiLinear1 = bool(sum(distsAlongPath) < maxD * math.log(len(path)))
            # (indicates probable linear chain)
            indiLinear2 = bool(path.index(segC) / len(path) > .9)
            # indicates probable linear chain
            indiLinear3 = bool(diapStdwoO / distStdwoO < type(self)._il3t)
            # indicates probable blob/chaotic cluster
            indiChaotic = bool(sum(distsAlongPath) > maxD * 1.2 * math.log(len(path)))
            # everything else: probable non-linear (multi-linear) substructure
            assert self.shape_indicators(i) == (indiLinear1, indiLinear3, indiChaotic)

            # shorter float can cause "RuntimeWarning: overflow encountered in reduce" for large clusters
            distStd = numpy.std(distList, dtype=numpy.float64)
            diapStd = numpy.std(distsAlongPath, dtype=numpy.float64)

            # collect statistics
            vals.append((
                self.cluster_label(i),
                numpy.mean(distList),
                distStd,
                maxD,
                sum(distsAlongPath),
                sum(distsAlongPath) - maxD,
                path.index(segC),
                len(path),
                numpy.mean(distsAlongPath),
                diapStd,
                numpy.percentile(distsAlongPath, 95),
                diapStdwoO,
                distStdwoO,
                self.trace_mean_diff(i),

                indiLinear1,
                indiLinear2,
                indiLinear3,
                self.indi_linear4(i),
                indiChaotic,

                math.log(self.occurrence_sum(i)),
                self.occurrence_ln_percent_rank(i),
                self.occurrence_percentile(i),
                numpy.std(self.occurrences(i)),
                numpy.median(self.occurrences(i)),
                self.distinct_values(i),
            ))
        headers = [
            "cluster", "meanDist", "stdDist", "maxDist", "distsAlongPath", "detour", "segCinPath", "pathLength",
            "mean(distsAlongPath)", "std(distsAlongPath)", "percentile(distsAlongPath, 95)", "distStdwoO", "diapStdwoO",
            "traceMeanDiff",
            "indiLinear1", "indiLinear2", "indiLinear3", "indiLinear4", "indiChaotic",
            "lnOccSum", "lnOccPercRank", "95percentile", "occStd", "occMedian", "distinctV" ]
        if doPrint:
            print(tabulate(vals, headers=headers))
        from os.path import join
        target_dir = output_dir if output_dir is not None else filechecker.report_full_path
        os.makedirs(target_dir, exist_ok=True)
        reportFile = join(target_dir, "shapeStats-" + filechecker.pcapstrippedname + ".csv")
        print("Write cluster shape statistics to", reportFile)
        with open(reportFile, 'a', newline='') as csvfile:
            statisticscsv = csv.writer(csvfile)
            statisticscsv.writerow(headers)
            statisticscsv.writerows(vals)
        return vals

    def routing_path(self, i: int):
        """Not implemented."""
        raise NotImplementedError("Find a routing algorithm to find the shortest path from the most distant elements.")

    def linked_clusters_stats(self):
        """
        Determine nearby (single-linked) clusters with very similar densities to evaluate
        the criteria used to merge clusters.
        The actual merging is performed by function `SegmentClusterContainer.mergeOnDensity()`

        :return: The values used to determine whether to merge clusters.
        """
        # median values for the 1-nearest neighbor ("minimum" dissimilarity).
        minmedians = [numpy.median([self._distanceCalculator.neighbors(ce, self.cluster_elements(i))[1][1]
                                  for ce in self.cluster_elements(i)])
                    for i in self.cluster_indices]
        # minmeans = [numpy.mean([self._distanceCalculator.neighbors(ce, self.clusterElements(i))[1][1]
        #                         for ce in self.clusterElements(i)])
        #             for i in self.clusterIndices()]
        maxdists = [self.max_dist(i) for i in self.cluster_indices]

        trils = [self.tril_flat(i) for i in self.cluster_indices]
        cpDists = { (i, j): self._distanceCalculator.distances_subset(self.cluster_elements(i), self.cluster_elements(j))
            for i, j in combinations(self.cluster_indices, 2) }
        # plt.plot(*ecdf(next(iter(cpDists.values())).flat))

        vals = list()
        for i, j in combinations(self.cluster_indices, 2):
            # density in $\epsilon$-neighborhood around nearest points between similar clusters
            #   $\epsilon$-neighborhood: link segments (closest in two clusters) s_lc_ic_j
            #   d(s_lc_ic_j, s_k) <= $\epsilon$ for all (s_k in c_i) != s_lc_ic_j
            # the nearest points between the clusters
            coordmin = numpy.unravel_index(cpDists[(i, j)].argmin(), cpDists[(i, j)].shape)
            # index of the smaller cluster
            smallCluster = i if maxdists[i] < maxdists[j] else j
            # extent of the smaller cluster
            smallClusterExtent = maxdists[smallCluster]
            # density as median dissimilarities in $\epsilon$-neighborhood with smallClusterExtent as $\epsilon$
            dists2linki = numpy.delete(self.dc_sub_matrix(i)[coordmin[0]], coordmin[0])
            dists2linkj = numpy.delete(self.dc_sub_matrix(j)[coordmin[1]], coordmin[1])
            densityi = numpy.median(dists2linki[dists2linki <= smallClusterExtent / 2])
            densityj = numpy.median(dists2linkj[dists2linkj <= smallClusterExtent / 2])

            trili = trils[i]
            trilj = trils[j]
            vals.append((
                self.cluster_label(i),                       # 0
                trili.mean(), trili.std(), minmedians[i],   # 1, 2, 3
                self.cluster_label(j),                       # 4
                trilj.mean(), trilj.std(), minmedians[j],   # 5, 6, 7
                cpDists[(i, j)].min(),                      # 8
                cpDists[(i, j)].max(),                      # 9
                densityi,                                   # 10
                densityj                                    # 11
            ))

        # merge cluster condition!! working on nbns with no FP!
        areVeryCloseBy = [bool(v[8] < v[1] or v[8] < v[5]) for v in vals]
        linkHasSimilarEpsilonDensity = [bool(abs(v[10] - v[11]) < 0.01) for v in vals]
        # closer as the mean between both cluster's "densities" normalized to the extent of the cluster
        areSomewhatCloseBy = [bool(v[8] < numpy.mean([v[3] / v[1], v[7] / v[5]])) for v in vals]
        haveSimilarDensity = [bool(abs(v[3] - v[7]) < 0.002) for v in vals]

        print(tabulate([
            ( *v, areVeryCloseBy[ij], linkHasSimilarEpsilonDensity[ij],
              areSomewhatCloseBy[ij], haveSimilarDensity[ij] ) for ij, v in enumerate(vals)]))
        # works with test traces:
        #  nbns! smb!
        #  dhcp: no! => + linkHasSimilarEpsilonDensity
        #  dns!
        #  ntp!
        return vals
