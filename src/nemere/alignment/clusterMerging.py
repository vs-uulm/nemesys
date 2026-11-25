from itertools import chain, combinations, compress
from typing import Iterable, Dict, List, Tuple, Union
import numpy

from sklearn.cluster import DBSCAN
from networkx import Graph
from networkx.algorithms.components.connected import connected_components

from nemere.inference.templates import DistanceCalculator, Template
from nemere.alignment.hirschbergAlignSegments import HirschbergOnSegmentSimilarity
from nemere.inference.segments import MessageSegment
from nemere.core.message import AbstractMessage



debug = False


class ClusterAligner(object):
    FC_DYN = b"DYNAMIC"
    FC_GAP = "GAP"

    def __init__(self, alignedClusters: Dict[int, List], distance_calc: DistanceCalculator):
        self.aligned_clusters = alignedClusters
        self.distance_calc = distance_calc

    def _pair_similarity(self, field_class_a: Union[Template, MessageSegment],
                        field_class_b: Union[Template, MessageSegment],
                        distance_calc: DistanceCalculator = None) -> float:
        """
        Calculate symmetric similarity between two field classes (Templates or MessageSegments).
        Guarantees metric symmetry: _pair_similarity(A, B) == _pair_similarity(B, A).

        :param field_class_a: First field class (Template or MessageSegment)
        :param field_class_b: Second field class (Template or MessageSegment)
        :param distance_calc: Optional DistanceCalculator instance; defaults to self.distance_calc.
        :return: Symmetric similarity score between 0.0 and 1.0.
        """
        calc = distance_calc if distance_calc is not None else self.distance_calc
        if isinstance(field_class_a, Template) and isinstance(field_class_b, Template):
            if field_class_a == field_class_b:
                return 1.0
            # Symmetrize DYN-DYN similarity: (sim(A, B) + sim(B, A)) / 2.0
            sim_a_to_b = 1.0 - 0.4 * field_class_b.dist_to_nearest(field_class_a.base_segments, calc)
            sim_b_to_a = 1.0 - 0.4 * field_class_a.dist_to_nearest(field_class_b.base_segments, calc)
            return float((sim_a_to_b + sim_b_to_a) / 2.0)
        elif isinstance(field_class_a, Template) and isinstance(field_class_b, MessageSegment):
            weight = 0.6 if set(field_class_b.bytes) != {0} else 0.1
            return float(1.0 - field_class_a.dist_to_nearest(field_class_b, calc) * weight)
        elif isinstance(field_class_b, Template) and isinstance(field_class_a, MessageSegment):
            weight = 0.6 if set(field_class_a.bytes) != {0} else 0.1
            return float(1.0 - field_class_b.dist_to_nearest(field_class_a, calc) * weight)
        elif isinstance(field_class_a, MessageSegment) and isinstance(field_class_b, MessageSegment):
            weight = 0.4 if (set(field_class_a.bytes) != {0} or set(field_class_b.bytes) != {0}) else 0.1
            return float(1.0 - calc.pair_distance(field_class_a, field_class_b) * weight)
        return 0.0

    def generate_hirsch(self, mmg=(0, -1, 5)):
        """Generate Hirschberg aligner on symmetric field class similarity matrix."""
        aligned_fields = {
            cluster_id: [field for field in zip(*cluster_elements)]
            for cluster_id, cluster_elements in self.aligned_clusters.items()
            if cluster_id != -1
        }
        static_dynamic_fields = dict()
        for cluster_id, aligned_field_list in aligned_fields.items():
            static_dynamic_fields[cluster_id] = list()
            for field_values in aligned_field_list:
                non_gap_values = [val for val in field_values if val is not None]
                # if len(non_gap_values) < len(field_values): there are GAPs in there
                if all([val.bytes == non_gap_values[0].bytes for val in non_gap_values]):
                    # This leaves only an example in the field list:
                    # The association to the original message is lost for the other segments in this field!
                    static_dynamic_fields[cluster_id].append(non_gap_values[0])
                else:
                    dynamic_template = Template(tuple(ClusterMerger.FC_DYN), non_gap_values)
                    dynamic_template.medoid = self.distance_calc.find_medoid(dynamic_template.base_segments)
                    static_dynamic_fields[cluster_id].append(dynamic_template)
        # generate a similarity matrix for field-classes (static-dynamic)
        static_dynamic_values = list(set(chain.from_iterable(static_dynamic_fields.values())))

        field_class_sim_matrix = numpy.array([[
            self._pair_similarity(field_class_a, field_class_b)
            for field_class_b in static_dynamic_values] for field_class_a in static_dynamic_values])

        field_class_hirschberg = HirschbergOnSegmentSimilarity(field_class_sim_matrix, *mmg)
        return field_class_hirschberg, static_dynamic_fields, static_dynamic_values

    @staticmethod
    def print_should_merge(connectedClusters: Iterable[Iterable[int]], clusterStats):
        print("connected:", connectedClusters)

        print("should merge:")
        # identify over-specified clusters and list which ones ideally would be merged:
        cluster_most_freq_stats = {stats[1]: [] for stats in clusterStats if stats is not None}
        # 'cluster_label', 'most_freq_type', 'precision', 'recall', 'cluster_size'
        for stats in clusterStats:
            if stats is None:
                continue
            cluster_label, most_freq_type, precision, recall, cluster_size = stats
            cluster_most_freq_stats[most_freq_type].append((cluster_label, precision))
        overspecific_clusters = {
            most_freq_type: stat for most_freq_type, stat in cluster_most_freq_stats.items() if len(stat) > 1
        }
        super_clusters = list()
        for most_freq_type, stat in overspecific_clusters.items():
            super_cluster = [str(label) if precision > 0.5 else "[{}]".format(label) for label, precision in stat]
            super_clusters.append(super_cluster)
            print("    \"{}\"  ({})".format(most_freq_type, ", ".join(super_cluster)))

        print("missed clusters for merge:")
        missed_merges = [[cluster_entry[0] for cluster_entry in cluster_group] for cluster_group in overspecific_clusters.values()]
        merge_candidates = [element for cluster_chain in connectedClusters for element in cluster_chain]
        for sub_cluster in missed_merges:
            for elem_idx, cluster_element in reversed(list(enumerate(sub_cluster))):
                if cluster_element in merge_candidates:
                    del sub_cluster[elem_idx]
        print(missed_merges)
        print()

        return missed_merges


class ClusterMerger(ClusterAligner):

    def __init__(self, alignedClusters: Dict[int, List], distance_calc: DistanceCalculator,
                 messageTuplesClusters: Dict[int, List[Tuple[MessageSegment]]],
                 mismatchGrace: float = 0.2,
                 chainMergeRatio: float = 0.66,
                 maxGapRatio: float = 0.4,
                 dynStaDistThreshold: float = 0.7,
                 staMismatchDistThreshold: float = 0.1,
                 mmg: Tuple[int, int, int] = (0, -1, 5)):
        super().__init__(alignedClusters, distance_calc)
        self.message_tuples_clusters = messageTuplesClusters
        self.mismatch_grace = mismatchGrace
        self.chain_merge_ratio = chainMergeRatio
        self.max_gap_ratio = maxGapRatio
        self.dyn_sta_dist_threshold = dynStaDistThreshold
        self.sta_mismatch_dist_threshold = staMismatchDistThreshold
        self.mmg = mmg

    # # # # # # # # # # # # # # # # # # #
    # An experimentation protocol for design decisions exists!
    # # # # # # # # # # # # # # # # # # #
    def _align_field_classes(self, mmg=None):
        if mmg is None:
            mmg = self.mmg
        field_class_hirschberg, static_dynamic_fields, static_dynamic_values = self.generate_hirsch(mmg)

        field_class_to_index = {field_class: idx for idx, field_class in enumerate(static_dynamic_values)}
        cluster_field_indices = {
            cluster_id: [field_class_to_index[field_class] for field_class in field_classes]
            for cluster_id, field_classes in static_dynamic_fields.items()
        }

        cluster_pairs = combinations(static_dynamic_fields.keys(), 2)
        aligned_field_class_indices = {
            (cluster_a, cluster_b): field_class_hirschberg.align(
                cluster_field_indices[cluster_a], cluster_field_indices[cluster_b]
            )
            for cluster_a, cluster_b in cluster_pairs
        }
        aligned_field_classes = {
            cluster_pair: (
                [static_dynamic_values[idx] if idx > -1 else ClusterMerger.FC_GAP for idx in aligned_indices_a],
                [static_dynamic_values[idx] if idx > -1 else ClusterMerger.FC_GAP for idx in aligned_indices_b],
            )
            for cluster_pair, (aligned_indices_a, aligned_indices_b) in aligned_field_class_indices.items()
        }
        return aligned_field_classes

    def _gap_merging_for_nemesys(self, alignedFieldClasses):
        from tabulate import tabulate
        import IPython

        # if two fields are adjacent gap/static and static/static in any order (see nbns clusters 0,2)
        # merge the static/static fields (to be aligned with the static one without the gap)
        # # # DOES NOT ACTUALLY CHANGE THE SEGMENTATION # # #
        # merging is not recursive
        refined_aligned_field_classes = dict()
        for cluster_pair, aligned_field_pair in alignedFieldClasses.items():
            changes = []  # tuple: field_idx to remove, (merge_idx, side_idx) to replace

            for field_idx, (aligned_field_class_a, aligned_field_class_b) in enumerate(zip(*aligned_field_pair)):
                if aligned_field_class_a == ClusterMerger.FC_GAP and isinstance(aligned_field_class_b, MessageSegment) \
                        or aligned_field_class_b == ClusterMerger.FC_GAP and isinstance(aligned_field_class_a, MessageSegment):
                    # if static is left and right of gap, choose the static/static side with the lower SSdist
                    merge_left_dist = None
                    merge_right_dist = None

                    # check if all are statics to the left or to the right
                    if field_idx > 0 and isinstance(aligned_field_pair[0][field_idx - 1], MessageSegment) \
                            and isinstance(aligned_field_pair[1][field_idx - 1], MessageSegment):
                        merge_left_dist = self.distance_calc.pair_distance(
                            aligned_field_pair[0][field_idx - 1], aligned_field_pair[1][field_idx - 1]
                        )
                    if field_idx < len(aligned_field_pair[0]) - 1 and isinstance(aligned_field_pair[0][field_idx + 1], MessageSegment) \
                            and isinstance(aligned_field_pair[1][field_idx + 1], MessageSegment):
                        merge_right_dist = self.distance_calc.pair_distance(
                            aligned_field_pair[0][field_idx + 1], aligned_field_pair[1][field_idx + 1]
                        )
                    if merge_left_dist is None and merge_right_dist is None:
                        continue

                    segment_at_gap = (
                        aligned_field_class_a if aligned_field_class_b == ClusterMerger.FC_GAP
                        else aligned_field_class_b
                    )
                    if merge_right_dist is None \
                            or merge_left_dist is not None and merge_left_dist < merge_right_dist:
                        segment_at_static = (
                            aligned_field_pair[0][field_idx - 1] if aligned_field_class_b == ClusterMerger.FC_GAP
                            else aligned_field_pair[1][field_idx - 1]
                        )
                    elif merge_left_dist is None \
                            or merge_right_dist is not None and merge_left_dist >= merge_right_dist:
                        segment_at_static = (
                            aligned_field_pair[0][field_idx + 1] if aligned_field_class_b == ClusterMerger.FC_GAP
                            else aligned_field_pair[1][field_idx + 1]
                        )
                    else:
                        print("tertium non datur.")
                        segment_at_static = None  # type: Union[MessageSegment, None]
                        IPython.embed()
                    changes.append((field_idx, (
                        field_idx - 1 if segment_at_gap.offset > segment_at_static.offset else field_idx + 1,
                        0 if aligned_field_class_b == ClusterMerger.FC_GAP else 1
                    )))

            # actually perform found changes
            if changes:
                updated_field_classes = ([*aligned_field_pair[0]], [*aligned_field_pair[1]])

                change_idx = 0
                while change_idx < len(changes):
                    remove_idx, (merge_idx, side_idx) = changes[change_idx]
                    merged_values = (
                        tuple(updated_field_classes[side_idx][merge_idx].values)
                        + tuple(updated_field_classes[side_idx][remove_idx].values)
                        if remove_idx > merge_idx
                        else tuple(updated_field_classes[side_idx][remove_idx].values)
                        + tuple(updated_field_classes[side_idx][merge_idx].values)
                    )
                    merged_static = None
                    for segment in self.distance_calc.segments:
                        if tuple(segment.values) == merged_values:
                            # use any segment, regardless of origin
                            merged_static = segment.base_segments[0] if isinstance(segment, Template) else segment
                            break
                    if merged_static is None:
                        unmerged_values = (
                            (
                                bytes(updated_field_classes[side_idx][merge_idx].values).hex(),
                                bytes(updated_field_classes[side_idx][remove_idx].values).hex(),
                            )
                            if remove_idx > merge_idx
                            else (
                                bytes(updated_field_classes[side_idx][remove_idx].values).hex(),
                                bytes(updated_field_classes[side_idx][merge_idx].values).hex(),
                            )
                        )
                        if debug:
                            print("We will not merge {} | {}.".format(*unmerged_values))
                        # This is not possible without recalculating distance_calc...
                        # ... which we probably will not want anyways:
                        # If we assume that the segmenter is right in most cases but not all
                        # ... its likely that the valid segment boundaries are the unmerged ones
                        # ... and we have not found a valid boundary modification here in the first place
                        del changes[change_idx]
                    else:
                        updated_field_classes[side_idx][merge_idx] = merged_static
                        change_idx += 1
                        if debug:
                            print("Will merge to", merged_static)
                for remove_idx, (_merge_idx, _side_idx) in reversed(changes):
                    del updated_field_classes[0][remove_idx]
                    del updated_field_classes[1][remove_idx]
                refined_aligned_field_classes[cluster_pair] = updated_field_classes

                if changes and debug:
                    print(tabulate(
                        [(cluster_id, *[field_val.bytes.hex() if isinstance(field_val, MessageSegment) else
                                        field_val.bytes.decode() if isinstance(field_val, Template) else field_val
                                        for field_val in field_values])
                         for cluster_id, field_values in zip(cluster_pair, alignedFieldClasses[cluster_pair])]
                    ))
                    print(tabulate(
                        [(cluster_id, *[field_val.bytes.hex() if isinstance(field_val, MessageSegment) else
                                        field_val.bytes.decode() if isinstance(field_val, Template) else field_val
                                        for field_val in field_values])
                         for cluster_id, field_values in zip(cluster_pair, updated_field_classes)]
                    ))
                    print()
            else:
                refined_aligned_field_classes[cluster_pair] = alignedFieldClasses[cluster_pair]
        return refined_aligned_field_classes

    def _generate_matching_conditions(self, alignedFieldClasses):
        return self._generate_matching_conditions_alt1(alignedFieldClasses)

    def _generate_matching_conditions_alt1(self, alignedFieldClasses):
        """
        fixed threshold for DYN-STA mix: 0.7 > aligned_field_class_a.dist_to_nearest(aligned_field_class_b)

        :param alignedFieldClasses:
        :return:
        """
        # noinspection PyTypeChecker
        #                                   0      1       2       3       4         5       6       7          8
        return {(cluster_a, cluster_b): [("Agap", "Bgap", "equal", "Azero", "Bzero", "BinA", "AinB", "DSdist", "SSdist")] + [
            (aligned_field_class_a == ClusterMerger.FC_GAP, aligned_field_class_b == ClusterMerger.FC_GAP,
             isinstance(aligned_field_class_a, (MessageSegment, Template))
             and isinstance(aligned_field_class_b, (MessageSegment, Template))
             and aligned_field_class_a.bytes == aligned_field_class_b.bytes,
             isinstance(aligned_field_class_a, MessageSegment) and set(aligned_field_class_a.bytes) == {0},
             isinstance(aligned_field_class_b, MessageSegment) and set(aligned_field_class_b.bytes) == {0},
             isinstance(aligned_field_class_a, Template) and isinstance(aligned_field_class_b, MessageSegment)
             and aligned_field_class_b.bytes in [base_segment.bytes for base_segment in aligned_field_class_a.base_segments],
             isinstance(aligned_field_class_b, Template) and isinstance(aligned_field_class_a, MessageSegment)
             and aligned_field_class_a.bytes in [base_segment.bytes for base_segment in aligned_field_class_b.base_segments],
             self.dyn_sta_dist_threshold > aligned_field_class_a.dist_to_nearest(aligned_field_class_b, self.distance_calc)
                 if isinstance(aligned_field_class_a, Template) and isinstance(aligned_field_class_b, MessageSegment)
                 else self.dyn_sta_dist_threshold > aligned_field_class_b.dist_to_nearest(aligned_field_class_a, self.distance_calc)
                 if isinstance(aligned_field_class_b, Template) and isinstance(aligned_field_class_a, MessageSegment)
                 else False,

             self.mismatch_grace > self.distance_calc.pair_distance(aligned_field_class_a, aligned_field_class_b)
                 if isinstance(aligned_field_class_a, MessageSegment) and isinstance(aligned_field_class_b, MessageSegment)
                 else False
             )
            for aligned_field_class_a, aligned_field_class_b in zip(*alignedFieldClasses[(cluster_a, cluster_b)])
        ] for cluster_a, cluster_b in alignedFieldClasses.keys()}

    def _generate_matching_conditions_alt2(self, alignedFieldClasses):
        """
        alternative dynamic threshold for DYN-STA mix: dist(STA, DYN.medoid) <= DYN.max_dist_to_medoid()

        :param alignedFieldClasses:
        :return:
        """
        # TODO *mismatchGrace:
        #  DHCP has rather large distances for some cluster pairs here - other protocols are good with .2

        # noinspection PyTypeChecker
        #                                   0      1       2       3       4         5       6       7          8
        return {(cluster_a, cluster_b): [("Agap", "Bgap", "equal", "Azero", "Bzero", "BinA", "AinB", "MSdist", "SSdist")] + [
            (aligned_field_class_a == ClusterMerger.FC_GAP, aligned_field_class_b == ClusterMerger.FC_GAP,
             isinstance(aligned_field_class_a, (MessageSegment, Template))
             and isinstance(aligned_field_class_b, (MessageSegment, Template))
             and aligned_field_class_a.bytes == aligned_field_class_b.bytes,
             isinstance(aligned_field_class_a, MessageSegment) and set(aligned_field_class_a.bytes) == {0},
             isinstance(aligned_field_class_b, MessageSegment) and set(aligned_field_class_b.bytes) == {0},
             isinstance(aligned_field_class_a, Template) and isinstance(aligned_field_class_b, MessageSegment)
             and aligned_field_class_b.bytes in [base_segment.bytes for base_segment in aligned_field_class_a.base_segments],
             isinstance(aligned_field_class_b, Template) and isinstance(aligned_field_class_a, MessageSegment)
             and aligned_field_class_a.bytes in [base_segment.bytes for base_segment in aligned_field_class_b.base_segments],
             (aligned_field_class_a.max_dist_to_medoid(self.distance_calc)
              + (1 - aligned_field_class_a.max_dist_to_medoid(self.distance_calc)) * self.mismatch_grace >
                   self.distance_calc.pair_distance(aligned_field_class_a.medoid, aligned_field_class_b))
                 if isinstance(aligned_field_class_a, Template) and isinstance(aligned_field_class_b, MessageSegment)
                 else (aligned_field_class_b.max_dist_to_medoid(self.distance_calc)
                       + (1 - aligned_field_class_b.max_dist_to_medoid(self.distance_calc)) * self.mismatch_grace >
                       self.distance_calc.pair_distance(aligned_field_class_b.medoid, aligned_field_class_a))
                 if isinstance(aligned_field_class_b, Template) and isinstance(aligned_field_class_a, MessageSegment)
                 else False,

             self.mismatch_grace > self.distance_calc.pair_distance(aligned_field_class_a, aligned_field_class_b)
                 if isinstance(aligned_field_class_a, MessageSegment) and isinstance(aligned_field_class_b, MessageSegment)
                 else False
             )
            for aligned_field_class_a, aligned_field_class_b in zip(*alignedFieldClasses[(cluster_a, cluster_b)])
        ] for cluster_a, cluster_b in alignedFieldClasses.keys()}

    @staticmethod
    def _select_matching_clusters(alignedFieldClasses, matchingConditions):

        def len_and_true(bool_list, length=2, truths=0):
            return len(bool_list) <= length and len([flag for flag in bool_list if flag]) > truths

        def basic_match(cluster_a, cluster_b):
            """
            any of "Agap","Bgap","equal","Azero","Bzero","BinA","AinB" are true
            """
            all_fields_match = all([
                any(field_conditions[:7]) for field_conditions in matchingConditions[(cluster_a, cluster_b)][1:]
            ])
            passes_constraint = True

            if all_fields_match:
                print(
                    (cluster_a, cluster_b), "basic match",
                    "accepted" if passes_constraint else "rejected: too many dynStaPairs"
                )

            return all_fields_match and passes_constraint

        def limited_ssdist_only_match(cluster_a, cluster_b):
            """
            if merging is based solely on SSdist for any field, allow only one other "if not equal"
            """
            all_fields_match = all([
                any(field_conditions[:8]) for field_conditions in matchingConditions[(cluster_a, cluster_b)][1:]
            ])
            passes_constraint = len_and_true([
                not any(field_conditions[:7]) and field_conditions[8]  # True if solely SSdist for field
                for field_conditions in matchingConditions[(cluster_a, cluster_b)][1:] if not field_conditions[2]
            ])

            if all_fields_match:
                print(
                    (cluster_a, cluster_b), "SSdist only match",
                    "accepted" if passes_constraint else "rejected: too many other non-equals"
                )

            return all_fields_match and passes_constraint

        def only_msdist_match(cluster_a, cluster_b):
            """
            where there is not any condition 0 to 6 true, use MSdist for this field match
            """
            all_fields_match = all([
                field_conditions[7]
                for field_conditions in matchingConditions[(cluster_a, cluster_b)][1:]
                if not any(field_conditions[:7])
            ])

            if all_fields_match:
                print((cluster_a, cluster_b), "MSdist only match", "accepted")

            # ! this is the key for DHCP
            # field_conditions[2:7] lets (ALL) queries be merged for DNS / removes a number of merges in DHCP /
            # replaces one valid merge for NTP by two invalid ones
            return all_fields_match

        return [
            (cluster_a, cluster_b) for cluster_a, cluster_b in alignedFieldClasses.keys()
            if basic_match(cluster_a, cluster_b)
        ]

    def _merge_clusters(self, messageClusters, clusterStats, alignedFieldClasses,
                       matchingClusters, matchingConditions):
        import IPython
        from tabulate import tabulate
        from nemere.core.evaluationHelpers import print_cluster_merge_conditions
        from nemere.inference.templates import Template

        removed_due_to_gaps = [
            cluster_pair for cluster_pair in matchingClusters
            if not len([True for cond in matchingConditions[cluster_pair][1:] if cond[0] is True or cond[1] is True])
                   <= numpy.ceil(self.max_gap_ratio * len(matchingConditions[cluster_pair][1:]))
        ]
        print("\nremove due to more than 40% gaps:")
        print(tabulate(
            [(cluster_pair,
              len([True for cond in matchingConditions[cluster_pair][1:] if cond[0] is True or cond[1] is True]),
              len(matchingConditions[cluster_pair]) - 1)
             for cluster_pair in removed_due_to_gaps],
            headers=("clpa", "gaps", "fields")
        ))
        print()

        removed_due_to_consecutive_gaps = list()
        for cluster_pair in matchingClusters:
            for side_idx in (0, 1):
                gap_flags = [cond[side_idx] for cond in matchingConditions[cluster_pair][1:]]
                group_starts = [idx for idx, is_gap in enumerate(gap_flags) if is_gap and idx > 1 and not gap_flags[idx - 1]]
                group_ends = [
                    idx for idx, is_gap in enumerate(gap_flags)
                    if is_gap and idx < len(gap_flags) - 1 and not gap_flags[idx + 1]
                ]
                if len(group_starts) > 0 and group_starts[-1] == len(gap_flags) - 1:
                    group_ends.append(group_starts[-1])
                if len(group_ends) > 0 and group_ends[0] == 0:
                    group_starts = [0] + group_starts
                # field index before and after all gap groups longer than 2
                long_gap_bounds = [
                    (start_idx - 1, end_idx + 1)
                    for start_idx, end_idx in zip(group_starts, group_ends)
                    if start_idx < end_idx - 1
                ]
                for before_group, after_group in long_gap_bounds:
                    if not ((before_group < 0
                             or isinstance(alignedFieldClasses[cluster_pair][side_idx][before_group], MessageSegment))
                            or (after_group >= len(gap_flags)
                                or isinstance(alignedFieldClasses[cluster_pair][side_idx][after_group], MessageSegment))):
                        removed_due_to_consecutive_gaps.append(cluster_pair)
                        break
                if cluster_pair in removed_due_to_consecutive_gaps:
                    # already removed
                    break
        print("\nremove due to more than 2 gaps in a row not surounded by STAs:")
        print(removed_due_to_consecutive_gaps)
        print()
        # remove pairs based on more then 25% gaps
        matchingClusters = [
            cluster_pair for cluster_pair in matchingClusters
            if cluster_pair not in removed_due_to_gaps and cluster_pair not in removed_due_to_consecutive_gaps
        ]

        # search in filteredMatches for STATIC - DYNAMIC - STATIC with different static values and remove from matchingClusters
        # : the matches on grounds of the STA value in DYN condition, with the DYN role(s) in a set in the first element of each tuple
        dyn_sta_pairs = list()
        for cluster_pair in matchingClusters:
            dyn_role = [
                cluster_pair[0] if isinstance(alignedFieldClasses[cluster_pair][0][field_idx], Template) else cluster_pair[1]
                for field_idx, field_cond in enumerate(matchingConditions[cluster_pair][1:])
                if not any(field_cond[:5]) and (field_cond[5] or field_cond[6] or field_cond[7])
            ]
            if dyn_role:
                dyn_sta_pairs.append((set(dyn_role), cluster_pair))
        dyn_roles = set(chain.from_iterable([role_set for role_set, _cluster_pair in dyn_sta_pairs]))
        # List of STA roles for each DYN role
        sta_roles = {
            dyn_role: [
                cluster_pair[0] if cluster_pair[1] in role_set else cluster_pair[1]
                for role_set, cluster_pair in dyn_sta_pairs
                if dyn_role in role_set
            ]
            for dyn_role in dyn_roles
        }
        removed_matching_clusters = list()
        # for each cluster that holds at least one DYN field class...
        for dyn_role, sta_role_list in sta_roles.items():
            try:
                static_values = dict()
                template_cluster_pairs = dict()
                # match the STA values corresponding to the DYN fields...
                for sta_role in sta_role_list:
                    cluster_pair = (
                        (dyn_role, sta_role) if (dyn_role, sta_role) in matchingConditions
                        else (sta_role, dyn_role) if (sta_role, dyn_role) in matchingConditions
                        else None
                    )
                    if cluster_pair is None:
                        continue
                    pair_conditions = matchingConditions[cluster_pair]
                    field_matches = [
                        field_idx for field_idx, field_cond in enumerate(pair_conditions[1:])
                        if not any(field_cond[:5]) and (field_cond[5] or field_cond[6] or field_cond[7])
                    ]
                    dyn_templates = [
                        (alignedFieldClasses[cluster_pair][0][field_idx], alignedFieldClasses[cluster_pair][1][field_idx])
                        if dyn_role == cluster_pair[0] else
                        (alignedFieldClasses[cluster_pair][1][field_idx], alignedFieldClasses[cluster_pair][0][field_idx])
                        for field_idx in field_matches
                    ]
                    for dyn_template, static_segment in dyn_templates:
                        if not isinstance(dyn_template, Template) or not isinstance(static_segment, MessageSegment):
                            continue
                        if dyn_template not in static_values:
                            # set the current static value to the STA-field values for the DYN template
                            static_values[dyn_template] = static_segment
                            template_cluster_pairs[dyn_template] = cluster_pair
                        elif (static_values[dyn_template].values != static_segment.values
                              and self.distance_calc.pair_distance(static_values[dyn_template], static_segment)
                              > self.sta_mismatch_dist_threshold):
                            base_value_list = [base_segment.values for base_segment in dyn_template.base_segments]
                            if static_values[dyn_template].values not in base_value_list:
                                print("remove", template_cluster_pairs[dyn_template], "because of", static_values[dyn_template])
                                removed_matching_clusters.append(template_cluster_pairs[dyn_template])
                            if static_segment.values not in base_value_list:
                                print("remove", cluster_pair, "because of", static_segment)
                                removed_matching_clusters.append(cluster_pair)
            except KeyError as e:
                print("KeyError:", e)
                IPython.embed()
                raise e
        print("remove for transitive STA mimatch:", removed_matching_clusters)
        print()

        # if a chain of matches would merge more than .66 of all clusters, remove that chain
        merge_graph = Graph()
        merge_graph.add_edges_from(set(matchingClusters) - set(removed_matching_clusters))
        connected_groups = list(connected_components(merge_graph))
        for cluster_chain in connected_groups:
            if len(cluster_chain) > self.chain_merge_ratio * len(self.aligned_clusters):
                for cluster_id in cluster_chain:
                    for remaining_pair in set(matchingClusters) - set(removed_matching_clusters):
                        if cluster_id in remaining_pair:
                            removed_matching_clusters.append(remaining_pair)

        remaining_clusters = set(matchingClusters) - set(removed_matching_clusters)
        if len(remaining_clusters) > 0:
            print("Clusters could be merged:")
            for cluster_pair in remaining_clusters:
                print_cluster_merge_conditions(cluster_pair, alignedFieldClasses, matchingConditions, self.distance_calc)

        print("remove finally:", removed_matching_clusters)

        print("remain:", remaining_clusters)
        chained_remains = Graph()
        chained_remains.add_edges_from(remaining_clusters)
        connected_clusters = list(connected_components(chained_remains))

        # for statistics
        if clusterStats is not None:
            missed_merges = ClusterClusterer.print_should_merge(connected_clusters, clusterStats)
            missed_merge_pairs = [pair for pair in remaining_clusters if any(
                [pair[0] in missed_group and pair[1] in missed_group or
                 pair[0] in missed_group and pair[1] in chain.from_iterable(
                     [conn for conn in connected_clusters if pair[0] in conn]
                 ) or
                 pair[0] in chain.from_iterable(
                     [conn for conn in connected_clusters if pair[1] in conn]
                 ) and pair[1] in missed_group
                 for missed_group in missed_merges]
            )]

        single_clusters = {
            cluster_key: message_list
            for cluster_key, message_list in messageClusters.items()
            if not chained_remains.has_node(cluster_key)
        }
        merged_clusters = {
            str(merge_list): list(chain.from_iterable([messageClusters[cluster_id] for cluster_id in merge_list]))
            for merge_list in connected_clusters
        }
        merged_clusters.update(single_clusters)

        return merged_clusters

    def merge(self, forNemesys=False, clusterStats=None, mmg=None):
        mmg_val = self.mmg if mmg is None else mmg
        aligned_field_classes = self._align_field_classes(mmg_val)
        if forNemesys:
            aligned_field_classes = self._gap_merging_for_nemesys(aligned_field_classes)
        matching_conditions = self._generate_matching_conditions(aligned_field_classes)
        matching_clusters = ClusterMerger._select_matching_clusters(aligned_field_classes, matching_conditions)
        return self._merge_clusters(self.message_tuples_clusters, clusterStats, aligned_field_classes,
                                   matching_clusters, matching_conditions)


class ClusterClusterer(ClusterAligner):

    def __init__(self, alignedClusters: Dict[int, List], distance_calc: DistanceCalculator):
        super().__init__(alignedClusters, distance_calc)
        self.cluster_order = [
            cluster_id for cluster_id in sorted(alignedClusters.keys(), key=lambda x: str(x))
            if str(cluster_id) != "-1"
        ]
        self.distances = self.calc_cluster_distances()

    def calc_cluster_distances(self, mmg=(0, -1, 5)):
        from nemere.inference.segmentHandler import matrix_from_tpairs

        field_class_hirschberg, static_dynamic_fields, static_dynamic_values = self.generate_hirsch(mmg)

        field_class_to_index = {field_class: idx for idx, field_class in enumerate(static_dynamic_values)}
        cluster_field_indices = {
            cluster_id: [field_class_to_index[field_class] for field_class in field_classes]
            for cluster_id, field_classes in static_dynamic_fields.items()
        }

        cluster_pairs = combinations(self.cluster_order, 2)
        nw_scores = [
            (cluster_a, cluster_b, field_class_hirschberg.nw_score(
                cluster_field_indices[cluster_a], cluster_field_indices[cluster_b]
            )[-1])
            for cluster_a, cluster_b in cluster_pairs
        ]

        # arrange similarity matrix from nw_scores
        similarity_matrix = matrix_from_tpairs(nw_scores, self.cluster_order)
        # fill diagonal with max similarity per pair
        for diag_idx, cluster_id in enumerate(self.cluster_order):
            # The max similarity for a pair is len(shorter) * self._score_match
            # see Netzob for reference
            similarity_matrix[diag_idx, diag_idx] = (
                len(cluster_field_indices[cluster_id]) * field_class_hirschberg.score_match
            )

        # calculate distance matrix
        min_score = min(
            field_class_hirschberg.score_gap,
            field_class_hirschberg.score_match,
            field_class_hirschberg.score_mismatch,
        )
        base_scores = numpy.empty(similarity_matrix.shape)
        max_scores = numpy.empty(similarity_matrix.shape)
        for row_idx in range(similarity_matrix.shape[0]):
            for col_idx in range(similarity_matrix.shape[1]):
                max_scores[row_idx, col_idx] = min(
                    # The max similarity for a pair is len(shorter) * self._score_match
                    similarity_matrix[row_idx, row_idx], similarity_matrix[col_idx, col_idx]
                )
                min_dim = min(
                    len(cluster_field_indices[self.cluster_order[row_idx]]),
                    len(cluster_field_indices[self.cluster_order[col_idx]]),
                )
                base_scores[row_idx, col_idx] = min_score * min_dim

        distance_matrix = 100 - 100 * ((similarity_matrix - base_scores) / (max_scores - base_scores))
        assert distance_matrix.min() >= 0, "prevent negative values for highly mismatching messages"
        return distance_matrix

    def neighbors(self):
        neighbors = list()
        for idx, dists in enumerate(self.distances):  # type: int, numpy.ndarray
            neighbors.append(sorted([(neighbor_idx, dist) for neighbor_idx, dist in enumerate(dists) if neighbor_idx != idx], key=lambda x: x[1]))
        return neighbors

    def autoconfigure_dbscan(self):
        """
        Auto configure the clustering parameters epsilon and minPts regarding the input data

        :return: minpts, epsilon
        """
        from scipy.ndimage import gaussian_filter1d
        from math import log, ceil

        neighbors = self.neighbors()
        sigma = log(len(neighbors))
        k_nearest = dict()
        smoothed_k_nearest = dict()
        second_diff = dict()
        second_diff_max = (0, 0, 0)
        # can we omit k = 0 ?
        # No - recall and even more so precision deteriorates for dns and dhcp (1000s)
        for k in range(0, ceil(log(len(neighbors) ** 2))):  # first log(n^2)   alt.: // 10 first 10% of k-neighbors
            k_nearest[k] = sorted([neighbor_list[k][1] for neighbor_list in neighbors])
            smoothed_k_nearest[k] = gaussian_filter1d(k_nearest[k], sigma)
            # max of second difference (maximum positive curvature) as knee (this not actually the knee!)
            second_diff[k] = numpy.diff(smoothed_k_nearest[k], 2)
            second_diff_argmax = second_diff[k].argmax()
            # noinspection PyArgumentList
            diff_rel_max = second_diff[k].max() / smoothed_k_nearest[k][second_diff_argmax]
            if 2 * sigma < second_diff_argmax < len(neighbors) - 2 * sigma and diff_rel_max > second_diff_max[2]:
                second_diff_max = (k, second_diff_argmax, diff_rel_max)

        k = second_diff_max[0]
        knee_idx = second_diff_max[1] + 1

        epsilon = smoothed_k_nearest[k][knee_idx]
        min_samples = round(sigma)
        print("eps {:0.3f} autoconfigured from k {}".format(epsilon, k))
        return epsilon, min_samples

    def cluster_message_types_dbscan(self, eps = 1.5, min_samples = 3) \
            -> Tuple[Dict[int, List[int]], numpy.ndarray, DBSCAN]:
        clusterer = DBSCAN(metric='precomputed', eps=eps,
                         min_samples=min_samples)

        print("Messages: DBSCAN epsilon:", eps, "min samples:", min_samples)
        cluster_groups, labels = self._postprocess_clustering(clusterer)
        return cluster_groups, labels, clusterer

    def _postprocess_clustering(self, clusterer: Union[DBSCAN]) \
            -> Tuple[Dict[int, List[int]], numpy.ndarray]:
        clusterer.fit(self.distances)

        labels = clusterer.labels_  # type: numpy.ndarray
        assert isinstance(labels, numpy.ndarray)
        unique_labels = set(labels)
        cluster_groups = dict()
        for label in unique_labels:  # type: int
            class_member_mask = (labels == label)
            cluster_groups[label] = [cluster_id for cluster_id in compress(self.cluster_order, class_member_mask)]

        print(len([label for label in unique_labels if label >= 0]), "Clusters found",
              "(with noise {})".format(len(cluster_groups[-1]) if -1 in cluster_groups else 0))

        return cluster_groups, labels

    @staticmethod
    def merge_clustered_clusters(clusterClusters: Dict[int, List[int]],
                               messageClusters: Dict[int, List[AbstractMessage]]):
        merged_clusters = {
            str(merge_list): list(chain.from_iterable([messageClusters[cluster_id] for cluster_id in merge_list]))
            for merge_label, merge_list in clusterClusters.items() if merge_label != -1
        }
        single_clusters = {
            cluster_key: message_list
            for cluster_key, message_list in messageClusters.items()
            if cluster_key not in chain.from_iterable(clusterClusters.values())
        }
        merged_clusters.update(single_clusters)
        return merged_clusters
