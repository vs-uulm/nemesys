"""
Module encapsulating evaluation parameters and helper functions to validate aspects of the
NEMESYS and NEMETYL approaches.
"""
from collections import defaultdict, Counter
from typing import TypeVar, Sequence, Callable, Iterable, Optional, Union, Tuple, List, Dict, Type

from itertools import chain
import os, csv, pickle, time, numpy
from os.path import join, splitext, isfile, isdir, basename, exists, abspath

from tabulate import tabulate

from nemere.core import reportFolder, cacheFolder
from nemere.core.loader import SpecimenLoader
from nemere.core.message import RawMessage, AbstractMessage
from nemere.core.pcapImporter import TOP_LAYER
from nemere.validation.dissectorMatcher import MessageComparator, BaseComparator
from nemere.visualization.simplePrint import inferred_for_segment, mark_seg_near_match
from nemere.inference.analyzers import (
    BitCongruence,
    BitCongruenceGauss,
    BitCongruenceDelta,
    BitCongruenceDeltaGauss,
    BitCongruenceNgramMean,
    PivotBitCongruence,
    SlidingNbcDeltaGauss,
    HorizonBitcongruenceGauss,
    ValueVariance,
    Value,
    EntropyWithinNgrams,
    Entropy,
)
from nemere.inference.formatRefinement import is_overlapping, BlendZeroSlices, CropChars
from nemere.inference.segmentHandler import segments_from_labels, bc_delta_gauss_message_segmentation, \
    original_refinements, fixed_length_segmenter, bc_delta_gauss_message_segmentation_le
from nemere.inference.segments import MessageAnalyzer, TypedSegment, MessageSegment, AbstractSegment
from nemere.inference.templates import DistanceCalculator, DelegatingDC, Template, MemmapDC, TypedTemplate

Element = TypeVar('Element')


# available analysis methods
analyses = {
    'bcpnm': BitCongruenceNgramMean,
    'bc':    BitCongruence,
    'bcg':   BitCongruenceGauss,
    'bcd':   BitCongruenceDelta,
    'bcdg':  BitCongruenceDeltaGauss,
    'hbcg':  HorizonBitcongruenceGauss,
    'sbcdg': SlidingNbcDeltaGauss,
    'pivot': PivotBitCongruence,

    'variance': ValueVariance,  # Note: VARIANCE is the inverse of the removed PROGDIFF (ValueProgressionDelta)
    'value':    Value,
    'ntropy':   EntropyWithinNgrams,
    'stropy':   Entropy,  # TODO check applicability of (cosine) distance calculation to this feature
}


sigmapertrace = {
    "dhcp_SMIA2011101X-filtered_maxdiff-1000.pcap": 0.4,
    "dns_ictf2010-new_maxdiff-1000.pcap": 0.9,
    "nbns_SMIA20111010-one_maxdiff-1000.pcap": 0.4,
    "ntp_SMIA-20111010_maxdiff-1000.pcap": 1.3,
    "smb_SMIA20111010-one-rigid1_maxdiff-1000.pcap": 0.4,

    # assumptions derived from 1000s traces
    "dhcp_SMIA2011101X-filtered_maxdiff-100.pcap": 0.4,
    "dns_ictf2010-new_maxdiff-100.pcap": 0.9,
    "nbns_SMIA20111010-one_maxdiff-100.pcap": 0.4,
    "ntp_SMIA-20111010_maxdiff-100.pcap": 1.3,
    "smb_SMIA20111010-one-rigid1_maxdiff-100.pcap": 0.4,

    "dhcp_SMIA2011101X_deduped-10000.pcap": 0.4,
    "dns_ictf2010-new-deduped-10000.pcap": 0.9,
    "nbns_SMIA20111010-one_deduped-10000.pcap": 0.4,
    "ntp_SMIA-20111010_deduped-9995-10000.pcap": 1.3,
    "smb_SMIA20111010-one_deduped-10000.pcap": 0.4,
}

# FMS based - cft-130 + cft-132
pcamocoSigmapertrace = {
    "dhcp_SMIA2011101X_deduped-100.pcap"        : 0.6,
    "dns_ictf2010_deduped-100.pcap"             : 0.9,
    "dns_ictf2010-new-deduped-100.pcap"         : 1.0,
    "nbns_SMIA20111010-one_deduped-100.pcap"    : 0.8,
    "ntp_SMIA-20111010_deduped-100.pcap"        : 1.2,
    "smb_SMIA20111010-one_deduped-100.pcap"     : 0.9,
    "dhcp_SMIA2011101X_deduped-1000.pcap"       : 0.6,
    "dns_ictf2010_deduped-982-1000.pcap"        : 0.9,
    "dns_ictf2010-new-deduped-1000.pcap"        : 1.0,
    "nbns_SMIA20111010-one_deduped-1000.pcap"   : 0.9,
    "ntp_SMIA-20111010_deduped-1000.pcap"       : 1.2,
    "smb_SMIA20111010-one_deduped-1000.pcap"    : 0.8,
}

epspertrace = {
    "dhcp_SMIA2011101X_deduped-100.pcap" : 1.8,
    "nbns_SMIA20111010-one_deduped-100.pcap" : 1.8, # or anything between 1.8 - 2.6
    "smb_SMIA20111010-one_deduped-100.pcap" : 1.6,
#    "dns_ictf2010_deduped-100.pcap" : 1.0,  # None/Anything, "nothing" to cluster
    "ntp_SMIA-20111010_deduped-100.pcap" : 1.5,
    "dhcp_SMIA2011101X_deduped-1000.pcap": 2.4,
    "nbns_SMIA20111010-one_deduped-1000.pcap": 2.4, # or anything between 1.0 - 2.8
    "smb_SMIA20111010-one_deduped-1000.pcap": 2.2,
    "dns_ictf2010_deduped-982-1000.pcap" : 2.4, # or anything between 1.6 - 2.8
    "ntp_SMIA-20111010_deduped-1000.pcap": 2.8
}

message_epspertrace = {
    "dhcp_SMIA2011101X_deduped-100.pcap" : 0.16, # tested only on 1000s
    "nbns_SMIA20111010-one_deduped-100.pcap" : 0.08, # tested only on 1000s
    "smb_SMIA20111010-one_deduped-100.pcap" : 0.2, # tested only on 1000s
    "dns_ictf2010_deduped-100.pcap" : 0.06,   # tested only on 1000s
    "ntp_SMIA-20111010_deduped-100.pcap" : 0.18,  # tested only on 1000s
    "dhcp_SMIA2011101X_deduped-1000.pcap": 0.16, # similar to 0.14
    "nbns_SMIA20111010-one_deduped-1000.pcap": 0.08, # identical to 0.07
    "smb_SMIA20111010-one_deduped-1000.pcap": 0.2,
    "dns_ictf2010_deduped-982-1000.pcap" : 0.06, # or 0.1
    "ntp_SMIA-20111010_deduped-1000.pcap": 0.18, # identical to 0.2
    "dhcp_SMIA2011101X_deduped-10000.pcap": 0.16,  # tested only on 1000s
    "nbns_SMIA20111010-one_deduped-10000.pcap": 0.08,  # tested only on 1000s
    "smb_SMIA20111010-one_deduped-10000.pcap": 0.2,  # tested only on 1000s
    "dns_ictf2010_deduped-9911-10000.pcap": 0.06,  # tested only on 1000s
    "ntp_SMIA-20111010_deduped-9995-10000.pcap": 0.18,  # tested only on 1000s
}

epsdefault = 2.4

unknown = "[unknown]"


def annotate_field_types(analyzerType: type, analysisArgs: Union[Tuple, None], comparator,
                       unit=MessageAnalyzer.U_BYTE) -> List[Tuple[TypedSegment]]:
    """
    :return: list of lists of segments that are annotated with their field type.
    """
    segmentedMessages = [segments_from_labels(
        MessageAnalyzer.find_existing_analysis(analyzerType, unit,
                                             l4msg, analysisArgs), comparator.dissections[rmsg])
        for l4msg, rmsg in comparator.messages.items()]
    return segmentedMessages

def label_for_segment(segGrpHier: List[Tuple[str, List[Tuple[str, List[Tuple[str, TypedSegment]]]]]],
                    seg: AbstractSegment) -> Union[str, None]:
    """
    Determine group label of an segment from deep hierarchy of segment clusters/groups.

    A more advanced variant of `numpy.array([seg.fieldtype for seg in tg.segments])`

    see TypedSegmentClusterCauldron.segments_to_clustered_types()

    deprecated see cauldron.label4segment

    :param segGrpHier: Hierarchy of segment groups
    :param seg: The segment to label
    :return: The label of the cluster that the seg is member of
    """
    for name, grp in segGrpHier[0][1]:
        if seg in (s for t, s in grp):
            return name.split(", ", 2)[-1]

    if isinstance(seg, Template):
        inGroup = None
        for bs in seg.base_segments:
            for name, grp in segGrpHier[0][1]:
                if bs in (s for t, s in grp):
                    if inGroup is None or inGroup == name:
                        inGroup = name
                    else:
                        return "[mixed]"
        if inGroup is not None:
            return inGroup.split(", ", 2)[-1]
        else:
            return unknown

    return None

def consolidate_labels(labels: numpy.ndarray, trigger = "$d_{max}$=0.000", maxLabels=20):
    """
    Replace the labels in the input, in-place, if the trigger is contained in a label.
    If after this procedure still more than maxLabels distinct labels are remaining, only the 20 largest are retained.
    """
    zeroDmaxUnique = {c for c in labels if isinstance(labels, Iterable) and trigger in c}
    zeroDcount = len(zeroDmaxUnique)
    commonLabel = f"one of {zeroDcount} clusters with $d_{{max}}$=0.000"
    for ci in range(labels.size):
        if trigger in labels[ci]:
            labels[ci] = commonLabel
    lCounter = Counter(labels)
    if len(lCounter) > maxLabels:
        print("Still too many cluster labels! Merging the smallest ones, retaining 20 clusters.")
        leastCommon = list(zip(*list(lCounter.most_common())[20:]))[0]
        lcAmount = len(leastCommon)
        if commonLabel in leastCommon:
            lcAmount += zeroDcount
        lcLabel = f"one of the {lcAmount} smallest clusters"
        for ci in range(labels.size):
            if labels[ci] in leastCommon:
                labels[ci] = lcLabel
    return labels


def write_performance_statistics(specimens, clusterer, algos,
                               segmentationTime, dist_calc_segmentsTime, dist_calc_messagesTime,
                               cluster_params_autoconfTime, cluster_messagesTime, align_messagesTime,
                               report_folder: Optional[str] = None, script_name: Optional[str] = None):
    fileNameS = "NEMETYL-performance-statistics"
    target_dir = report_folder if report_folder is not None else reportFolder
    os.makedirs(target_dir, exist_ok=True)
    csvpath = os.path.join(target_dir, fileNameS + '.csv')
    csvWriteHead = False if os.path.exists(csvpath) else True

    print('Write performance statistics to {}...'.format(csvpath))
    with open(csvpath, 'a', newline='') as csvfile:
        statisticscsv = csv.writer(csvfile)
        if csvWriteHead:
            statisticscsv.writerow([
                'script', 'pcap', 'parameters', 'algos',
                'segmentation', 'dist-calc segments', 'dist-calc messages',
                'cluster-params autoconf', 'cluster messages', 'align messages'
            ])
        from sklearn.cluster import DBSCAN
        # noinspection PyUnresolvedReferences,PyPackageRequirements
        import __main__ as main
        resolved_script = script_name or (
            os.path.basename(main.__file__) if hasattr(main, '__file__') and main.__file__ else 'nemetyl'
        )
        statisticscsv.writerow([
            resolved_script, os.path.basename(specimens.pcap_file_name),
            "{} eps {:.3f} ms {}".format(type(clusterer).__name__, clusterer.eps, clusterer.min_samples)
                if isinstance(clusterer, DBSCAN)
                else "{} mcs {} ms {}".format(type(clusterer).__name__, clusterer.min_cluster_size, clusterer.min_samples),
            algos,
            segmentationTime, dist_calc_segmentsTime, dist_calc_messagesTime, cluster_params_autoconfTime,
            cluster_messagesTime, align_messagesTime
            ])


def print_cluster_merge_conditions(clunuAB, alignedFieldClasses, matchingConditions, dc, diff=True):
    from nemere.inference.templates import Template
    from tabulate import tabulate

    cluTable = [(clunu, *[fv.bytes.hex() if isinstance(fv, MessageSegment) else
                          fv.bytes.decode() if isinstance(fv, Template) else fv for fv in fvals])
                for clunu, fvals in zip(clunuAB, alignedFieldClasses[clunuAB])]
    cluTable.extend(zip(*matchingConditions[clunuAB]))

    # distance to medoid for DYN-STA mixes
    # DYN-STA / STA-DYN : medoid to static distance
    dynstamixdists = [  # aligned_field_class_b.dist_to_nearest(aligned_field_class_a, distance_calc)
        segA.dist_to_nearest(segB, dc)
                 if isinstance(segA, Template) and isinstance(segB, MessageSegment)
             else segB.dist_to_nearest(segA, dc)
                 if isinstance(segB, Template) and isinstance(segA, MessageSegment)
             else None
             for segA, segB in zip(*alignedFieldClasses[clunuAB])]
    # STA-STA : static distance
    stastamixdists = [
        dc.pair_distance(segA, segB)
                 if isinstance(segA, MessageSegment) and isinstance(segB, MessageSegment)
             else None
             for segA, segB in zip(*alignedFieldClasses[clunuAB])]
    # DYN-STA / STA-DYN : medoid to static distance compared to maxDistToMedoid in DYN : good if > -.1 ?
    medstamixdists = [
        (segA.max_dist_to_medoid(dc) + (1-segA.max_dist_to_medoid(dc))*.33 - dc.pair_distance(segA.medoid, segB))
                 if isinstance(segA, Template) and isinstance(segB, MessageSegment)
             else (segB.max_dist_to_medoid(dc) + (1-segB.max_dist_to_medoid(dc))*.33 - dc.pair_distance(segB.medoid, segA))
                 if isinstance(segB, Template) and isinstance(segA, MessageSegment)
             else None
             for segA, segB in zip(*alignedFieldClasses[clunuAB])]

    cluTable += [tuple(["DSdist"] + ["{:.3f}".format(val) if isinstance(val, float) else val for val in dynstamixdists])]
    cluTable += [tuple(["SSdist"] + ["{:.3f}".format(val) if isinstance(val, float) else val for val in stastamixdists])]
    cluTable += [tuple(["MSdist"] + ["{:.3f}".format(val) if isinstance(val, float) else val for val in medstamixdists])]

    fNums = []
    for fNum, (cluA, cluB) in enumerate(zip(cluTable[0], cluTable[1])):
        if not cluA == cluB:
            fNums.append(fNum)
    if diff:  # only field diff
        cluDiff = [[col for colNum, col in enumerate(line) if colNum in fNums] for line in cluTable]
        print(tabulate(cluDiff, headers=fNums, disable_numparse=True))
    else:
        # complete field table
        print(tabulate(cluTable, disable_numparse=True))
    print()


def search_seq_of_seg(sequence: Sequence[Union[MessageSegment, Sequence[MessageSegment]]], pattern: bytes):
    assert isinstance(pattern, bytes)

    if isinstance(sequence[0], Sequence):
        return [msg for msg in sequence if any(pattern in seg.bytes for seg in msg if isinstance(seg, MessageSegment))]
    else:
        return [seg for seg in sequence if pattern in seg.bytes]


def calc_hex_dist(hexA, hexB):
    from nemere.inference.analyzers import Value
    from nemere.inference.segments import MessageSegment
    from nemere.inference.templates import DistanceCalculator

    bytedata = [bytes.fromhex(hexA),bytes.fromhex(hexB)]
    messages = [RawMessage(bd) for bd in bytedata]
    analyzers = [Value(message) for message in messages]
    segments = [MessageSegment(analyzer, 0, len(analyzer.message.data)) for analyzer in analyzers]
    dc = DistanceCalculator(segments)
    return dc.pair_distance(*segments)


class CachedDistances(object):

    # Increment whenever pickled object attribute layouts change incompatibly.
    CACHE_FORMAT_VERSION = 3

    # tokenizers to select from
    tokenizers = ('nemesys', 'zeros')  # zeroslices + CropChars

    # refinement methods
    refinement_methods = [
        "none",
        "original",  # WOOT2018 paper
        "base",  # ConsecutiveChars+moco
        "nemetyl",  # INFOCOM2020 paper: ConsecutiveChars+moco+splitfirstseg
        "zero",  # zeroslices+base
        "zeroPCA",  # zero+base + 1-pass PCA
        "PCA1",  # PCA 1-pass | applicable to nemesys and zeros
        "PCA",  # PCA 2-pass
        "PCAmoco",  # PCA+moco
        "PCAmocoSF",  # PCA+moco+SF (v2) | applicable to zeros
        "zerocharPCAmoco",  # PCA1 + moco + crop char
        "zerocharPCAmocoSF",  # with split fixed (v2)
        "emzcPCAmocoSF",  # zerocharPCAmocoSF + entropy based merging
    ]

    def __init__(self, pcapfilename: str, analysisTitle: str, layer=TOP_LAYER):
        """
        Cache or load the DistanceCalculator to or from the filesystem

        :param pcapfilename: File name string of the PCAP to load.
        :param analysisTitle: Text string to use as the title/label for this analysis.
        :param layer: Protocol layer to extract from the encapsulation. 1 for the raw frame, -1 for the upmost layer.
        """
        self.pcapfilename = pcapfilename  # type: str
        self.pcapbasename = os.path.basename(pcapfilename)
        self.pcap_name = os.path.splitext(self.pcapbasename)[0]

        self.layer = layer  # type: int
        self.analysis_title = analysisTitle  # type: str
        self.analyzer_type = analyses[analysisTitle]  # type: Type[MessageAnalyzer]
        self.analysis_args = None  # type: Union[None, Tuple]

        self.tokenizer = None  # type: Union[None, str]
        self.sigma = None  # type: Union[None, float]
        self.filter = False  # type: bool
        self.refinement_callback = None  # type: Union[Callable, None]
        self.refinement_args = None  # type: Union[None, Dict]
        """kwargs for the refinement function, e. g., reportFolder or collectedSubclusters"""
        self.forward_comparator = False  # type: bool

        self.dissect_groundtruth = True
        """Expect tshark to know a dissector for the protocol and initialize a MessageComparator for it. 
        Set to False for an unknown protocol!"""
        self.disable_cache = False  # type: bool
        """When experimenting with distances manipulation, deactivate caching by setting disableCache to True!"""
        self.debug = False  # type: bool
        """Set debug flag in MessageComparator."""

        self.dccachefn = None  # type: Union[None, str]
        self.is_loaded = False

        self.specimens = None  # type: Union[None, SpecimenLoader]
        self.comparator = None  # type: Union[None, BaseComparator]
        self.segmented_messages = None  # type: Union[None, List[Tuple[MessageSegment]]]
        self.raw_segmented_messages = None  # type: Union[None, List[Tuple[MessageSegment]]]
        self.dc = None  # type: Union[None, DistanceCalculator]
        self.segmentation_time = None  # type: Union[None, float]
        self.dist_calc_segments_time = None  # type: Union[None, float]

    def configure_analysis(self, *analysisArgs):
        """optional"""
        self.analysis_args = analysisArgs

    def configure_tokenizer(self, tokenizer: str, sigma: float = None, filtering: Optional[bool] = None):
        """
        mandatory (but may be called without parameters)

        :param tokenizer: The tokenizer to use. One of: "tshark", "4bytesfixed", "nemesys"
        :param sigma: Required only for nemesys: The sigma value to use. If not set,
            the value in sigmapertrace in this module is looked up and if the trace is not known there, use 0.9.
        :param filtering: Filter out **one-byte** segments and such, just consisting of **zeros**.
            If ``None``, preserve the current value of ``self.filter`` (default ``False``).
        """
        # if refinementCallback == pcaMocoRefinements:
        #     sigma = pcamocoSigmapertrace[pcapbasename] if not sigma and pcapbasename in pcamocoSigmapertrace else \
        #         0.9 if not sigma else sigma
        # else:
        self.sigma = sigmapertrace[self.pcapbasename] if not sigma and self.pcapbasename in sigmapertrace else \
            0.9 if not sigma else sigma
        self.tokenizer = tokenizer
        if filtering is not None:
            self.filter = filtering

    def configure_refinement(self, refinementCallback:Union[Callable, None] = original_refinements, forwardComparator=False,
                            **refinementArgs):
        """
        optional

        :param refinementCallback: The function to use for refinement.
            Existing refinements can be found in segmentHandler.
        :param forwardComparator: If True, the comparator instance is passed to the refinementCallback
            as additional keyword argument with the key "comparator".
        :param refinementArgs: kwargs for the refinement function, e. g., reportFolder or collectedSubclusters
        """
        self.refinement_callback = refinementCallback
        self.refinement_args = refinementArgs
        self.forward_comparator = forwardComparator
        if forwardComparator and not self.dissect_groundtruth:
            raise ValueError("A comparator can only be forwarded to the refinement for evaluation if ground truth "
                             "(see CachedDistances.dissectGroundtruth) is available.")

    def _call_refinement(self):
        if self.refinement_callback is not None:
            self.raw_segmented_messages = self.segmented_messages
            if self.forward_comparator:
                if isinstance(self.refinement_args, dict):
                    self.refinement_args["comparator"] = self.comparator
                else:
                    self.refinement_args = {"comparator": self.comparator}
            # noinspection PyUnresolvedReferences
            if self.refinement_callback.__code__.co_argcount > 1:  # not counting kwargs!
                # assume the second argument is expected to be a distance calculator
                chainedSegments = list(chain.from_iterable(self.segmented_messages))
                print("Refinement: Calculate distance for {} segments...".format(len(chainedSegments)))
                if len(chainedSegments) ** 2 > MemmapDC.max_mem_matrix:
                    refinementDC = MemmapDC(chainedSegments)
                else:
                    refinementDC = DelegatingDC(chainedSegments)
                self.segmented_messages = self.refinement_callback(self.segmented_messages, refinementDC,
                                                                 **self.refinement_args)
            else:
                self.segmented_messages = self.refinement_callback(self.segmented_messages, **self.refinement_args)

    def _create_specimen_loader(self) -> SpecimenLoader:
        return SpecimenLoader(self.pcapfilename, self.layer)

    def _create_comparator(self) -> BaseComparator:
        if self.dissect_groundtruth:
            return MessageComparator(self.specimens, layer=self.layer, debug=self.debug)
        return BaseComparator(self.specimens, layer=self.layer, debug=self.debug)

    def _cache_prefix(self) -> str:
        return "cache-dc" if self.dissect_groundtruth else "cache-dc-nogt"

    def _calc(self):
        """
        dissect and label messages
        """
        print("Load messages from {}...".format(self.pcap_name))
        self.specimens = self._create_specimen_loader()
        self.comparator = self._create_comparator()

        print("Segmenting messages...", end=' ')
        littleEndian = self.tokenizer[-2:] == "le"
        segmentationTime = time.time()
        # select tokenizer by command line parameter
        if self.tokenizer == "tshark":
            if isinstance(self.comparator, MessageComparator):
                # 1. segment messages according to true fields from the labels
                self.segmented_messages = annotate_field_types(self.analyzer_type, self.analysis_args, self.comparator)
            else:
                raise ValueError("tshark tokenizer can only be used with existing (Wireshark) dissector "
                                 "and CachedDistances.dissectGroundtruth set to True.")
        elif self.tokenizer == "4bytesfixed":
            # 2. segment messages into fixed size chunks for testing
            self.segmented_messages = fixed_length_segmenter(4, self.specimens, self.analyzer_type, self.analysis_args)
        elif self.tokenizer in ["nemesys", "nemesysle"]:
            # 3. segment messages by NEMESYS
            if self.tokenizer == "nemesysle":  # little endian version
                segmentsPerMsg = bc_delta_gauss_message_segmentation_le(self.specimens, self.sigma)
            else:
                segmentsPerMsg = bc_delta_gauss_message_segmentation(self.specimens, self.sigma)

            # get analyzer requested by analyzerType/analysisArgs
            self.segmented_messages = MessageAnalyzer.convert_analyzers(
                segmentsPerMsg, self.analyzer_type, self.analysis_args)
            self._call_refinement()
        elif self.tokenizer in ["zeros", "zerosle"]:
            # 4. segment messages into their zero/non-zero parts
            segmentsPerMsg = [(MessageSegment(Value(msg), 0, len(msg.data)),)
                              for msg in self.specimens.message_pool.keys()]
            # .blend(ignoreSingleZeros=True) to omit single zeros
            zeroSlicedMessages = [BlendZeroSlices(list(msg)).blend(littleEndian=littleEndian)
                                  for msg in segmentsPerMsg]
            self.segmented_messages = [CropChars(segs).split() for segs in zeroSlicedMessages]
            self._call_refinement()
        else:
            raise ValueError(f"tokenizer {self.tokenizer} is unknown")

        self.segmentation_time = time.time() - segmentationTime
        print("done.")

        if self.filter:
            chainedSegments = [seg for seg in chain.from_iterable(self.segmented_messages) if
                        seg.length > 1 and set(seg.values) != {0}]
        else:
            chainedSegments = list(chain.from_iterable(self.segmented_messages))

        print("Calculate distance for {} segments...".format(len(chainedSegments)))
        # dc = DistanceCalculator(chainedSegments, reliefFactor=0.33)  # Pairwise similarity of segments: dc.distanceMatrix
        dist_calc_segmentsTime = time.time()
        if len(chainedSegments) ** 2 > MemmapDC.max_mem_matrix:
            self.dc = MemmapDC(chainedSegments)
        else:
            self.dc = DelegatingDC(chainedSegments)
        self.dist_calc_segments_time = time.time() - dist_calc_segmentsTime
        try:
            with open(self.dccachefn, 'wb') as f:
                pickle.dump((self.CACHE_FORMAT_VERSION, self.segmented_messages, self.comparator, self.dc), f, pickle.HIGHEST_PROTOCOL)
            print("Write distances to cache file {}".format(self.dccachefn))
        except MemoryError:
            print("DC could not be cached due to a MemoryError. Removing", self.dccachefn, "and continuing.")
            os.remove(self.dccachefn)

    def _load(self):
        print("Load distances from cache file {}".format(self.dccachefn))
        if not hasattr(numpy, '_core'):
            import sys
            sys.modules['numpy._core'] = numpy.core
            sys.modules['numpy._core.multiarray'] = numpy.core.multiarray
            if hasattr(numpy.core, '_multiarray_umath'):
                sys.modules['numpy._core._multiarray_umath'] = numpy.core._multiarray_umath
        with open(self.dccachefn, 'rb') as f:
            try:
                loaded = pickle.load(f)
            except (AttributeError, EOFError, ModuleNotFoundError, pickle.UnpicklingError) as exc:
                print(f"Cache file {self.dccachefn} is incompatible ({exc}); recalculating...")
                self._calc()
                return
        if not (isinstance(loaded, tuple) and len(loaded) == 4 and loaded[0] == self.CACHE_FORMAT_VERSION):
            print(f"Cache file {self.dccachefn} uses an outdated cache format; recalculating...")
            self._calc()
            return
        _, self.segmented_messages, self.comparator, self.dc = loaded
        if not (isinstance(self.comparator, BaseComparator)
                and isinstance(self.dc, DistanceCalculator)):
            print('Loading of cached distances failed.')
            exit(10)
        if not isinstance(self.comparator, MessageComparator):
            print("Loaded without ground truth from dissector.")
        self.specimens = self.comparator.specimens
        self.segmentation_time, self.dist_calc_segments_time = None, None
        self.is_loaded = True

    def get(self):
        assert self.analysis_title is not None
        assert self.tokenizer is not None
        assert self.pcap_name is not None
        assert self.tokenizer != "nemesys" or self.sigma is not None

        tokenparm = self.tokenizer if self.tokenizer[:7] != "nemesys" else \
            "{}{:.0f}".format(self.tokenizer, self.sigma * 10)
        refine = (self.refinement_callback.__name__ if self.refinement_callback is not None else "raw") \
            + ("le" if self.refinement_args is not None
                       and "littleEndian" in self.refinement_args and self.refinement_args["littleEndian"] else "")
        fnprefix = self._cache_prefix()
        self.dccachefn = os.path.join(cacheFolder, '{}-{}-{}-{}-{}-{}-{}.{}'.format(
            fnprefix, self.analysis_title, tokenparm, "filtered" if self.filter else "all",
            refine,
            self.pcap_name,
            str(self.layer),
            'ddc'))
        if self.disable_cache or not os.path.exists(self.dccachefn):
            self._calc()
        else:
            self._load()

def cache_and_load_dc(pcapfilename: str, analysisTitle: str, tokenizer: str, debug: bool,
                   analyzerType: type, analysisArgs: Tuple=None, sigma: float=None, filtering=False,
                   refinementCallback: Union[Callable, None] = original_refinements,
                   disableCache=False, layer=TOP_LAYER, dissectGroundtruth: bool = True) \
        -> Tuple[SpecimenLoader, BaseComparator, List[Tuple[MessageSegment]], DistanceCalculator, Optional[float],
                 Optional[float]]:
    """
    Legacy, **deprecated**:
    Wrapper around class CachedDistances for backwards compatibility:
        cache or load the DistanceCalculator to or from the filesystem

    >>> from nemere.core.baseAlgorithms import generate_test_segments
    >>> segments = generate_test_segments()
    >>> dc = DistanceCalculator(segments)
    Calculated distances for 37 segment pairs in ... seconds.
    >>> chainedSegments = dc.raw_segments

    :param analysisArgs: Optional arguments to use for instantiating for the given analysis type class.
    :param debug: Set debug flag in MessageComparator.
    :param pcapfilename: File name string of the PCAP to load.
    :param analysisTitle: Text string to use as title/label for this analysis.
    :param layer: Protocol layer to extract from the encapsulation. 1 for the raw frame, -1 for the upmost layer.
    :param tokenizer: The tokenizer to use. One of: "tshark", "4bytesfixed", "nemesys"
    :param sigma: Required only for nemesys: The sigma value to use. If not set,
        the value in sigmapertrace in this module is looked up and if the trace is not known there, use 0.9.
    :param analyzerType: Unused
    :param filtering: Filter out **one-byte** segments and such, just consisting of **zeros**.
    :param disableCache: When experimenting with distances manipulation, deactivate caching!
    :param refinementCallback: The function to use for refinement.
        Existing refinements can be found in segmentHandler.
    :param dissectGroundtruth: Toggle switch to enable or bypass ground truth parsing via tshark dissectors.
    :return:
    """
    fromCache = CachedDistances(pcapfilename, analysisTitle, layer)
    fromCache.dissect_groundtruth = dissectGroundtruth
    fromCache.disable_cache = disableCache
    fromCache.debug = debug
    fromCache.configure_analysis(*analysisArgs)
    fromCache.configure_tokenizer(tokenizer, sigma, filtering)
    fromCache.configure_refinement(refinementCallback)
    fromCache.get()

    assert fromCache.specimens is not None
    assert fromCache.comparator is not None
    assert fromCache.segmented_messages is not None
    assert fromCache.dc is not None

    return fromCache.specimens, fromCache.comparator, fromCache.segmented_messages, fromCache.dc, \
           fromCache.segmentation_time, fromCache.dist_calc_segments_time




def resolve_templates_to_segments(segments: Iterable[AbstractSegment]):
    """
    Resolve a (mixed) list of segments and templates into a list of single segments.
    :param segments: (mixed) list of segments and templates
    :return: list of single segments with all given segments and the base segments of the templates.
    """
    resolvedSegments = list()
    for seg in segments:
        if isinstance(seg, Template):
            resolvedSegments.extend(seg.base_segments)
        else:
            resolvedSegments.append(seg)
    return resolvedSegments



class StartupFilecheck(object):
    def __init__(self, pcapfilename: str, reportFullPath: str=None):
        if not isfile(pcapfilename):
            print('File not found:', pcapfilename)
            exit(1)
        self.pcapfilename = pcapfilename
        self.pcapbasename = basename(pcapfilename)
        self.pcapstrippedname = splitext(self.pcapbasename)[0]
        self._createdReportFolders = set()
        print("\n\nTrace:", self.pcapbasename)

        if reportFullPath is None:
            self.report_full_path = join(reportFolder, self.pcapstrippedname)
            """A path name that is inside the report folder and reflects the pcap base name without extension."""
        else:
            self.report_full_path = reportFullPath
            """A path name that is inside the report folder and reflects the pcap base name without extension."""
        try:
            os.makedirs(self.report_full_path, exist_ok=True)
        except FileExistsError:
            if isdir(self.report_full_path):
                print("Using existing ", self.report_full_path, " as report folder.")
            else:
                print("Path that should be used as report folder is an existing file. Aborting.")
                exit(1)

        self.timestamp = time.time()
        self.timeformated = time.strftime("%Y%m%d-%H%M%S", time.gmtime(self.timestamp))

    def report_with_timestamp(self, inferenceTitle: str=None):
        if inferenceTitle is None:
            reportPathTS = join(self.report_full_path, self.timeformated)
        else:
            reportPathTS = join(self.report_full_path, "{}_{}".format(inferenceTitle, self.timeformated))
        os.makedirs(reportPathTS, exist_ok=True)
        self._createdReportFolders.add(reportPathTS)
        return reportPathTS

    def write_report_metadata(self, dcCacheFile: str=None, scriptRuntime: float=None, targetFolder: str=None):
        targets = {self.report_full_path} | self._createdReportFolders
        if targetFolder is not None:
            targets.add(targetFolder)

        runtime = time.time() - self.timestamp if scriptRuntime is None else scriptRuntime
        for target in targets:
            write_run_metadata(target, self.pcapfilename, dcCacheFile, runtime)

def write_run_metadata(targetFolder: str, pcapfilename: str = None, dcCacheFile: str = None,
                       scriptRuntime: float = None, append: bool = False):
    """
    Write or append execution and environment metadata to run-metadata.md in targetFolder.
    """
    import sys, git, os, time
    from os.path import abspath, exists, join

    if not exists(targetFolder):
        try:
            os.makedirs(targetFolder, exist_ok=True)
        except Exception:
            pass

    try:
        repo = git.Repo(search_parent_directories=True)
        try:
            branch = repo.active_branch.name
        except Exception:
            branch = "detached"
        commit = f"{repo.head.object.hexsha} ({branch})"
    except Exception:
        commit = "unknown"

    timeformat = "%d.%m.%Y %H:%M:%S %Z"

    lines = {
        "fullCommandLine": " ".join(sys.argv),
        "absolutepcapfilename": abspath(pcapfilename) if pcapfilename else "n/a",
        "dcCacheFile": "n/a" if dcCacheFile is None else dcCacheFile,
        "gitCommit": commit,
        "currentTime": time.strftime(timeformat),
        "scriptRuntime": "{:.3f} s".format(scriptRuntime) if scriptRuntime is not None else "n/a",
        "host": os.uname().nodename,
    }

    mode = "a" if append else "w"
    try:
        with open(join(targetFolder, "run-metadata.md"), mode) as md:
            if not append or md.tell() == 0:
                md.write("# Report Metadata\n\n")
            md.writelines(f"{k}: {v}\n\n" for k, v in lines.items())
    except Exception as e:
        print(f"Warning: Could not write run-metadata.md to {targetFolder}: {e}")


class TrueOverlays(object):
    """
    Count and the amount of (falsely) inferred boundaries in the scope of each true field.
    """
    def __init__(self, trueSegments: Dict[str, Sequence[MessageSegment]],
                 inferredSegments: List[Sequence[MessageSegment]], comparator: MessageComparator, minLen=3):
        self.true_segments = trueSegments
        self.comparator = comparator
        self.inferred_segments = inferredSegments
        # at least minLen bytes long
        self.keys_for_longer = [k for k, segs in self.true_segments.items() if any(len(s) >= minLen for s in segs)]
        self.true_names_overlay = defaultdict(defaultdict)
        self._classify_true_names_overlays()
        self.true_names_overlay_counters = self._true_overlay_counters()
        # maxoverlaysegcount = max(cnt.keys() for cnt in self.trueNamesOverlayCounters.values())

    def _classify_true_names_overlays(self):
        # sort the inferred segments per true segment by type of overlapping
        for k4l in self.keys_for_longer:
            for seg in self.true_segments[k4l]:
                inf4msg = inferred_for_segment(seg, self.inferred_segments)
                # inferred field overlapping
                overlapping = [i4m for i4m in inf4msg if is_overlapping(seg, i4m)]
                # true and inferred fields match exactly
                # .. t .. t ..
                # .. i .. i ..
                if len(overlapping) == 1 and \
                        seg.offset == overlapping[0].offset and seg.next_offset == overlapping[0].next_offset:
                    self.true_names_overlay[k4l][seg] = 0
                # overspecific inference: true field overlaps by multiple inferred segments
                # .. t ......... t ..
                #   .. i .. i .. i ..
                elif len(overlapping) > 1:
                    self.true_names_overlay[k4l][seg] = len(overlapping)
                # underspecific inference: true field is only substring of an inferred
                #   .. t .. t ..
                # .. i ......... i ..
                else:  # len(overlapping) == 1 and (seg.offset < overlapping[0].offset or seg.nextOffset > overlapping[0].nextOffset)
                    self.true_names_overlay[k4l][seg] = -1

    def _true_overlay_counters(self):
        # amount of (falsely) inferred boundaries in the scope of each true field per true field name.
        return {fname: Counter(segcnt.values()) for fname, segcnt in
                                    self.true_names_overlay.items()}  # type: Dict[str, Counter]

    _cutoff = 10
    _cntheaders = ["Field name  /  inf per true", "min len", "max len", "sum", "all nulls",
                                           "underspecific", "exact"] \
                  + list(range(2, _cutoff)) + [f"> {_cutoff-1} (segments too many)"]

    def _cnttable(self):
         return [[fname,
                     min(len(s) for s in self.true_segments[fname]), max(len(s) for s in self.true_segments[fname]),
                     len(self.true_segments[fname]),
                     sum(set(s.values) == {0} for s in self.true_segments[fname])
                     ] + [
            cnt[c] if c in cnt else None for c in [-1, 0] + list(range(2, TrueOverlays._cutoff))
        ] + [sum(c for k, c in cnt.items() if k >= TrueOverlays._cutoff)]
                    for fname, cnt in self.true_names_overlay_counters.items()]

    def __repr__(self):
        """
        Arrange the data of trueNamesOverlayCounters in a table like this:

        # Field name  /  inf per true | underspecific | exact | 1 | 2 | 3 | 4 | ... | > 10 | (segments too many)
        # wlan.fixed.ftm.param.delim2 |       50      |  21   | ...
        # wlan.tag.oui                |               |   3   | ...
        # wlan.fixed.ftm_toa          | ...

        :return: Visual table
        """
        cnttable = self._cnttable()
        return tabulate(cnttable, headers=TrueOverlays._cntheaders)

    def to_csv(self, folder: str):
        import csv
        csvPath = join(folder, type(self).__name__ + ".csv")
        if exists(csvPath):
            raise FileExistsError("Will not overwrite existing file " + csvPath)
        with open(csvPath, 'w') as csvFile:
            cntcsv = csv.writer(csvFile)  # type: csv.writer
            cntcsv.writerow(self._cntheaders)
            cntcsv.writerows(self._cnttable())

    @staticmethod
    def uniq_sort(someSegs: Dict[str, Sequence[MessageSegment]]):
        # remove double values by adding into dicts
        uniqSegs = {fname: {s.values: s for s in segs} for fname, segs in someSegs.items()}
        sortedSegs = {fname: sorted(segs.values(), key=lambda s: s.values) for fname, segs in uniqSegs.items()}
        return sortedSegs

    def filter_underspecific(self):
        """
        true segments that are not all nulls and underspecific / sorted by segment value
        :return:
        """
        filteredSegs = {fname: (s for s, c in segolc.items() if set(s.values) != {0} and c < 0)
                        for fname, segolc in self.true_names_overlay.items()}
        return TrueOverlays.uniq_sort(filteredSegs)

    def filter_overspecific(self, segCnt: int=3):
        # true segments that are not all nulls and (+2/+3/*) inferred
        filteredSegs = {fname: (s for s, c in segolc.items() if set(s.values) != {0} and c == segCnt)
                        for fname, segolc in self.true_names_overlay.items()}
        return TrueOverlays.uniq_sort(filteredSegs)

    def print_segment_contexts(self, trueSegments: Dict[str, Sequence[MessageSegment]], maxlines=10):
        """
        print the selected fields for reference
        :param trueSegments:
        :param maxlines: Limit output per field category to this number, no limit if <= 0
        """
        for lab, segs in trueSegments.items():
            if len(segs) > 0:
                print("\n" "# #", lab)
                if maxlines > 0:
                    truncatedSegs = segs[:maxlines]
                else:
                    truncatedSegs = segs
                mark_seg_near_match(truncatedSegs, self.inferred_segments, self.comparator, 3)
            # for seg in segs:
            #     # inf4msg = inferred4segment(seg, self.inferredSegments)
            #     # overlapping = [i4m for i4m in inf4msg if isOverlapping(seg, i4m)]
            #     # # print(overlapping)
            #     # if len(overlapping) == 1:
            #     #     # print("match or inferred larger. continuing")
            #     #     continue
            #     markSegNearMatch(seg, self.inferredSegments, 3)


class TrueDataTypeOverlays(TrueOverlays):
    def __init__(self, trueSegmentedMessages: Dict[AbstractMessage, Tuple[TypedSegment]],
                 inferredSegments: List[Sequence[MessageSegment]], comparator: MessageComparator, minLen: int = 3):
        # all true fields of one data type
        trueDataTypes = defaultdict(list)
        for seg in (seg for msgsegs in trueSegmentedMessages.values() for seg in msgsegs):
            trueDataTypes[seg.fieldtype].append(seg)
        super().__init__(trueDataTypes, inferredSegments, comparator, minLen)


class TrueFieldNameOverlays(TrueOverlays):
    def __init__(self, trueSegmentedMessages: Dict[AbstractMessage, Tuple[TypedSegment]],
                 inferredSegments: List[Sequence[MessageSegment]], comparator: MessageComparator, minLen: int = 3):
        # all true fields of one field type (tshark name)
        trueFieldNames = defaultdict(list)
        for absmsg, msgsegs in trueSegmentedMessages.items():
            pm = comparator.parsed_messages[comparator.specimens.message_pool[absmsg]]
            fnames = pm.get_field_names()
            # here we assume that the fnames and msgsegs are in the same order (and have the same amount),
            # which should be the case if ParsedMessage works correctly and trueSegmentedMessages was not tampered with.
            assert len(msgsegs) == len(fnames)
            for seg, fna in zip(msgsegs, fnames):
                trueFieldNames[fna].append(seg)
        super().__init__(trueFieldNames, inferredSegments, comparator, minLen)


class TitleBuilder(object):
    """Builds readable strings from the configuration parameters of the analysis."""
    def __init__(self, tokenizer, refinement = None, sigma = None, clusterer = None):
        self.tokenizer = tokenizer
        self.refinement = refinement
        self._clusterer = clusterer
        self.post_process = None  # multiple. to be adjusted dynamically

        self.sigma = sigma

    @property
    def token_params(self):
        return f"sigma {self.sigma}" if self.tokenizer[:7] == "nemesys" else None

    @property
    def clusterer(self):
        return type(self._clusterer).__name__

    @clusterer.setter
    def clusterer(self, val):
        self._clusterer = val

    @property
    def cluster_params(self):
        from nemere.inference.templates import DBSCANsegmentClusterer, HDBSCANsegmentClusterer, OPTICSsegmentClusterer
        from sklearn.cluster import DBSCAN, OPTICS
        from hdbscan import HDBSCAN
        if isinstance(self._clusterer, (DBSCANsegmentClusterer, DBSCAN)):
            return f"eps {self._clusterer.eps:.3f} ms {self._clusterer.min_samples}"
        elif isinstance(self._clusterer, (HDBSCANsegmentClusterer, HDBSCAN)):
            return f"mcs {self._clusterer.min_cluster_size} ms {self._clusterer.min_samples}"
        elif isinstance(self._clusterer, (OPTICSsegmentClusterer, OPTICS)):
            return f"ms {self._clusterer.min_samples} maxeps {self._clusterer.max_eps}"

    @property
    def plot_title(self):
        plotTitle = self.tokenizer
        if self.token_params is not None: plotTitle += "-" + self.token_params
        if self.refinement is not None: plotTitle += "-" + self.refinement
        plotTitle += " " + self.clusterer + " " + self.cluster_params
        if self.post_process is not None: plotTitle += " " + self.post_process
        return plotTitle

    @property
    def dict(self):
        return {
            "tokenizer": self.tokenizer,
            "tokenParams": self.token_params,
            "refinement": self.refinement,
            "clusterer": self.clusterer,
            "clusterParams": self.cluster_params,
            "postProcess": self.post_process
            }


class TitleBuilderSens(TitleBuilder):
    """include Sensitivitiy from clusterer in title"""
    @property
    def cluster_params(self):
        from nemere.inference.templates import DBSCANsegmentClusterer
        if isinstance(self._clusterer, DBSCANsegmentClusterer):
            return f"S {self._clusterer.S:.1f} eps {self._clusterer.eps:.3f} ms {self._clusterer.min_samples}"
        else:
            return super().cluster_params


def seg_is_typed(someSegment):
    return isinstance(someSegment, (TypedTemplate, TypedSegment))


uulmColors = {
    "uulm"       : "#7D9AAA",  # blue-gray
    "uulm-akzent": "#A9A28D",  # beige
    "uulm-in"    : "#A32638",  # magenta
    "uulm-med"   : "#26247C",  # bluish
    "uulm-mawi"  : "#56AA1C",  # green
    "uulm-nawi"  : "#BD6005"   # orange
}
