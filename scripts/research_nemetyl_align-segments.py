"""
Evaluation implementation for NEMETYL, the NEtwork MEssage TYpe identification by aLignment.
INFOCOM 2020.

Use different segmenters to tokenize messages and align segments on the similarity of their "personality"
derived from the segments' features.
This script uses groundtruth about field segmentation by tshark dissectors to evaluate the quality.
Thus, it takes a PCAP trace of a known protocol, dissects each message into their fields and compares the results to
the selected heuristic segmenter.

The selected segmenter yields segments from each message. These segments are analyzed by the given analysis method
which is used as feature to determine their similarity. Similar fields are then aligned.
"""

import csv
from collections import Counter, defaultdict
from itertools import chain
import os
from os.path import exists, join
from typing import List, Tuple, Union, Dict

import IPython
import numpy
from tabulate import tabulate

from nemere.alignment.alignMessages import TypeIdentificationByAlignment
from nemere.alignment.clusterMerging import ClusterClusterer
from nemere.alignment.hirschbergAlignSegments import HirschbergOnSegmentSimilarity
from nemere.core.baseAlgorithms import ecdf
from nemere.core.cli import (
    build_argument_parser,
    bootstrap_runner,
    ALL_TOKENIZERS,
    DEFAULT_REFINEMENT_METHODS,
)
from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    CachedDistances,
    TitleBuilder,
    writePerformanceStatistics,
    analyses,
)
from nemere.core.message import RawMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.core.reportWriter import IndividualClusterReport, CombinatorialClustersReport
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import ClusterAutoconfException, DistanceCalculator
from nemere.visualization.multiPlotter import MultiMessagePlotter

# https://stackoverflow.com/questions/15639779/why-does-multiprocessing-use-only-a-single-core-after-i-import-numpy
os.system("taskset -p 0xffffffffffffffffff %d" % os.getpid())

debug = False

# fix the analysis method to VALUE
analysis_method = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
tokenizers = ('tshark', '4bytesfixed', 'nemesys', 'zeros')
roundingprecision = 10**8


# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
# # # Evaluation helpers  # # # # # # # # # # # # # # # # #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # #


def delign(segseqA):
    return [s for s in segseqA if s >= -1]

# realign
def relign(segseqA, segseqB, dc: DistanceCalculator):
    hirsch = HirschbergOnSegmentSimilarity(dc.similarityMatrix())
    return hirsch.align(dc.segments2index([s for s in segseqA if isinstance(s, MessageSegment)]),
                        dc.segments2index([s for s in segseqB if isinstance(s, MessageSegment)]))

def columnOfAlignment(alignedSegments: List[List[MessageSegment]], colnum: int):
    return [msg[colnum] for msg in alignedSegments]

# noinspection PyShadowingNames
def column2first(dc: DistanceCalculator, alignedSegments: List[List[MessageSegment]], colnum: int):
    """
    Similarities of entries 1 to n of one column to its first (not None) entry.

    :param dc:
    :param alignedSegments:
    :param colnum:
    :return:
    """
    column = [msg[colnum] for msg in alignedSegments]

    # strip Nones
    nonepos = [idx for idx, seg in enumerate(column) if seg is None]
    stripedcol = [seg for seg in column if seg is not None]

    # noinspection PyTypeChecker
    disulist = list(dc.distancesSubset(stripedcol[0:1], stripedcol[1:]).tolist())  # type: list
    dists2first = ["- (reference)"] + disulist[0]  # type: List[Union[str, None]]

    # re-insert Nones
    for idx in nonepos:
        dists2first.insert(idx, None)

    # transpose
    d2ft = list(map(list, zip(column, dists2first)))
    return d2ft

def printSegDist(d2ft: List[Tuple[MessageSegment, float]]):
    print(tabulate([(s.bytes.hex() if isinstance(s, MessageSegment) else "-", d) for s, d in d2ft],
                   headers=['Seg (hex)', 'Distance'], floatfmt=".4f"))

# noinspection PyShadowingNames
def seg2seg(dc: DistanceCalculator, alignedSegments: List[List[MessageSegment]],
            coordA: Tuple[int, int], coordB: Tuple[int, int]):
    """
    Distance between segments that are selected by coordinates in an alignment

    :param dc: DistanceCalculator holding the segment distances.
    :param alignedSegments: 2-dimensional list holding the alignment
    :param coordA: Coordinates of segment A within the alignment
    :param coordB: Coordinates of segment B within the alignment
    :return:
    """
    segA = alignedSegments[coordA[0]][coordA[1]]
    print(segA)
    segB = alignedSegments[coordB[0]][coordB[1]]
    print(segB)
    return dc.pairDistance(segA, segB)

# noinspection PyShadowingNames
def quicksegmentTuple(dc: DistanceCalculator, segment: MessageSegment):
    return dc.segments2index([segment])[0], segment.length, tuple(segment.values)

def epsautoconfeval(epsilon, plotTitle, tyl: TypeIdentificationByAlignment, specimens, filechecker: StartupFilecheck):
    """
    investigate distance properties for clustering autoconfiguration
    plots of k-nearest-neighbor distance histogram and "knee"

    See SegmentedMessages#autoconfigureDBSCAN

    :param plotTitle: Part of plot's filename and header
    :param epsilon The manually determined "best" epsilon for comparison
    :return:
    """
    neighbors = tyl.sm.neighbors()

    mmp = MultiMessagePlotter(specimens, "knn-distance-funtion_" + plotTitle, 1, 2,
                              isInteractive=False)
    mmp.axes[0].axhline(epsilon, label="manually determined eps={:0.2f}".format(epsilon), c="red")
    mmp.axes[1].axhline(epsilon, label="manually determined eps={:0.2f}".format(epsilon), c="red")

    krange = (0, 16, 1)

    for k in range(*krange):
        knearest = sorted([nfori[k][1] for nfori in neighbors])
        mmp.plotToSubfig(1, knearest, alpha=.4, label="k={}".format(k))

    # smoothing approach
    from scipy.ndimage import gaussian_filter1d
    from math import log

    sigma = log(len(neighbors))
    knearest = dict()
    smoothknearest = dict()
    seconddiff = dict()  # type: Dict[int, numpy.ndarray]
    seconddiffMax = (0, 0, 0)

    # can we omit k = 0 ?
    #   --> No - recall and even more so precision deteriorates for dns and dhcp (1000s)
    for k in range(0, len(neighbors) // 10):  # round(2*log(len(neighbors)))
        knearest[k] = sorted([nfori[k][1] for nfori in neighbors])
        smoothknearest[k] = gaussian_filter1d(knearest[k], sigma)
        # max of second difference (maximum upwards curvature) as knee
        seconddiff[k] = numpy.diff(smoothknearest[k], 2)
        seconddiffargmax = seconddiff[k].argmax()
        # noinspection PyArgumentList
        diffrelmax = seconddiff[k].max() / smoothknearest[k][seconddiffargmax]
        if 2*sigma < seconddiffargmax < len(neighbors) - 2*sigma and diffrelmax > seconddiffMax[2]:
            seconddiffMax = (k, seconddiffargmax, diffrelmax)

    # prepare to plot the smoothed nearest neighbor distribution and its second derivative
    k = seconddiffMax[0]
    x = seconddiffMax[1] + 1

    mmp.plotToSubfig(0, smoothknearest[k], label="smooth k={}, sigma={:.2f}".format(k, sigma), alpha=.4)
    mmp.plotToSubfig(1, smoothknearest[k], label="smooth k={}, sigma={:.2f}".format(k, sigma), alpha=1, color='blue')
    mmp.plotToSubfig(0, knearest[k], alpha=.4)

    ax0twin = mmp.axes[0].twinx()
    mmp.plotToSubfig(ax0twin, [None] + seconddiff[k].tolist(), linestyle='dotted',
                     color='magenta', alpha=.4)

    epsilon = smoothknearest[k][x]

    mmp.axes[0].axhline(epsilon, linestyle='dashed', color='blue', alpha=.4,
                        label="curvature max {:.2f} of k={}".format(
                            epsilon, k))
    mmp.axes[0].axvline(x, linestyle='dashed', color='blue', alpha=.4)

    mmp.writeOrShowFigure(filechecker.reportFullPath)
    del mmp

    return epsilon


def printm4c(clusters, selected, printer):
    """Print messages for clusters."""
    for lab, msgs in clusters.items():
        if lab in selected:
            print("\n\nCluster", lab, "\n")
            for msg in msgs:
                printer(msg)

def selectField(comparator, specimens, field, clusters, selected):
    valCounter = dict()
    for lab, msgs in clusters.items():
        if lab in selected:
            print("\n\nCluster", lab, "\n")
            valCounter[lab] = Counter(chain.from_iterable(
                comparator.parsedMessages[specimens.messagePool[msg[0].message]].getValuesByName(
                    field) for msg in msgs))
            print(valCounter[lab])
    return valCounter

def singularFields(clusters, cmp):
    fields = defaultdict(lambda: defaultdict(set))
    for lab, msgs in clusters.items():
        for msg in msgs:
            pm = cmp.parsedMessages[cmp.specimens.messagePool[msg[0].message]]
            for fn in pm.getFieldNames():
                fields[lab][fn].update(pm.getValuesByName(fn))
    single = {lab: {fn: next(iter(val)) for fn, val in fnval.items() if len(val) == 1}
              for lab, fnval in fields.items()}
    return fields, single

def discriminators(single, selectcount):
    elgnis = defaultdict(dict)
    for lab, fnval in single.items():
        for fn, val in fnval.items():
            elgnis[fn][lab] = val
    return elgnis, {fn: {lab: val for lab, val in labval.items()} for fn, labval in elgnis.items()
                    if selectcount * 0.5 == len(set(labval.values()))}


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Analyze fields as segments of messages and align on the similarity of their feature "personality".',
        pcap=True,
        interactive=True,
        layer=True,
        endian=True,
        tokenizer=tokenizers,
        tokenizer_default="tshark",
        sigma=True,
        sigma_default=0.9,
        refinement=DEFAULT_REFINEMENT_METHODS,
        refinement_default=DEFAULT_REFINEMENT_METHODS[-2],
        plots=True,
        merging=True,
    )
    parser.add_argument('-r', '--no-groundtruth', default=False, action='store_true',
                        help='Do not load/parse groundtruth dissections via tshark.')
    args = parser.parse_args()

    ctx = bootstrap_runner(
        args,
        analysis_title=analysis_method,
        sigma_default=0.9,
        dissect_groundtruth=not args.no_groundtruth,
        debug=debug,
        init_cached_distances=True,
    )
    filechecker = ctx.filechecker
    withplots = ctx.with_plots
    littleendian = ctx.little_endian
    tokenizer = ctx.tokenizer
    fromCache = ctx.from_cache

    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed. The protocol in this trace cannot be inferred. "
              "The original exception message was:\n", e)
        exit(10)
    segmentedMessages = fromCache.segmentedMessages
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc
    segmentationTime, dist_calc_segmentsTime = fromCache.segmentationTime, fromCache.dist_calc_segmentsTime

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Start the NEMETYL inference process
    # # # # # # # # # # # # # # # # # # # # # # # #
    tyl_kwargs = ctx.merging_params if ctx.merging_params is not None else {}
    tyl = TypeIdentificationByAlignment(dc, segmentedMessages, tokenizer, specimens.messagePool, **tyl_kwargs)
    # # # # # # # # # # # # # # # # # # # # # # # #

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Calculate Alignment-Score and CLUSTER messages
    # # # # # # # # # # # # # # # # # # # # # # # #
    tyl.clusterMessages()
    inferenceParams = TitleBuilder(tokenizer, args.refinement, args.sigma, tyl.clusterer)
    # # # # # # # # # # # # # # # # # # # # # # # #
    if withplots:
        print("Plot distances...")
        from nemere.visualization.distancesPlotter import DistancesPlotter
        dp = DistancesPlotter(specimens, 'message-distances_' + inferenceParams.plotTitle, False)
        dp.plotManifoldDistances(
            [specimens.messagePool[seglist[0].message] for seglist in segmentedMessages],
            tyl.sm.distances, tyl.labels)
        dp.writeOrShowFigure(filechecker.reportFullPath)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # DEBUG and TESTING
    # # # # # # # # # # # # # # # # # # # # # # # #
    if withplots:
        epsConfirm = epsautoconfeval(tyl.eps, tokenizer +
                                     (f"-s{args.sigma}-{args.refinement}" if tokenizer[:7] == "nemesys" else ""),
                                     tyl, specimens, filechecker)
    # # # # # # # # # # # # # # # # # # # # # # # #
    # DEBUG and TESTING
    # # # # # # # # # # # # # # # # # # # # # # # #

    groundtruth = None
    if not args.no_groundtruth and hasattr(comparator, "parsedMessages") and comparator.parsedMessages:
        groundtruth = {msg: pm.messagetype for msg, pm in comparator.parsedMessages.items()}
        for msg, mtype in groundtruth.items():
            msg.messageType = mtype
    minCsize = numpy.log(len(segmentedMessages))

    fullClusterReport = None
    if groundtruth is not None:
        # # # # # # # # # # # # # # # # # # # # # # # #
        # write message clustering statistics to csv
        # # # # # # # # # # # # # # # # # # # # # # # #
        fullClusterReport = IndividualClusterReport(groundtruth, filechecker)
        fullClusterReport.write(tyl.messageObjClusters, inferenceParams.dict)

        fullCombinReport = CombinatorialClustersReport(groundtruth, filechecker)
        fullCombinReport.write(tyl.messageObjClusters, inferenceParams.dict)

        # min cluster size
        inferenceParams.postProcess = "minCsize"
        noisekey = 'Noise' if 'Noise' in tyl.messageObjClusters else -1
        filteredClusters = {k: v for k, v in tyl.messageObjClusters.items() if len(v) >= minCsize}
        filteredClusters[noisekey] = list() if noisekey not in filteredClusters else filteredClusters[noisekey].copy()
        filteredClusters[noisekey].extend(s for k, v in tyl.messageObjClusters.items()
                                          if len(v) < minCsize for s in v)
        filteredCombinReport = CombinatorialClustersReport(groundtruth, filechecker)
        filteredCombinReport.write(filteredClusters, inferenceParams.dict)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # ALIGN cluster members
    # # # # # # # # # # # # # # # # # # # # # # # #
    tyl.alignClusterMembers()
    # # # # # # # # # # # # # # # # # # # # # # # #

    # # # # # # # # # # # # # # # # # # # # # # # #
    # SPLIT clusters based on fields without rare values
    # # # # # # # # # # # # # # # # # # # # # # # #
    if groundtruth is not None and fullClusterReport is not None:
        inferenceParams.postProcess = tyl.splitClusters(
            runtitle=inferenceParams.dict,
            trace=filechecker.pcapstrippedname,
            clusterPrecisions={cs[0]: cs[2] for cs in fullClusterReport.precisionRecallList if cs is not None})
    else:
        inferenceParams.postProcess = tyl.splitClusters()
    # # # # # # # # # # # # # # # # # # # # # # # #
    if withplots:
        print("Plot distances...")
        from nemere.visualization.distancesPlotter import DistancesPlotter
        dp = DistancesPlotter(specimens, 'message-distances_' + inferenceParams.plotTitle, False)
        dp.plotManifoldDistances(
            [specimens.messagePool[seglist[0].message] for seglist in segmentedMessages],
            tyl.sm.distances, tyl.labels)
        dp.writeOrShowFigure(filechecker.reportFullPath)

    if groundtruth is not None:
        splitClusterReport = IndividualClusterReport(groundtruth, filechecker)
        splitClusterReport.write(tyl.messageObjClusters, inferenceParams.dict)

        splitCombinReport = CombinatorialClustersReport(groundtruth, filechecker)
        splitCombinReport.write(tyl.messageObjClusters, inferenceParams.dict)

        # min cluster size
        inferenceParams.postProcess += "-minCsize"
        noisekey = 'Noise' if 'Noise' in tyl.messageObjClusters else -1
        filteredClusters = {k: v for k, v in tyl.messageObjClusters.items() if len(v) >= minCsize}
        filteredClusters[noisekey] = list() if noisekey not in filteredClusters else filteredClusters[noisekey].copy()
        filteredClusters[noisekey].extend(s for k, v in tyl.messageObjClusters.items()
                                          if len(v) < minCsize for s in v)
        filteredSplitCombinReport = CombinatorialClustersReport(groundtruth, filechecker)
        filteredSplitCombinReport.write(filteredClusters, inferenceParams.dict)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Check for cluster MERGE candidates
    inferenceParams.postProcess = tyl.mergeClusters()

    if groundtruth is not None:
        mergedClusterReport = IndividualClusterReport(groundtruth, filechecker)
        mergedClusterReport.write(tyl.messageObjClusters, inferenceParams.dict)

        mergedCombinReport = CombinatorialClustersReport(groundtruth, filechecker)
        mergedCombinReport.write(tyl.messageObjClusters, inferenceParams.dict)

        inferenceParams.postProcess += "-minCsize"
        noisekey = 'Noise' if 'Noise' in tyl.messageObjClusters else -1
        filteredMerged = {k: v for k, v in tyl.messageObjClusters.items() if len(v) >= minCsize}
        filteredMerged[noisekey] = list() if noisekey not in filteredMerged else filteredMerged[noisekey].copy()
        filteredMerged[noisekey].extend(s for k, v in tyl.messageObjClusters.items()
                                        if len(v) < minCsize for s in v)
        filteredMergedCombinReport = CombinatorialClustersReport(groundtruth, filechecker)
        filteredMergedCombinReport.write(filteredMerged, inferenceParams.dict)

    writePerformanceStatistics(
        specimens, tyl.clusterer, inferenceParams.plotTitle,
        segmentationTime, dist_calc_segmentsTime,
        tyl.dist_calc_messagesTime, tyl.cluster_params_autoconfTime, tyl.cluster_messagesTime, tyl.align_messagesTime
    )
    filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # write alignments to csv
    csvpath = join(filechecker.reportFullPath,
                   f"NEMETYL-symbols-{inferenceParams.plotTitle}-{filechecker.pcapstrippedname}.csv")
    if not exists(csvpath):
        print('Write alignments to {}...'.format(csvpath))
        with open(csvpath, 'w', newline='') as csvfile:
            symbolcsv = csv.writer(csvfile)
            symbolcsv.writerow(["Cluster", "Type", "frame.time_epoch", "Field", "Alignment"])
            for clunu, clusg in tyl.alignedClusters.items():
                symbolcsv.writerows(
                    [clunu,
                     (groundtruth[comparator.messages[next(seg for seg in msg if seg is not None).message]]
                      if groundtruth is not None and comparator.messages[next(seg for seg in msg if seg is not None).message] in groundtruth
                      else "unknown"),
                     next(seg for seg in msg if seg is not None).message.date]
                    + [sg.bytes.hex() if sg is not None else '' for sg in msg] for msg in clusg
                )
    else:
        print("Symbols not saved. File {} already exists.".format(csvpath))
        # if not in interactive mode, drop to an IPython shell nevertheless to prevent losing results.
        if not args.interactive:
            IPython.embed()
    # # # # # # # # # # # # # # # # # # # # # # # #


    if args.interactive:
        IPython.embed()
