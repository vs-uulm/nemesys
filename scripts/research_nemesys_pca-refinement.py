"""
Implementation for evaluating NEMEPCA, the
**PCA-refined NEMESYS: NEtwork MEssage Syntax analysYS**
message format inference method with a KNOWN protocol.

Infer messages from PCAPs by the NEMESYS approach (BCDG-segmentation)
and write the inference result to the terminal. Finally, drop to an IPython console
and expose API to interact with the result.
"""

import csv
import time
from collections import Counter
from os.path import exists, join
from typing import Any, List, Sequence, Tuple, Union, Dict

import IPython
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy

from nemere.core import reportWriter
from nemere.core.cli import build_argument_parser, bootstrap_runner, PCA_REFINEMENT_METHODS
from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    CachedDistances,
    TrueFieldNameOverlays,
    TrueDataTypeOverlays,
    analyses,
    annotateFieldTypes,
)
from nemere.core.message import AbstractMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segmentHandler import (
    symbolsFromSegments,
    isExtendedCharSeq,
)
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.inference.templates import FieldTypeTemplate, FieldTypeContext, ClusterAutoconfException
from nemere.validation.dissectorMatcher import DissectorMatcher, MessageComparator
from nemere.visualization.simplePrint import ComparingPrinter, markSegNearMatch

debug = False

# fix the analysis method to VALUE
analysisTitle = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
# use NEMESYS segments
tokenizer = 'nemesys'


def inferredFEs4segment(segment: MessageSegment, segmentedMessages: List[Sequence[MessageSegment]]) -> List[int]:
    """
    Determine all the field ends from segmentedMessages in the message of the one given segment.

    :param segment: The segment of which to get all field ends from the same message
    :param segmentedMessages: The segmented messages to search in
    :return: The field ends in the same message
    """
    from nemere.visualization.simplePrint import inferred4segment
    return [infs.nextOffset for infs in inferred4segment(segment, segmentedMessages)]


def plotComponentAnalysis(pcaRelocator: RelocatePCA, eigValnVec: Tuple[numpy.ndarray, numpy.ndarray],
                          relocateFromEnd: List[int], reportFolder: str, comparator=None):
    # # # # # # # # # # # # # # # # # # # # # # # #
    # Count true boundaries for the segments' relative positions
    trueOffsets = list()
    if comparator is not None:
        for bs in pcaRelocator.similarSegments.baseSegments:
            fe = comparator.fieldEndsPerMessage(bs.analyzer.message)
            offs, nxtOffs = pcaRelocator.similarSegments.paddedPosition(bs)
            trueOffsets.extend(o - offs for o in fe if offs <= o <= nxtOffs)
    truOffCnt = Counter(trueOffsets)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # plot principal components
    compFig = plt.figure()
    compAx = compFig.add_subplot(1, 1, 1)

    try:
        if pcaRelocator.principalComponents is None:
            eigVsorted = list(reversed(sorted(
                [(eigValnVec[0][i], eigValnVec[1][:, i]) for i in range(pcaRelocator.similarSegments.length)],
                key=lambda x: x[0])))
            eigVecS = numpy.array([colVec[1] for colVec in eigVsorted]).T
            noPrinComps = True
        else:
            eigVsorted = list(reversed(sorted([(ev, colVec) for ev, colVec in zip(
                eigValnVec[0][pcaRelocator.principalComponents], pcaRelocator.contribution.T)],
                                              key=lambda x: x[0])))
            eigVecS = numpy.array([colVec[1] for colVec in eigVsorted]).T
            noPrinComps = False

        lines = compAx.plot(eigVecS)  # type: List[plt.Line2D]
        for i, (l, ev) in enumerate(zip(lines, [eigVal[0] for eigVal in eigVsorted])):
            l.set_label(repr(i + 1) + ", $\\lambda=$" + "{:.1f}".format(ev))

        # mark correct boundaries with the intensity (alpha) of the relative offset
        if len(truOffCnt) > 0:
            maxCnt = max(truOffCnt.values())
            for offs, cnt in truOffCnt.most_common():
                compAx.axvline(offs - 0.5, color="black", linewidth=.5, alpha=cnt / maxCnt)
        # mark reallocations
        for rfe in relocateFromEnd:
            compAx.scatter(rfe - 0.5, 0, c="red")
        compAx.xaxis.set_major_locator(ticker.MultipleLocator(1))
        compAx.legend()
        if noPrinComps:
            compFig.suptitle("Sorted Eigenvectors - Cluster " + pcaRelocator.similarSegments.fieldtype)
        else:
            compFig.suptitle("Principal Eigenvectors (with Eigenvalue > {:.0f}) - Cluster ".format(
                pcaRelocator.screeThresh) + pcaRelocator.similarSegments.fieldtype)
        compFig.savefig(join(reportFolder, "component-analysis_{}.pdf".format(pcaRelocator.similarSegments.fieldtype)))
    except Exception as e:
        print("\n\n### {} ###\n\n".format(e))
        if debug:
            IPython.embed()
    finally:
        plt.close(compFig)


def plotRecursiveComponentAnalysis(relocateFromEnd: Union[dict, list], reportFolder: str, withPlots: bool, comparator=None) -> bool:
    """
    Support for subclustering, where the method returns a dict of relevant information about each subcluster.
    """
    if isinstance(relocateFromEnd, dict):
        for sc in relocateFromEnd.values():
            if not plotRecursiveComponentAnalysis(sc[0], reportFolder, withPlots, comparator):
                if withPlots:
                    plotComponentAnalysis(sc[3], sc[1], sc[0], reportFolder, comparator)
        return True
    else:
        return False


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Cluster NEMESYS segments of messages according to similarity and evaluate PCA refinement against ground truth.',
        pcap=True,
        interactive=True,
        sigma=True,
        sigma_default=0.9,
        layer=True,
        endian=True,
        refinement=PCA_REFINEMENT_METHODS,
        refinement_default=PCA_REFINEMENT_METHODS[-1],
        plots=True,
        plots_help='Generate plots of true field types and their distances.',
    )
    parser.add_argument('-r', '--no-groundtruth', '--no-ground-truth', dest='no_groundtruth',
                        action='store_true',
                        help='Do not parse ground truth dissection from tshark dissector (skip verification/statistics).')
    args = parser.parse_args()

    args.tokenizer = tokenizer
    filechecker = StartupFilecheck(args.pcapfilename)
    withPlots = args.with_plots
    analyzerType = analyses[analysisTitle]
    analysisArgs = None

    refinement = args.refinement if args.refinement is not None else "un"
    refinementTitle = f"{tokenizer}-s{args.sigma:.1f}_{refinement}-refined"
    report_folder = filechecker.reportWithTimestamp(refinementTitle)

    # for PCA refinement evaluation
    collectedSubclusters: List[Union[RelocatePCA, FieldTypeContext]] = list()

    ctx = bootstrap_runner(
        args,
        analysis_title=analysisTitle,
        sigma_default=0.9,
        dissect_groundtruth=not args.no_groundtruth,
        debug=debug,
        init_cached_distances=True,
        report_folder=report_folder,
        collected_subclusters=collectedSubclusters,
    )
    fromCache = ctx.from_cache

    startRefinement = time.time()
    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed. The protocol in this trace cannot be inferred. "
              "The original exception message was:\n", e)
        exit(10)
    refinedSM = fromCache.segmentedMessages
    inferredSegmentedMessages = fromCache.rawSegmentedMessages
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc
    segmentationTime, dist_calc_segmentsTime = fromCache.segmentationTime, fromCache.dist_calc_segmentsTime
    runtimeRefinement = time.time() - startRefinement

    if fromCache.dissectGroundtruth:
        trueSegmentedMessages = {msgseg[0].message: msgseg
                                 for msgseg in annotateFieldTypes(analyzerType, analysisArgs, comparator)
                                 }  # type: Dict[AbstractMessage, Tuple[TypedSegment]]
    else:
        trueSegmentedMessages = None

    cprinter = ComparingPrinter(comparator, refinedSM)
    cprinter.toConsole()

    relevantSubclusters, eigenVnV, screeKnees = \
        RelocatePCA.filterRelevantClusters(
            [a.similarSegments for a in collectedSubclusters if isinstance(a, RelocatePCA)])

    # # # # # # # # # # # # # # # # # # # # # # # #
    if withPlots:
        print("Plot component analyses...")
        for cid, sc in enumerate(pcaClusters for pcaClusters in collectedSubclusters
                                 if isinstance(pcaClusters, RelocatePCA)):  # type: int, RelocatePCA
            if cid in relevantSubclusters:
                relocate = sc.relocateOffsets(filechecker.reportWithTimestamp(refinementTitle),
                                              filechecker.pcapstrippedname, comparator)
                plotComponentAnalysis(sc,
                                      eigenVnV[cid] if cid in eigenVnV else numpy.linalg.eigh(sc.similarSegments.cov),
                                      relocate, filechecker.reportWithTimestamp(refinementTitle), comparator)
                if debug:
                    print("Segments in subcluster", cid)
                    for bs in sc.similarSegments.baseSegments:
                        markSegNearMatch(bs, refinedSM, comparator)

    # # # # # # # # # # # # # # # # # # # # # # # # #
    # write statistics ...
    scoFile = "subcluster-overview.csv"
    scoHeader = ["trace", "cluster label", "cluster size", "max segment length",
                 "interesting", "length diff", "# unique", "is char",
                 "min dissimilarity", "max dissimilarity", "mean dissimilarity"]

    # ... for all subclusters, including the ones filtered out, for confirmation.
    for cid, sc in enumerate(pcaClusters for pcaClusters in collectedSubclusters
                             if isinstance(pcaClusters, RelocatePCA)):
        bslen = {bs.length for bs in sc.similarSegments.baseSegments}
        lendiff = max(bslen) - min(bslen)

        uniqvals = {bs.bytes for bs in sc.similarSegments.baseSegments}
        internDis = [dis for dis, idx in sc.similarSegments.distancesToMixedLength(dc)]
        ischar = sum([isExtendedCharSeq(seg.bytes)
                      for seg in sc.similarSegments.baseSegments]) > .5 * len(sc.similarSegments.baseSegments)

        fn = join(filechecker.reportWithTimestamp(refinementTitle), scoFile)
        writeheader = not exists(fn)
        with open(fn, "a", newline="") as segfile:
            segcsv = csv.writer(segfile)
            if writeheader:
                segcsv.writerow(scoHeader)
            segcsv.writerow([
                filechecker.pcapstrippedname, sc.similarSegments.fieldtype, len(sc.similarSegments.baseSegments),
                sc.similarSegments.length,
                repr(cid in relevantSubclusters), lendiff, len(uniqvals), ischar,
                min(internDis) if internDis else 0, max(internDis) if internDis else 0,
                numpy.mean(internDis) if internDis else 0
            ])
    # # # # # # # # # # # # # # # # # # # # # # # # #
    segFn = "segmentclusters-" + filechecker.pcapstrippedname + ".csv"
    with open(join(filechecker.reportWithTimestamp(refinementTitle), segFn), "a", newline="") as segfile:
        segcsv = csv.writer(segfile)
        for sc in collectedSubclusters:  # type: Union[RelocatePCA, FieldTypeContext]
            if isinstance(sc, RelocatePCA):
                segcsv.writerows([
                    [],
                    ["# Cluster", sc.similarSegments.fieldtype, "Segments", len(sc.similarSegments.baseSegments)],
                    ["-"*10]*4,
                ])
                segcsv.writerows(
                    {(seg.bytes.hex(), seg.bytes) for seg in sc.similarSegments.baseSegments}
                )
            else:
                segcsv.writerows([
                    [],
                    ["# Cluster", sc.fieldtype, "Segments", len(sc.baseSegments)],
                    ["-"*10]*4,
                ])
                segcsv.writerows(
                    {(seg.bytes.hex(), seg.bytes) for seg in sc.baseSegments}
                )

    # # # # # # # # # # # # # # # # # # # # # # # #
    if fromCache.dissectGroundtruth:
        # Write FMS statistics
        print("Prepare writing of FMS statistics...")

        if inferredSegmentedMessages is not None:
            # # # # # # # # # # # # # # # # # # # # # # # #
            # Determine the amount of off-by-one errors in original segments
            inferenceTitle = f"{tokenizer}-s{args.sigma:.1f}"
            message2quality = DissectorMatcher.symbolListFMS(comparator, symbolsFromSegments(inferredSegmentedMessages))
            reportWriter.writeReport(message2quality, runtimeRefinement, comparator, inferenceTitle,
                                     filechecker.reportWithTimestamp(inferenceTitle))
            exactcount, offbyonecount, offbymorecount, trueboundcount = reportWriter.countMatches(message2quality.values())
            minmeanmax = reportWriter.getMinMeanMaxFMS([round(q.score, 3) for q in message2quality.values()])
            print("Format Match Scores")
            print("  (min, mean, max): ", *minmeanmax)
            print("near matches")
            print("  off-by-one:", offbyonecount)
            print("  off-by-more:", offbymorecount)
            print("exact matches:", exactcount)
            print("true field bounds:", trueboundcount)

        # # # # # # # # # # # # # # # # # # # # # # # #
        # Determine the amount of off-by-one errors in refined segmentation
        message2quality = DissectorMatcher.symbolListFMS(comparator, symbolsFromSegments(refinedSM))
        reportWriter.writeReport(message2quality, -1.0, comparator,
                                 refinementTitle,
                                 filechecker.reportWithTimestamp(refinementTitle))
        exactcount, offbyonecount, offbymorecount, trueboundcount = reportWriter.countMatches(message2quality.values())
        minmeanmax = reportWriter.getMinMeanMaxFMS([round(q.score, 3) for q in message2quality.values()])
        print("Format Match Scores (refined)")
        print("  (min, mean, max): ", *minmeanmax)
        print("near matches")
        print("  off-by-one:", offbyonecount)
        print("  off-by-more:", offbymorecount)
        print("exact matches:", exactcount)
        print("true field bounds:", trueboundcount)
        # # # # # # # # # # # # # # # # # # # # # # # #
        filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

        if trueSegmentedMessages is not None:
            trueFieldNames = TrueFieldNameOverlays(trueSegmentedMessages, refinedSM, comparator, 2)
            trueDataTypes = TrueDataTypeOverlays(trueSegmentedMessages, refinedSM, comparator, 2)

            # check the amount of (falsely) inferred boundaries in the scope of each true field.
            print("\n" * 2)
            print(trueFieldNames)
            trueFieldNames.toCSV(filechecker.reportWithTimestamp(refinementTitle))
            print("\n" * 2)
            print(trueDataTypes)
            trueDataTypes.toCSV(filechecker.reportWithTimestamp(refinementTitle))
    else:
        print("\nGround truth checks, FMS statistics, and True overlays skipped (--no-groundtruth active).")
        filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    if args.interactive:
        print("\nAccess inferred message segments via variables: "
              "inferredSegmentedMessages, refinedSM, collectedSubclusters\n")
        IPython.embed()
