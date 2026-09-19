"""
Segment messages by NEMESYS zero-slices baseline and cluster / refine with PCA.
"""

import argparse, IPython
from typing import Any, List, Tuple, Union, Sequence, Dict, Iterable
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.colors as colors
import time, csv, numpy
from collections import Counter
from itertools import chain
from os.path import join, exists

from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.templates import FieldTypeTemplate, FieldTypeContext, ClusterAutoconfException, DBSCANsegmentClusterer
from nemere.inference.segmentHandler import (
    symbolsFromSegments, isExtendedCharSeq,
    baseRefinements, pcaRefinements, pcaPcaRefinements, nemetylRefinements, originalRefinements,
    pcaMocoRefinements, pcaMocoSFrefinements
)
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segments import MessageSegment
from nemere.core import reportWriter
from nemere.validation.dissectorMatcher import DissectorMatcher
from nemere.core.evaluationHelpers import (
    analyses, StartupFilecheck, CachedDistances,
    TrueFieldNameOverlays, TrueDataTypeOverlays, annotateFieldTypes
)
from nemere.visualization.simplePrint import markSegNearMatch, inferred4segment, ComparingPrinter

debug = False

# fix the analysis method to VALUE
analysisTitle = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
# use NEMESYS zero-slices segments
tokenizer = 'zeros'

refinementMethods = [
    "original",   # WOOT2018 paper, merge/resplit chars
    "base",       # moco+splitfirstseg
    "nemetyl",    # INFOCOM2020 paper, base + splitfirstseg
    "PCA",        # 2-pass PCA
    "PCA1",       # 1-pass PCA
    "PCAmoco",    # 2-pass PCA+moco
    "PCAmocoSF"   # with split fixed (v2)
]


def inferredFEs4segment(segment: MessageSegment, segmentedMessages: List[Sequence[MessageSegment]]) -> List[int]:
    """
    Determine all the field ends from segmentedMessages in the message of the one given segment.

    :param segment: The input segment.
    :param segmentedMessages: List of segmented messages to search in.
    :return: List of boundary offsets.
    """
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
    # plotting stuff
    compFig = plt.figure()
    compAx = compFig.add_subplot(1, 1, 1)
    try:
        compAx.axhline(0, color="black", linewidth=1, alpha=.4)
        if not any(pcaRelocator.principalComponents):
            # if there is no principal component, plot all vectors for investigation
            principalComponents = numpy.array([True] * eigValnVec[0].shape[0])

            eigVsorted = list(reversed(sorted([(val, vec) for val, vec in zip(eigValnVec[0], eigValnVec[1].T)],
                                              key=lambda x: x[0])))
            eigVecS = numpy.array([colVec[1] for colVec in eigVsorted]).T

            noPrinComps = True
        else:
            eigVsorted = list(reversed(sorted([(val, vec) for val, vec in zip(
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
            compFig.suptitle("All Eigenvectors (NO Eigenvalue is > {:.0f}) - Cluster ".format(
                pcaRelocator.screeThresh) + pcaRelocator.similarSegments.fieldtype)
        else:
            compFig.suptitle("Principal Eigenvectors (with Eigenvalue > {:.0f}) - Cluster ".format(
                pcaRelocator.screeThresh) + pcaRelocator.similarSegments.fieldtype)
        compFig.savefig(join(reportFolder, "component-analysis_{}.pdf".format(pcaRelocator.similarSegments.fieldtype)))
    except Exception as e:
        print("\n\n### {} ###\n\n".format(e))
        if debug:
            IPython.embed()
    plt.close(compFig)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # plot heatmaps of covariance matrices "cov-test-heatmap"
    heatFig = plt.figure()
    heatAx = heatFig.add_subplot(1, 1, 1)

    # make the colormap symmetric around zero
    vmax = max(abs(pcaRelocator.similarSegments.cov.min()), abs(pcaRelocator.similarSegments.cov.max()))
    heatMap = heatAx.imshow(pcaRelocator.similarSegments.cov, cmap='PuOr', norm=colors.Normalize(-vmax, vmax))

    # mark correct boundaries with the intensity (alpha) of the relative offset
    if len(truOffCnt) > 0:
        maxCnt = max(truOffCnt.values())
        for offs, cnt in truOffCnt.most_common():
            heatAx.axvline(offs - 0.5, color="white", linewidth=1.5,
                           alpha=cnt / maxCnt)
            heatAx.axhline(offs - 0.5, color="white", linewidth=1.5,
                           alpha=cnt / maxCnt)
    heatAx.xaxis.set_major_locator(ticker.MultipleLocator(1))
    heatAx.yaxis.set_major_locator(ticker.MultipleLocator(1))
    heatFig.colorbar(heatMap)
    heatFig.savefig(join(reportFolder, "cov-test-heatmap_cluster{}.pdf".format(pcaRelocator.similarSegments.fieldtype)))
    plt.close(heatFig)


def plotRecursiveComponentAnalysis(relocateFromEnd: Union[Dict, Any], reportFolder: str, withPlots: bool, comparator=None):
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
    parser = argparse.ArgumentParser(
        description='Cluster zero-slices segments of messages and apply PCA refinement.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-i', '--interactive', help='Show interactive plot instead of writing output to file and '
                                                    'open ipython prompt after finishing the analysis.',
                        action="store_true")
    parser.add_argument('-s', '--sigma', type=float, help='Sigma parameter (unused for zeros tokenizer, kept for CLI harmony).')
    parser.add_argument('-p', '--with-plots',
                        help='Generate plots of true field types and their distances.',
                        action="store_true")
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the upmost layer of the trace '
                             '(typically the payload of a transport protocol).')
    parser.add_argument('-f', '--refinement', help='Select segment refinement method.', choices=refinementMethods)
    parser.add_argument('-e', '--littleendian', help='Toggle presumed endianness to little.', action="store_true")
    parser.add_argument('-r', '--no-groundtruth', '--no-ground-truth', dest='no_groundtruth',
                        action='store_true',
                        help='Do not parse ground truth dissection from tshark dissector (skip verification/statistics).')
    args = parser.parse_args()

    filechecker = StartupFilecheck(args.pcapfilename)
    withPlots = args.with_plots
    analyzerType = analyses[analysisTitle]
    analysisArgs = None
    if tokenizer == "zeros" and args.littleendian:
        tokenizer = "zerosle"

    # # # # # # # # # # # # # # # # # # # # # # # #
    # For evaluating PCA refinement
    collectedSubclusters = list()  # type: List[Union[RelocatePCA, FieldTypeContext]]

    # # # # # # # # # # # # # # # # # # # # # # # #
    # cache/load the DistanceCalculator to the filesystem
    fromCache = CachedDistances(args.pcapfilename, analysisTitle, args.layer)
    fromCache.dissectGroundtruth = not args.no_groundtruth
    fromCache.debug = debug
    if analysisArgs is not None:
        fromCache.configureAnalysis(*analysisArgs)
    fromCache.configureTokenizer(tokenizer, args.sigma)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # some display values
    inferenceTitle = f"{tokenizer}"
    refinement = args.refinement if args.refinement is not None else "un"
    refinementTitle = inferenceTitle + "_" + refinement + (
        'le-refined' if args.littleendian and args.refinement in ["PCA1", "PCA", "PCAmoco", "PCAmocoSF"]
        else '-refined')
    # # # # # # # # # # # # # # # # # # # # # # # #

    forwardComp = not args.no_groundtruth
    if args.refinement == "original":
        fromCache.configureRefinement(originalRefinements)
    elif args.refinement == "base":
        fromCache.configureRefinement(baseRefinements)
    elif args.refinement == "nemetyl":
        fromCache.configureRefinement(nemetylRefinements)
    elif args.refinement == "PCA1":
        fromCache.configureRefinement(pcaRefinements, forwardComparator=forwardComp, littleEndian=args.littleendian,
                                      reportFolder=filechecker.reportWithTimestamp(refinementTitle),
                                      collectedSubclusters=collectedSubclusters)
    elif args.refinement == "PCA":
        fromCache.configureRefinement(pcaPcaRefinements, forwardComparator=forwardComp, littleEndian=args.littleendian,
                                      reportFolder=filechecker.reportWithTimestamp(refinementTitle),
                                      collectedSubclusters=collectedSubclusters)
    elif args.refinement == "PCAmoco":
        fromCache.configureRefinement(pcaMocoRefinements, forwardComparator=forwardComp, littleEndian=args.littleendian,
                                      reportFolder=filechecker.reportWithTimestamp(refinementTitle),
                                      collectedSubclusters=collectedSubclusters)
    elif args.refinement == "PCAmocoSF":
        fromCache.configureRefinement(pcaMocoSFrefinements, forwardComparator=forwardComp,
                                      littleEndian=args.littleendian,
                                      reportFolder=filechecker.reportWithTimestamp(refinementTitle),
                                      collectedSubclusters=collectedSubclusters)
    else:
        print("No refinement selected. Performing raw segmentation.")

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
                                 for msgseg in annotateFieldTypes(analyzerType, analysisArgs, comparator)}
    else:
        trueSegmentedMessages = None

    cprinter = ComparingPrinter(comparator, refinedSM)
    cprinter.toConsole()

    # # # # # # # # # # # # # # # # # # # # # # # #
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
                                      relocate, filechecker.reportFullPath, comparator)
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

    #   ... for all subclusters, including the ones filtered out, for confirmation.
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
        with open(fn, "a") as segfile:
            segcsv = csv.writer(segfile)
            if writeheader:
                segcsv.writerow(scoHeader)
            segcsv.writerow([
                filechecker.pcapstrippedname, sc.similarSegments.fieldtype, len(sc.similarSegments.baseSegments),
                sc.similarSegments.length,
                repr(cid in relevantSubclusters), lendiff, len(uniqvals), ischar,
                min(internDis), max(internDis), numpy.mean(internDis)
            ])

    segFn = "segmentclusters-" + filechecker.pcapstrippedname + ".csv"
    with open(join(filechecker.reportWithTimestamp(refinementTitle), segFn), "a") as segfile:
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
            # Determine the amount of off-by-one errors in original segments
            message2quality = DissectorMatcher.symbolListFMS(comparator, symbolsFromSegments(inferredSegmentedMessages))
            reportWriter.writeReport(message2quality, runtimeRefinement, comparator, inferenceTitle,
                                     filechecker.reportWithTimestamp(inferenceTitle))
            exactcount, offbyonecount, offbymorecount = reportWriter.countMatches(message2quality.values())
            minmeanmax = reportWriter.getMinMeanMaxFMS([round(q.score, 3) for q in message2quality.values()])
            print("Format Match Scores")
            print("  (min, mean, max): ", *minmeanmax)
            print("near matches")
            print("  off-by-one:", offbyonecount)
            print("  off-by-more:", offbymorecount)
            print("exact matches:", exactcount)

        # Determine the amount of off-by-one errors in refined segmentation
        message2quality = DissectorMatcher.symbolListFMS(comparator, symbolsFromSegments(refinedSM))
        reportWriter.writeReport(message2quality, -1.0, comparator,
                                 refinementTitle,
                                 filechecker.reportWithTimestamp(refinementTitle))
        exactcount, offbyonecount, offbymorecount = reportWriter.countMatches(message2quality.values())
        minmeanmax = reportWriter.getMinMeanMaxFMS([round(q.score, 3) for q in message2quality.values()])
        print("Format Match Scores (refined)")
        print("  (min, mean, max): ", *minmeanmax)
        print("near matches")
        print("  off-by-one:", offbyonecount)
        print("  off-by-more:", offbymorecount)
        print("exact matches:", exactcount)

        filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

        if trueSegmentedMessages is not None:
            trueFieldNames = TrueFieldNameOverlays(trueSegmentedMessages, refinedSM, comparator, 2)
            trueDataTypes = TrueDataTypeOverlays(trueSegmentedMessages, refinedSM, comparator, 2)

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
        from tabulate import tabulate
        IPython.embed()
