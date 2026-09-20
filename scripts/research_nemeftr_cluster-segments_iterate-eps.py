"""
NEMEFTR-full mode 1:
Clustering of segments on similarity without ground truth. However, ground truth is expected and used for evaluation.
Segments are created from messages by NEMESYS and clustered with DBSCANsegmentClusterer
and refined by the method selected at the command line (-f).
Generates segment-dissimilarity topology plots of the clustering result.
"""

import argparse
from math import log
from collections import Counter
from typing import Sequence, List

import IPython
import numpy

from nemere.inference.templates import FieldTypeTemplate, DBSCANsegmentClusterer, ClusterAutoconfException
from nemere.inference.segmentHandler import (
    baseRefinements, originalRefinements, pcaMocoRefinements,
    isExtendedCharSeq, nemetylRefinements, pcaRefinements,
    zerocharPCAmocoSFrefinements, pcaMocoSFrefinements,
    entropymergeZeroCharPCAmocoSFrefinements
)
from nemere.inference.segments import MessageSegment, TypedSegment
from nemere.core.reportWriter import (
    IndividualClusterReport, CombinatorialClustersReport,
    SegmentClusterGroundtruthReport, SegmentClusterReport
)
from nemere.visualization.distancesPlotter import SegmentTopology
from nemere.core.evaluationHelpers import (
    StartupFilecheck, CachedDistances, TitleBuilderSens,
    analyses, annotateFieldTypes
)
from nemere.core.pcap_importer import TOP_LAYER

debug = False

# fix the analysis method to VALUE
analysis_method = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
# tokenizers to select from
tokenizers = ('nemesys', 'zeros')
# refinement methods
refinementMethods = [
    "none",
    "original",  # WOOT2018 paper
    "base",  # ConsecutiveChars+moco
    "nemetyl",  # INFOCOM2020 paper: ConsecutiveChars+moco+splitfirstseg
    "PCA1",  # PCA 1-pass | applicable to nemesys and zeros
    "PCAmoco",  # PCA+moco
    "PCAmocoSF",  # PCA+moco+SF (v2) | applicable to zeros
    "zerocharPCAmocoSF",  # with split fixed (v2)
    "emzcPCAmocoSF"
]


def inferred4segment(segment: MessageSegment, segmentedMessages: Sequence[Sequence[MessageSegment]]) -> Sequence[MessageSegment]:
    """
    :param segment: The input segment.
    :param segmentedMessages: List of segmented messages.
    :return: All inferred segments for the message which the input segment is from.
    """
    return next(msegs for msegs in segmentedMessages if msegs[0].message == segment.message)


def inferredFEs4segment(segment: MessageSegment, segmentedMessages: Sequence[Sequence[MessageSegment]]) -> List[int]:
    return [infs.nextOffset for infs in inferred4segment(segment, segmentedMessages)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Cluster NEMESYS segments of messages according to similarity across different epsilon values.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the topmost payload.')
    parser.add_argument('-e', '--littleendian', help='Toggle presumed endianness to little.', action="store_true")
    parser.add_argument('-s', '--sigma', type=float, help='Sigma for noise reduction (gauss filter) in NEMESYS,'
                                                          'default: 0.9')
    parser.add_argument('-t', '--tokenizer', help='Select the tokenizer for this analysis run.',
                        choices=tokenizers, default=tokenizers[0])
    parser.add_argument('-f', '--refinement', help='Select segment refinement method.', choices=refinementMethods,
                        default=refinementMethods[-2])
    parser.add_argument('-r', '--no-groundtruth', help='Do not use groundtruth dissections and reports.',
                        action="store_true")
    parser.add_argument('-p', '--with-plots',
                        help='Generate plots of true field types and their distances.',
                        action="store_true")
    parser.add_argument('-i', '--interactive', help='Show interactive plot instead of writing output to file and '
                                                    'open ipython prompt after finishing the analysis.',
                        action="store_true")
    args = parser.parse_args()

    filechecker = StartupFilecheck(args.pcapfilename)
    withplots = args.with_plots
    littleendian = args.littleendian
    analyzerType = analyses[analysis_method]
    analysisArgs = None
    analysisTitle = analysis_method
    tokenizer = args.tokenizer
    if littleendian:
        tokenizer += "le"

    # # # # # # # # # # # # # # # # # # # # # # # #
    # cache/load the DistanceCalculator to the filesystem
    #
    fromCache = CachedDistances(args.pcapfilename, analysisTitle, args.layer)
    fromCache.debug = debug
    if args.no_groundtruth:
        fromCache.dissectGroundtruth = False
    fromCache.configureTokenizer(tokenizer, args.sigma)

    refinement = args.refinement
    if tokenizer[:7] == "nemesys" or tokenizer[:4] == "bide":
        if args.refinement == "original":
            fromCache.configureRefinement(originalRefinements)
        elif args.refinement == "base":
            fromCache.configureRefinement(baseRefinements)
        elif args.refinement == "nemetyl":
            fromCache.configureRefinement(nemetylRefinements)
        elif args.refinement == "PCA1":
            fromCache.configureRefinement(pcaRefinements, littleEndian=littleendian)
            if littleendian:
                refinement = args.refinement + "le"
        elif args.refinement == "PCAmoco":
            fromCache.configureRefinement(pcaMocoRefinements, littleEndian=littleendian)
            if littleendian:
                refinement = args.refinement + "le"
        elif args.refinement == "zerocharPCAmocoSF":
            fromCache.configureRefinement(zerocharPCAmocoSFrefinements, littleEndian=littleendian, trace=filechecker.pcapstrippedname)
            if littleendian:
                refinement = args.refinement + "le"
        elif args.refinement == "emzcPCAmocoSF":
            fromCache.configureRefinement(entropymergeZeroCharPCAmocoSFrefinements, littleEndian=args.littleendian, trace=filechecker.pcapstrippedname)
        elif args.refinement is None or args.refinement == "none":
            print("No refinement selected. Performing raw segmentation.")
        else:
            print(f"The refinement {args.refinement} is not supported with this tokenizer. Abort.")
            exit(2)
    elif tokenizer[:5] == "zeros":
        if args.refinement == "PCA1":
            fromCache.configureRefinement(pcaRefinements, littleEndian=littleendian)
            if littleendian:
                refinement = args.refinement + "le"
        elif args.refinement == "PCAmocoSF":
            fromCache.configureRefinement(pcaMocoSFrefinements, littleEndian=littleendian)
            if littleendian:
                refinement = args.refinement + "le"
        elif args.refinement is None or args.refinement == "none":
            print("No refinement selected. Performing zeros segmentation with CropChars.")
        else:
            print(f"The refinement {args.refinement} is not supported with this tokenizer. Abort.")
            exit(2)
    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed. The protocol in this trace cannot be inferred. "
              "The original exception message was:\n", e)
        exit(10)
    segmentedMessages = fromCache.segmentedMessages
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc
    segmentationTime, dist_calc_segmentsTime = fromCache.segmentationTime, fromCache.dist_calc_segmentsTime

    separateChars = True
    clusterUnique = False
    if clusterUnique:
        segments2cluster = dc.segments
    else:
        segments2cluster = dc.rawSegments

    # extract char sequences
    if separateChars:
        charSegments = list()
        nonCharSegs = list()
        for seg in segments2cluster:
            if isExtendedCharSeq(seg.bytes):
                charSegments.append(seg)
            else:
                nonCharSegs.append(seg)

    for epsint in range(5, 50):
        eps = epsint * 0.01
        print(f"Clustering eps={eps:.2f}...")
        try:
            if separateChars:
                min_samples = round(log(len(nonCharSegs)))
                clusterer = DBSCANsegmentClusterer(dc, nonCharSegs, min_samples=min_samples, eps=eps)
            else:
                min_samples = round(log(len(segments2cluster)))
                clusterer = DBSCANsegmentClusterer(dc, segments2cluster, min_samples=min_samples, eps=eps)
        except ClusterAutoconfException as e:
            print(f"Clustering with eps={eps:.2f} failed. Original exception:\n", e)
            continue

        inferenceParams = TitleBuilderSens(tokenizer, refinement, args.sigma, clusterer)

        noise, *clusters = clusterer.clusterSimilarSegments(False)
        print("{} clusters generated from {} distinct segments".format(len(clusters), len(dc.segments)))

        if separateChars and len(charSegments) > 0:
            clusters.append(charSegments)

        # The same value in different segments only represented once
        uniqueClusters = list()
        for elements in clusters + [noise]:
            uniqueSegments = {dc.segments[dc.segments2index([tSegment])[0]] for tSegment in elements}
            uniqueClusters.append(sorted(uniqueSegments, key=lambda x: x.values))
        mixedSegments = [seg for seg, cnt in
                         Counter(tSegment for elements in uniqueClusters for tSegment in elements).items()
                         if cnt > 1]
        for tSegment in mixedSegments:
            mixedClusters = [elements for elements in uniqueClusters if tSegment in elements]
            assert len(mixedClusters) < 2
            toReplace = [sIdx for sIdx, mSegment in enumerate(mixedClusters[0]) if mSegment == tSegment]
            for rIdx in reversed(sorted(toReplace)):
                del mixedClusters[0][rIdx]
            mixedClusters[0].append(("[mixed]", tSegment))
        uniqueNoise = uniqueClusters[-1]
        uniqueClusters = uniqueClusters[:-1]

        fTypeTemplates = list()
        for cLabel, segments in enumerate(uniqueClusters):
            ftype = FieldTypeTemplate(segments)
            ftype.fieldtype = "tf{:02d}".format(cLabel)
            fTypeTemplates.append(ftype)

        ftclusters = {ftc.fieldtype: ftc.baseSegments for ftc in fTypeTemplates}
        ftclusters["Noise"] = uniqueNoise

        # Report: write cluster elements to csv
        if comparator is not None and not args.no_groundtruth:
            elementsReport = SegmentClusterGroundtruthReport(comparator, dc.segments, filechecker)
            elementsReport.write(ftclusters)

            report = CombinatorialClustersReport(elementsReport.groundtruth, filechecker)
            report.write(ftclusters, inferenceParams.plotTitle)

            report = IndividualClusterReport(elementsReport.groundtruth, filechecker)
            cluDists = {lab: clusterer.distanceCalculator.distancesSubset(clu) for lab, clu in ftclusters.items()}
            cluDistsMax = {lab: clu.max() for lab, clu in cluDists.items()}
            report.addColumn(cluDistsMax, "$d_max$")
            report.write(ftclusters, inferenceParams.plotTitle)
            clusterStats = report.precisionRecallList

            if withplots:
                topoplot = SegmentTopology(clusterStats, fTypeTemplates, uniqueNoise, dc)
                topoplot.writeFigure(specimens, inferenceParams, elementsReport, filechecker)
        else:
            elementsReport = SegmentClusterReport(filechecker, filechecker.reportFullPath)
            elementsReport.write(ftclusters)

        filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    if args.interactive:
        IPython.embed()
