"""
NEMEFTR-full mode 1:
Clustering of segments on similarity without ground truth. However, ground truth is expected and used for evaluation.
Segments are created from messages by NEMESYS and clustered with DBSCANsegmentClusterer
and refined by the method selected at the command line (-f).
Generates segment-dissimilarity topology plots of the clustering result.
"""

from math import log
from collections import Counter
from typing import Sequence, List

import IPython
import numpy

from nemere.core.cli import (
    build_argument_parser,
    bootstrap_runner,
    DEFAULT_TOKENIZERS,
    DEFAULT_REFINEMENT_METHODS,
)
from nemere.inference.templates import (
    FieldTypeTemplate,
    DBSCANsegmentClusterer,
    ClusterAutoconfException,
)
from nemere.inference.segmentHandler import isExtendedCharSeq
from nemere.inference.segments import MessageSegment
from nemere.core.reportWriter import (
    IndividualClusterReport,
    CombinatorialClustersReport,
    SegmentClusterGroundtruthReport,
    SegmentClusterReport,
)
from nemere.visualization.distancesPlotter import SegmentTopology
from nemere.core.evaluationHelpers import TitleBuilderSens

debug = False

# fix the analysis method to VALUE
analysis_method = 'value'
# fix the distance method to canberra
distance_method = 'canberra'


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
    parser = build_argument_parser(
        description='Cluster NEMESYS segments of messages according to similarity across different epsilon values.',
        pcap=True,
        interactive=True,
        layer=True,
        endian=True,
        tokenizer=DEFAULT_TOKENIZERS,
        tokenizer_default=DEFAULT_TOKENIZERS[0],
        sigma=True,
        sigma_default=0.9,
        refinement=DEFAULT_REFINEMENT_METHODS,
        refinement_default=DEFAULT_REFINEMENT_METHODS[-2],
        plots=True,
        plots_help='Generate plots of true field types and their distances.',
    )
    parser.add_argument('-r', '--no-groundtruth', help='Do not use groundtruth dissections and reports.',
                        action="store_true")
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

    refinement = args.refinement
    if littleendian and refinement not in (None, "none", "original", "base", "nemetyl", "zero"):
        refinement = f"{refinement}le"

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
