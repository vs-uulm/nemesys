"""
Reference implementation for calling NEMEFTR-full mode 1, the NEtwork MEssage Field Type Recognition,
classification of data types, with an unknown protocol.

Clustering of segments on similarity without ground truth.
Segments are created from messages by NEMESYS and clustered with DBSCANsegmentClusterer
and refined by the method selected at the command line (-f).
Generates segment-dissimilarity topology plots of the clustering result.
"""

import os
from typing import List

import IPython
import matplotlib.pyplot as plt
import numpy

from nemere.core.cli import (
    build_argument_parser,
    bootstrap_runner,
    DEFAULT_TOKENIZERS,
    DEFAULT_REFINEMENT_METHODS,
)
from nemere.core.evaluationHelpers import (
    StartupFilecheck,
    CachedDistances,
    TitleBuilderSens,
)
from nemere.core.pcap_importer import TOP_LAYER
from nemere.core.reportWriter import SegmentClusterReport
from nemere.inference.segmentHandler import isExtendedCharSeq
from nemere.inference.templates import (
    ClusterAutoconfException,
    FieldTypeTemplate,
    DBSCANadjepsClusterer,
)
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.simplePrint import FieldClassesPrinter

debug = False

# fix the analysis method to VALUE
analysis_method = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
# Parameter for DBSCAN epsilon autoconfiguration by Kneedle
kneedleSensitivity = 24.0


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Cluster NEMESYS segments of messages according to similarity.',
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
    args = parser.parse_args()

    ctx = bootstrap_runner(
        args,
        analysis_title=analysis_method,
        sigma_default=0.9,
        dissect_groundtruth=False,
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

    segments2cluster = dc.segments

    # extract char sequences
    charSegments = list()
    nonCharSegs = list()
    for seg in segments2cluster:
        if isExtendedCharSeq(seg.bytes):
            charSegments.append(seg)
        else:
            nonCharSegs.append(seg)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # cluster segments to determine field types on commonality
    clusterer = None
    try:
        clusterer = DBSCANadjepsClusterer(dc, nonCharSegs, S=kneedleSensitivity)
        clusterer.preventLargeCluster()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed. The protocol in this trace cannot be inferred. "
              "The original exception message was:\n", e)
        exit(10)
    # # # # # # # # # # # # # # # # # # # # # # # # #
    if withplots and clusterer.kneelocator:
        clusterer.kneelocator.plot_knee()
        plt.text(0.5, 0.2, "S = {:.1f}\neps = {:.3f}\nk = {:.0f}".format(clusterer.S, clusterer.eps, clusterer.k))
        plt.savefig(os.path.join(filechecker.reportFullPath, "knee-{}-S{:.1f}-eps{:.3f}.pdf".format(
            filechecker.pcapstrippedname, kneedleSensitivity, clusterer.eps)))

    noise, *clusters = clusterer.clusterSimilarSegments(False)
    # # # # # # # # # # # # # # # # # # # # # # # # #

    inferenceParams = TitleBuilderSens(tokenizer, refinement, args.sigma, clusterer)
    print("{} clusters generated from {} distinct segments".format(len(clusters), len(dc.segments)))

    if len(charSegments) > 0:
        clusters.append(charSegments)

    # generate labels for inferred clusters.
    ftclusters = {"tf{:02d}".format(cLabel): segments for cLabel, segments in enumerate(clusters)}
    ftclusters["Noise"] = noise
    # alternative representation of the same clusters as FieldTypeTemplate
    ftTemplates = list()
    for cLabel, segments in ftclusters.items():
        ftype = FieldTypeTemplate(segments)
        ftype.fieldtype = cLabel
        ftTemplates.append(ftype)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Report: write cluster elements to csv
    # # # # # # # # # # # # # # # # # # # # # # # #
    elementsReport = SegmentClusterReport(filechecker, filechecker.reportFullPath)
    elementsReport.write(ftclusters)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # distance Topology plot
    # # # # # # # # # # # # # # # # # # # # # # # #
    if withplots:
        clusterCutoff = 20
        print("Plot distances...")

        clusterStatsLookup = {cLabel: len(segments) for cLabel, segments in ftclusters.items()}
        sortedClusters = sorted([cLabel for cLabel in ftclusters.keys() if cLabel != "Noise"],
                                key=lambda x: -clusterStatsLookup[x])
        if clusterCutoff > 0:
            selectedClusters = [ftt for ftt in sortedClusters][:clusterCutoff]
            inferenceParams.postProcess = "largest{}clusters".format(clusterCutoff)
        else:
            selectedClusters = sortedClusters
        atitle = 'segment-distances_' + inferenceParams.plotTitle

        omittedClusters = [ftt for ftt in sortedClusters if ftt not in selectedClusters] + ["Noise"]
        clustermask = {segid: "{}: {} seg.s".format(ftt, clusterStatsLookup[ftt])
                       for ftt in selectedClusters for segid in dc.segments2index(ftclusters[ftt])}
        clustermask.update({segid: "Noise" for segid in dc.segments2index(
            [bs for ftt in omittedClusters for bs in ftclusters[ftt]]
        )})
        labels = numpy.array([clustermask[segid] for segid in range(len(dc.segments))])

        sdp = DistancesPlotter(specimens, atitle, False)
        sdp.plotManifoldDistances(dc.segments, dc.distanceMatrix, labels)
        sdp.writeOrShowFigure(filechecker.reportFullPath)
        del sdp

    # # # # # # # # # # # # # # # # # # # # # # # #
    # visualization of segments from clusters in messages.
    # # # # # # # # # # # # # # # # # # # # # # # #
    cp = FieldClassesPrinter(ftTemplates)
    msgsupto400bytes = [msg for msg in specimens.messagePool.keys() if len(msg.data) <= 400]
    cp.toTikzFile(msgsupto400bytes[:100], folder=filechecker.reportFullPath)

    filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    if args.interactive:
        IPython.embed()
