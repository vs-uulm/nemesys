"""
NEMEFTR-full mode 1:
Clustering of segments on similarity without ground truth. However, ground truth is expected and used for evaluation.
Segments are created from messages by NEMESYS and clustered with DBSCANsegmentClusterer
and refined by the method selected at the command line (-f).
Generates segment-dissimilarity topology plots of the clustering result.
"""

import math
import IPython

from nemere.core.cli import (
    build_argument_parser,
    bootstrap_runner,
    DEFAULT_TOKENIZERS,
    DEFAULT_REFINEMENT_METHODS,
)
from nemere.inference.templates import (
    ClusterAutoconfException,
    DBSCANadjepsClusterer,
    DBSCANsegmentClusterer,
    OPTICSsegmentClusterer,
)
from nemere.inference.segmentHandler import isExtendedCharSeq
from nemere.core.reportWriter import (
    IndividualClusterReport,
    CombinatorialClustersReport,
    SegmentClusterGroundtruthReport,
    SegmentClusterReport,
    writeFieldTypesTikz,
    writeSemanticTypeHypotheses,
)
from nemere.validation.clusterInspector import SegmentClusterCauldron
from nemere.visualization.distancesPlotter import SegmentTopology
from nemere.core.evaluationHelpers import TitleBuilderSens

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
    fromCache.filter = True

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
    singularsFromNoise = False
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

    # # # # # # # # # # # # # # # # # # # # # # # #
    # cluster segments to determine field types on commonality
    clusterer = None
    try:
        if separateChars:
            if tokenizer[:7] == "nemesys":
                clusterer = DBSCANadjepsClusterer(dc, nonCharSegs, S=kneedleSensitivity)
                if args.refinement in ["emzcPCAmocoSF", "zerocharPCAmocoSF"]:
                    clusterer.eps *= 1.3
            else:
                clusterer = DBSCANsegmentClusterer(dc, nonCharSegs, S=kneedleSensitivity)
        else:
            if tokenizer[:7] == "nemesys":
                clusterer = DBSCANadjepsClusterer(dc, segments2cluster, S=kneedleSensitivity)
            else:
                clusterer = DBSCANsegmentClusterer(dc, segments2cluster, S=kneedleSensitivity)
        if isinstance(clusterer, DBSCANsegmentClusterer):
            clusterer.preventLargeCluster()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed using DBSCAN."
              " The original exception message was:\n ", e, "\nFalling back to OPTICS clusterer.")
        ms = round(math.sqrt(len(nonCharSegs if separateChars else segments2cluster)))
        clusterer = OPTICSsegmentClusterer(dc, nonCharSegs, min_samples=ms)

    inferenceParams = TitleBuilderSens(tokenizer, refinement, args.sigma, clusterer)

    cauldron = SegmentClusterCauldron(clusterer, analysis_method)

    if separateChars:
        cauldron.appendCharSegments(charSegments)
    if singularsFromNoise:
        cauldron.extractSingularFromNoise()

    cauldron.clustersOfUniqueSegments()

    fTypeTemplates = cauldron.exportAsTemplates()

    ftclusters = {ftc.fieldtype: ftc.baseSegments for ftc in fTypeTemplates}
    ftclusters["Noise"] = cauldron.noise

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Report: write cluster elements to csv
    # # # # # # # # # # # # # # # # # # # # # # # #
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
            topoplot = SegmentTopology(clusterStats, fTypeTemplates, cauldron.noise, dc)
            topoplot.writeFigure(specimens, inferenceParams, elementsReport, filechecker)

        writeFieldTypesTikz(comparator, segmentedMessages, fTypeTemplates, filechecker)
    else:
        elementsReport = SegmentClusterReport(filechecker, filechecker.reportFullPath)
        elementsReport.write(ftclusters)

    filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    writeSemanticTypeHypotheses(cauldron, filechecker)

    if args.interactive:
        IPython.embed()
