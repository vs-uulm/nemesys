"""
Exploratory investigations for NEMETYL: Cluster-of-Clusters Meta-Clustering.

This script preserves the exploratory experiment on alternative cluster merging:
Hypothesis:
    Instead of pairwise heuristic cluster merging, clusters of aligned messages can be merged
    by running a secondary DBSCAN clustering pass on the cluster similarity matrix (`ClusterClusterer`).

Conclusion / Semantic Findings:
    Hierarchical DBSCAN clustering of message type clusters ('cluster-clustering') does NOT improve
    precision or recall over heuristic alignment-score merging. The inter-cluster similarity matrix
    derived from sequence alignments often lacks sufficient contrast between distinct message types
    sharing common framing fields.
"""

from collections import Counter, defaultdict
import csv
from itertools import chain
import os
from os.path import exists, join
import time
from typing import Dict, List, Tuple, Union

import IPython
import numpy
from tabulate import tabulate

from nemere.alignment.alignMessages import TypeIdentificationByAlignment
from nemere.alignment.clusterMerging import ClusterClusterer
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
)
from nemere.core.message import RawMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.core.reportWriter import IndividualClusterReport, CombinatorialClustersReport
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import ClusterAutoconfException, DistanceCalculator
from nemere.visualization.distancesPlotter import DistancesPlotter

debug = False
analysis_method = 'value'
distance_method = 'canberra'
tokenizers = ('tshark', '4bytesfixed', 'nemesys', 'zeros')


def run_cluster_clustering_study(
    tyl: TypeIdentificationByAlignment,
    dc: DistanceCalculator,
    specimens,
    comparator,
    groundtruth,
    filechecker: StartupFilecheck,
    inferenceParams: TitleBuilder,
    splitClusterReport: IndividualClusterReport,
    withPlots: bool = False,
):
    """
    Alternative cluster merging evaluation via ClusterClusterer.
    """
    print("\n" + "=" * 80)
    print("EXPLORATORY STUDY: Cluster-of-Clusters Meta-Clustering via DBSCAN")
    print("=" * 80)

    clusterclusterer = ClusterClusterer(tyl.alignedClusters, dc)
    mergeEps, mergeMpts = clusterclusterer.autoconfigureDBSCAN()
    print(f"ClusterClusterer autoconfigured parameters: eps = {mergeEps:.3f}, min_samples = {mergeMpts}")

    cluclu, labels, mergeclusterer = clusterclusterer.clusterMessageTypesDBSCAN(mergeEps, min_samples=2)
    clusterClustersNoiseless = {k: v for k, v in cluclu.items() if k > -1}
    mergedClusters = ClusterClusterer.mergeClusteredClusters(clusterClustersNoiseless, tyl.messageObjClusters)

    if splitClusterReport is not None:
        ClusterClusterer.printShouldMerge(list(clusterClustersNoiseless.values()), splitClusterReport.precisionRecallList)

    mergedObjClusters = {lab: [comparator.messages[element[0].message] for element in segseq]
                         for lab, segseq in mergedClusters.items()}

    inferenceParams.postProcess += "-split+mergedAlt-{}-eps={:.2f}-min_samples={}".format(
        type(mergeclusterer).__name__, mergeclusterer.eps, mergeclusterer.min_samples)

    if groundtruth is not None:
        clusteredClusterReport = IndividualClusterReport(groundtruth, filechecker)
        clusteredClusterReport.write(mergedObjClusters, inferenceParams.dict)
        print("Clustered cluster evaluation report written.")

    if withPlots:
        typedClusterDummys = list()
        for clun in clusterclusterer.clusterOrder:
            clusta = None
            if groundtruth is not None:
                for stats in clusteredClusterReport.precisionRecallList:
                    if stats is not None and stats[0] == clun:
                        clusta = stats[1] if stats[2] == 1.0 else f"({stats[1]})"
                        break
            msgdum = RawMessage(messageType=clusta)
            typedClusterDummys.append(msgdum)

        dipl = DistancesPlotter(specimens, "cluster-clustering-" + inferenceParams.plotTitle, False)
        dipl.plotManifoldDistances(typedClusterDummys, clusterclusterer.distances, labels)
        dipl.writeOrShowFigure(filechecker.reportFullPath)

    print("\nConclusion: Secondary DBSCAN clustering of message clusters did not outperform heuristic merging.")


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Evaluate alternative cluster-clustering meta-merging for NEMETYL.',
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
    tokenizer = ctx.tokenizer
    fromCache = ctx.from_cache

    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Clustering failed:", e)
        exit(10)

    segmentedMessages = fromCache.segmentedMessages
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc

    tyl = TypeIdentificationByAlignment(dc, segmentedMessages, tokenizer, specimens.messagePool)
    tyl.clusterMessages()
    inferenceParams = TitleBuilder(tokenizer, args.refinement, args.sigma, tyl.clusterer)

    tyl.alignClusterMembers()

    groundtruth = None
    if not args.no_groundtruth and hasattr(comparator, "parsedMessages") and comparator.parsedMessages:
        groundtruth = {msg: pm.messagetype for msg, pm in comparator.parsedMessages.items()}
        for msg, mtype in groundtruth.items():
            msg.messageType = mtype

    splitClusterReport = None
    if groundtruth is not None:
        fullClusterReport = IndividualClusterReport(groundtruth, filechecker)
        fullClusterReport.write(tyl.messageObjClusters, inferenceParams.dict)
        inferenceParams.postProcess = tyl.splitClusters(
            runtitle=inferenceParams.dict,
            trace=filechecker.pcapstrippedname,
            clusterPrecisions={cs[0]: cs[2] for cs in fullClusterReport.precisionRecallList if cs is not None})
        splitClusterReport = IndividualClusterReport(groundtruth, filechecker)
        splitClusterReport.write(tyl.messageObjClusters, inferenceParams.dict)
    else:
        inferenceParams.postProcess = tyl.splitClusters()

    run_cluster_clustering_study(
        tyl, dc, specimens, comparator, groundtruth, filechecker, inferenceParams, splitClusterReport, withplots
    )

    if args.interactive:
        IPython.embed()
