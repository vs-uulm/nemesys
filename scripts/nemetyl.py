"""
Reference implementation for calling NEMETYL, the NEtwork MEssage TYpe identification by aLignment
with an unknown protocol.
INFOCOM 2020.

Use different segmenters to tokenize messages and align segments on the similarity of their "personality"
derived from the segments' features. The selected segmenter yields segments from each message. These segments are
analyzed by the given analysis method which is used as feature to determine their similarity.
Similar fields are then aligned to determine a score that is used as affinity value (dissimilarities) of messages
for clustering. The clusters are refined by splitting and merging on heuristics.
"""

import csv
import os
from os.path import exists, join
import time
from typing import List, Dict, Tuple

import IPython
import numpy

from nemere.alignment.alignMessages import TypeIdentificationByAlignment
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
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.segments import MessageSegment
from nemere.inference.templates import (
    DistanceCalculator,
    Template,
    ClusterAutoconfException,
)

debug = False

# fix the analysis method to VALUE
analysis_method = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
roundingprecision = 10**8


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Analyze fields as segments of messages and align on the similarity of their "personality" '
                    'derived from the segments\' features.',
        pcap=True,
        interactive=True,
        layer=True,
        endian=True,
        tokenizer=ALL_TOKENIZERS,
        tokenizer_default="nemesys",
        sigma=True,
        sigma_default=0.9,
        refinement=DEFAULT_REFINEMENT_METHODS,
        refinement_default=DEFAULT_REFINEMENT_METHODS[-2],
        plots=True,
        merging=True,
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

    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed. The protocol in this trace cannot be inferred. "
              "The original exception message was:\n", e)
        exit(10)
    segmentedMessages = fromCache.segmentedMessages
    specimens, _, dc = fromCache.specimens, fromCache.comparator, fromCache.dc
    segmentationTime, dist_calc_segmentsTime = fromCache.segmentationTime, fromCache.dist_calc_segmentsTime

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Start the NEMETYL inference process
    tyl_kwargs = ctx.merging_params if ctx.merging_params is not None else {}
    tyl = TypeIdentificationByAlignment(dc, segmentedMessages, tokenizer, specimens.messagePool, **tyl_kwargs)
    # # # # # # # # # # # # # # # # # # # # # # # #

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Calculate Alignment-Score and CLUSTER messages
    tyl.clusterMessages()
    # Prepare basic information about the inference run for the report
    inferenceParams = TitleBuilder(tokenizer, args.refinement, args.sigma, tyl.clusterer)
    # # # # # # # # # # # # # # # # # # # # # # # #
    if withplots:
        # plot message distances and clusters
        print("Plot distances...")
        from nemere.visualization.distancesPlotter import DistancesPlotter
        dp = DistancesPlotter(specimens, 'message-distances_' + inferenceParams.plotTitle, False)
        dp.plotManifoldDistances(
            [specimens.messagePool[seglist[0].message] for seglist in segmentedMessages],
            tyl.sm.distances, tyl.labels)
        dp.writeOrShowFigure(filechecker.reportFullPath)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # ALIGN cluster members
    tyl.alignClusterMembers()
    # # # # # # # # # # # # # # # # # # # # # # # #

    # # # # # # # # # # # # # # # # # # # # # # # #
    # SPLIT clusters based on fields without rare values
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

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Check for cluster MERGE candidates
    inferenceParams.postProcess = tyl.mergeClusters()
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
    # Write results to report
    # # # # # # # # # # # # # # # # # # # # # # # #
    writePerformanceStatistics(
        specimens, tyl.clusterer, inferenceParams.plotTitle,
        segmentationTime, dist_calc_segmentsTime,
        tyl.dist_calc_messagesTime, tyl.cluster_params_autoconfTime, tyl.cluster_messagesTime, tyl.align_messagesTime
    )
    filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # write alignments to csv
    # # # # # # # # # # # # # # # # # # # # # # # #
    csvpath = join(filechecker.reportFullPath,
                   f"NEMETYL-symbols-{inferenceParams.plotTitle}-{filechecker.pcapstrippedname}.csv")
    if not exists(csvpath):
        print('Write alignments to {}...'.format(csvpath))
        with open(csvpath, 'w', newline='') as csvfile:
            symbolcsv = csv.writer(csvfile)
            symbolcsv.writerow(["Cluster", "Type", "frame.time_epoch", "Field", "Alignment"])
            for clunu, clusg in tyl.alignedClusters.items():
                symbolcsv.writerows(
                    [clunu, "unknown"]
                    + [next(seg for seg in msg if seg is not None).message.date]
                    + [sg.bytes.hex() if sg is not None else '' for sg in msg] for msg in clusg
                )
    else:
        print("Symbols not saved. File {} already exists.".format(csvpath))
        if not args.interactive:
            IPython.embed()

    if args.interactive:
        print("\nAccess inferred alignments via variables: tyl, dc.rawSegments, segmentedMessages\n")
        IPython.embed()
