"""
Reference implementation for calling NEMEPCA, the
**PCA-refined NEMESYS: NEtwork MEssage Syntax analysYS**
message format inference method with an unknown protocol.

Infer messages from PCAPs by the NEMESYS approach (BCDG-segmentation)
and write inference result to the terminal. Finally drop to an IPython console
and expose API to interact with the result.
"""

import csv
import time
from itertools import islice
from os.path import exists, join
from typing import List, Union

import IPython
import numpy

from nemere.core.cli import build_argument_parser, bootstrap_runner, PCA_REFINEMENT_METHODS
from nemere.core.evaluationHelpers import StartupFilecheck, analyses
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segmentHandler import isExtendedCharSeq
from nemere.inference.templates import FieldTypeContext, ClusterAutoconfException
from nemere.visualization.simplePrint import SegmentPrinter

debug = False

# fix the analysis method to VALUE
analysisTitle = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
# use NEMESYS segments
tokenizer = 'nemesys'


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Cluster NEMESYS segments of messages according to similarity and refine formats via PCA.',
        pcap=True,
        interactive=True,
        sigma=True,
        sigma_default=1.2,
        layer=True,
        endian=True,
        refinement=PCA_REFINEMENT_METHODS,
        refinement_default=PCA_REFINEMENT_METHODS[-1],
    )
    args = parser.parse_args()

    args.tokenizer = tokenizer
    filechecker = StartupFilecheck(args.pcapfilename)
    refinement = args.refinement if args.refinement is not None else "un"
    refinementTitle = f"{tokenizer}-s{args.sigma:.1f}_{refinement}-refined"
    report_folder = filechecker.reportWithTimestamp(refinementTitle)

    # for PCA refinement evaluation
    collectedSubclusters: List[Union[RelocatePCA, FieldTypeContext]] = list()

    ctx = bootstrap_runner(
        args,
        analysis_title=analysisTitle,
        sigma_default=1.2,
        dissect_groundtruth=False,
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

    refinedSegmentedMessages = fromCache.segmentedMessages
    inferredSegmentedMessages = fromCache.rawSegmentedMessages
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc
    segmentationTime, dist_calc_segmentsTime = fromCache.segmentationTime, fromCache.dist_calc_segmentsTime
    runtimeRefinement = time.time() - startRefinement
    print('Segmented and refined in {:.3f}s'.format(runtimeRefinement))

    relevantSubclusters, eigenVnV, screeKnees = RelocatePCA.filterRelevantClusters(
        [a.similarSegments for a in collectedSubclusters if isinstance(a, RelocatePCA)]
    )

    # output visualization of at most 100 messages on terminal and all into file
    segprint = SegmentPrinter(refinedSegmentedMessages)
    segprint.toConsole(islice(specimens.messagePool.keys(), 100))
    segprint.toTikzFile(islice((msg for msg in specimens.messagePool.keys() if len(msg.data) < 200), 100))

    # write statistics ...
    scoFile = "subcluster-overview.csv"
    scoHeader = ["trace", "cluster label", "cluster size", "max segment length",
                 "interesting", "length diff", "# unique", "is char",
                 "min dissimilarity", "max dissimilarity", "mean dissimilarity"]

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

    segFn = "segmentclusters-" + filechecker.pcapstrippedname + ".csv"
    with open(join(filechecker.reportWithTimestamp(refinementTitle), segFn), "a", newline="") as segfile:
        segcsv = csv.writer(segfile)
        for sc in collectedSubclusters:
            if isinstance(sc, RelocatePCA):
                segcsv.writerows([
                    [],
                    ["# Cluster", sc.similarSegments.fieldtype, "Segments", len(sc.similarSegments.baseSegments)],
                    ["-" * 10] * 4,
                ])
                segcsv.writerows(
                    {(seg.bytes.hex(), seg.bytes) for seg in sc.similarSegments.baseSegments}
                )
            else:
                segcsv.writerows([
                    [],
                    ["# Cluster", sc.fieldtype, "Segments", len(sc.baseSegments)],
                    ["-" * 10] * 4,
                ])
                segcsv.writerows(
                    {(seg.bytes.hex(), seg.bytes) for seg in sc.baseSegments}
                )

    filechecker.writeReportMetadata(fromCache.dccachefn if fromCache.isLoaded else None)

    if args.interactive:
        print("\nAccess inferred message segments via variables: "
              "inferredSegmentedMessages, refinedSegmentedMessages, relevantSubclusters\n")
        IPython.embed()
