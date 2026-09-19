"""
Reference implementation for calling NEMEPCA, the
**PCA-refined NEMESYS: NEtwork MEssage Syntax analysYS**
message format inference method with an unknown protocol.

Infer messages from PCAPs by the NEMESYS approach (BCDG-segmentation)
and write inference result to the terminal. Finally drop to an IPython console
and expose API to interact with the result.
"""

import argparse
import csv
import time
from itertools import islice
from os.path import exists, join
from typing import List, Union

import IPython
import numpy

from nemere.core.evaluationHelpers import StartupFilecheck, CachedDistances, analyses
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.formatRefinement import RelocatePCA
from nemere.inference.segmentHandler import (
    isExtendedCharSeq,
    originalRefinements,
    baseRefinements,
    pcaRefinements,
    pcaPcaRefinements,
    zeroBaseRefinements,
    nemetylRefinements,
    zerocharPCAmocoSFrefinements,
    pcaMocoRefinements,
    zerocharPCAmocoRefinements,
    entropymergeZeroCharPCAmocoSFrefinements,
)
from nemere.inference.templates import FieldTypeContext, ClusterAutoconfException
from nemere.visualization.simplePrint import SegmentPrinter

debug = False

# fix the analysis method to VALUE
analysisTitle = 'value'
# fix the distance method to canberra
distance_method = 'canberra'
# use NEMESYS segments
tokenizer = 'nemesys'

refinementMethods = [
    "original",  # WOOT2018 paper, merge/resplit chars
    "base",      # merge/resplit chars + moco + cumuchars
    "nemetyl",   # INFOCOM2020 paper, base + splitfirstseg
    "PCA",       # 2-pass PCA
    "PCA1",      # 1-pass PCA
    "PCAmoco",   # 2-pass PCA + moco
    "zeroPCA",   # zero+base + 1-pass PCA
    "zero",      # zero+base
    "zerocharPCAmoco",    # PCA1 + moco + crop char
    "zerocharPCAmocoSF",  # zerocharPCAmoco + split fixed (v2)
    "emzcPCAmocoSF",      # zerocharPCAmocoSF + entropy based merging
]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Cluster NEMESYS segments of messages according to similarity and refine formats via PCA.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-i', '--interactive',
                        help='Show interactive plot instead of writing output to file and '
                             'open ipython prompt after finishing the analysis.',
                        action="store_true")
    parser.add_argument('-s', '--sigma', type=float,
                        help='Sigma for noise reduction (gauss filter) in NEMESYS, default: 1.2', default=1.2)
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the topmost payload.')
    parser.add_argument('-f', '--refinement', help='Select segment refinement method.',
                        choices=refinementMethods, default=refinementMethods[-1])
    parser.add_argument('-e', '--littleendian', help='Toggle presumed endianness to little.',
                        action="store_true")
    args = parser.parse_args()

    filechecker = StartupFilecheck(args.pcapfilename)
    analyzerType = analyses[analysisTitle]
    analysisArgs = None
    if tokenizer == "nemesys" and args.littleendian:
        tokenizer = "nemesysle"

    # for PCA refinement evaluation
    collectedSubclusters: List[Union[RelocatePCA, FieldTypeContext]] = list()

    # cache/load the DistanceCalculator to the filesystem
    fromCache = CachedDistances(args.pcapfilename, analysisTitle, args.layer)
    fromCache.debug = debug
    fromCache.dissectGroundtruth = False
    if analysisArgs is not None:
        fromCache.configureAnalysis(*analysisArgs)
    fromCache.configureTokenizer(tokenizer, args.sigma)

    inferenceTitle = f"{tokenizer}-s{fromCache.sigma:.1f}"
    refinement = args.refinement if args.refinement is not None else "un"
    refinementTitle = inferenceTitle + "_" + refinement + '-refined'

    if args.refinement == "original":
        fromCache.configureRefinement(originalRefinements)
    elif args.refinement == "base":
        fromCache.configureRefinement(baseRefinements)
    elif args.refinement == "nemetyl":
        fromCache.configureRefinement(nemetylRefinements)
    elif args.refinement == "zeroPCA":
        fromCache.configureRefinement(
            lambda i: pcaRefinements(
                zeroBaseRefinements(i),
                littleEndian=args.littleendian,
                reportFolder=filechecker.reportWithTimestamp(refinementTitle),
                collectedSubclusters=collectedSubclusters,
            )
        )
    elif args.refinement == "zero":
        fromCache.configureRefinement(zeroBaseRefinements)
    elif args.refinement == "PCA1":
        fromCache.configureRefinement(
            pcaRefinements,
            littleEndian=args.littleendian,
            reportFolder=filechecker.reportWithTimestamp(refinementTitle),
            collectedSubclusters=collectedSubclusters,
        )
    elif args.refinement == "PCA":
        fromCache.configureRefinement(
            pcaPcaRefinements,
            littleEndian=args.littleendian,
            reportFolder=filechecker.reportWithTimestamp(refinementTitle),
            collectedSubclusters=collectedSubclusters,
        )
    elif args.refinement == "PCAmoco":
        fromCache.configureRefinement(
            pcaMocoRefinements,
            littleEndian=args.littleendian,
            reportFolder=filechecker.reportWithTimestamp(refinementTitle),
            collectedSubclusters=collectedSubclusters,
        )
    elif args.refinement == "zerocharPCAmoco":
        fromCache.configureRefinement(
            zerocharPCAmocoRefinements,
            littleEndian=args.littleendian,
            reportFolder=filechecker.reportWithTimestamp(refinementTitle),
            collectedSubclusters=collectedSubclusters,
            trace=filechecker.pcapstrippedname,
        )
    elif args.refinement == "zerocharPCAmocoSF":
        fromCache.configureRefinement(
            zerocharPCAmocoSFrefinements,
            littleEndian=args.littleendian,
            reportFolder=filechecker.reportWithTimestamp(refinementTitle),
            collectedSubclusters=collectedSubclusters,
            trace=filechecker.pcapstrippedname,
        )
    elif args.refinement == "emzcPCAmocoSF":
        fromCache.configureRefinement(
            entropymergeZeroCharPCAmocoSFrefinements,
            littleEndian=args.littleendian,
            reportFolder=filechecker.reportWithTimestamp(refinementTitle),
            collectedSubclusters=collectedSubclusters,
            trace=filechecker.pcapstrippedname,
        )
    else:
        print("No refinement selected. Performing raw segmentation.")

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
        IPython.embed()
