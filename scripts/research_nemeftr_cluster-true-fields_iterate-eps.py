"""
NEMEFTR: Optimal-segmentation baseline. Determine the best epsilon value by iterating all epsilons between 0.05 and 0.5.

Plot and print dissimilarities between segments. Clusters on dissimilarities and compares the results to ground truth.
Segmentations are obtained by dissectors and apply field type identification to them.
Output for evaluation are a dissimilarity topology plot, histogram and segment cluster statistics.

Takes a PCAP trace of a known protocol, dissects each message into their fields, and yields segments from each of them.
These segments get analyzed by the given analysis method which is used as feature to determine their similarity.
The distance matrix is generated using representatives for field-type-hypothesis specific values modifications (chars).
Similar fields are then clustered by DBSCAN iterating all epsilons between 0.05 and 0.5.
In addition, a MDS projection into a 2D plane for visualization of the relative distances of the features is plotted.
"""

import argparse
import math
from collections import Counter
from matplotlib import pyplot as plt
import IPython
import numpy

from nemere.core.evaluationHelpers import (
    analyses, annotateFieldTypes, labelForSegment,
    StartupFilecheck, consolidateLabels, CachedDistances
)
from nemere.core.reportWriter import CombinatorialClustersReport, reportFolder, SegmentClusterGroundtruthReport
from nemere.inference.templates import DBSCANsegmentClusterer, ClusterAutoconfException
from nemere.inference.segmentHandler import segments2clusteredTypes, isExtendedCharSeq
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.core.loader import SpecimenLoader
from nemere.visualization.distancesPlotter import DistancesPlotter
from nemere.visualization.singlePlotter import SingleMessagePlotter
from nemere.core.pcap_importer import TOP_LAYER

debug = False

# fix the analysis method to VALUE
analysisTitle = 'value'
# fix the distance method to canberra
distance_method = 'canberra'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Analyze fields as segments of messages and plot field type identification quality across eps values.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the topmost payload.')
    parser.add_argument('-p', '--with-plots',
                        help='Write plots and statistics.',
                        action="store_true")
    parser.add_argument('-i', '--interactive', help='Show interactive plot instead of writing output to file and '
                                                    'open ipython prompt after finishing the analysis.',
                        action="store_true")
    args = parser.parse_args()

    filechecker = StartupFilecheck(args.pcapfilename)
    withplots = args.with_plots
    analyzerType = analyses[analysisTitle]
    analysisArgs = None

    # segment messages according to true fields from the labels and filter 1-byte segments before clustering
    fromCache = CachedDistances(args.pcapfilename, analysisTitle, args.layer)
    fromCache.debug = debug
    fromCache.configureAnalysis(analysisArgs)
    fromCache.configureTokenizer("tshark", filtering=True)
    try:
        fromCache.get()
    except ClusterAutoconfException as e:
        print("Initial clustering of the segments in the trace failed. The protocol in this trace cannot be inferred. "
              "The original exception message was:\n", e)
        exit(10)
    specimens, comparator, dc = fromCache.specimens, fromCache.comparator, fromCache.dc
    assert isinstance(comparator, MessageComparator)

    separateChars = False

    # extract char sequences
    if separateChars:
        charSegments = list()
        nonCharSegs = list()
        for seg in dc.rawSegments:
            if isExtendedCharSeq(seg.bytes):
                charSegments.append(seg)
            else:
                nonCharSegs.append(seg)

    print("Clustering...")
    for epsint in range(5, 50):
        eps = epsint * 0.01
        min_samples = round(math.log(len(dc.segments)))
        try:
            if separateChars:
                clusterer = DBSCANsegmentClusterer(dc, nonCharSegs, min_samples=min_samples, eps=eps)
            else:
                clusterer = DBSCANsegmentClusterer(dc, dc.rawSegments, min_samples=min_samples, eps=eps)
        except ClusterAutoconfException as e:
            print(f"Clustering with eps={eps:.2f} failed. Exception:\n", e)
            continue

        # only unique and sqrt instead of ln
        clusterer.min_samples = round(math.sqrt(len(clusterer.distanceCalculator.segments)))

        titleFormat = "{} (eps {:.3f}, ms {})".format(distance_method, eps, clusterer.min_samples)

        if withplots:
            # Histogram of all the distances between the segments
            hstplt = SingleMessagePlotter(specimens, 'histo-distance-1nn-' + titleFormat, False)
            knn = [dc.neighbors(seg)[0][1] for seg in dc.segments]
            hstplt.histogram(knn, bins=[x / 50 for x in range(50)])
            plt.axvline(clusterer.eps, label="{:.3f}".format(clusterer.eps), color="darkmagenta")
            hstplt.writeOrShowFigure(filechecker.reportFullPath)
            plt.clf()

        segmentGroups = segments2clusteredTypes(clusterer, analysisTitle, False, charSegments if separateChars else None)
        titleFormat = "{} ({}, eps {:.3f}, ms {})".format(
            segmentGroups[0][0], distance_method, eps, clusterer.min_samples)

        # The same value in different segments only represented once
        uniqueClusters = list()
        for cLabel, elements in segmentGroups[0][1]:
            uniqueSegments = {(sLabel, dc.segments[dc.segments2index([tSegment])[0]]) for sLabel, tSegment in elements}
            uniqueClusters.append((cLabel, sorted(uniqueSegments, key=lambda x: x[1].values)))
        mixedSegments = [seg for seg, cnt in
                         Counter(tSegment for cLabel, elements in uniqueClusters for sLabel, tSegment in elements).items() if cnt > 1]
        for tSegment in mixedSegments:
            mixedClusters = [elements for cLabel, elements in uniqueClusters
                             if tSegment in (sElem for sLabel, sElem in elements)]
            assert len(mixedClusters) < 2
            toReplace = [sIdx for sIdx, sTuple in enumerate(mixedClusters[0]) if sTuple[1] == tSegment]
            for rIdx in reversed(sorted(toReplace)):
                del mixedClusters[0][rIdx]
            mixedClusters[0].append(("[mixed]", tSegment))
        uniqueGroups = [(segmentGroups[0][0], uniqueClusters)]

        if withplots:
            print("Plot distances...")
            sdp = DistancesPlotter(specimens, 'distances-' + titleFormat, False)
            labels = numpy.array([labelForSegment(uniqueGroups, seg) for seg in dc.segments])

            uniqueLabelCount = len(set(labels))
            if uniqueLabelCount > 20:
                consolidateLabels(labels)
                uniqueLabelCount = len(set(labels))
                if uniqueLabelCount > 20:
                    print("Still too many cluster labels!")

            sdp.plotManifoldDistances(dc.segments, dc.distanceMatrix, labels)
            sdp.writeOrShowFigure(filechecker.reportFullPath)
            del sdp

        print("Prepare output...")
        ftclusters = {label: [e for t, e in elements]
                      for label, elements in uniqueGroups[0][1]}
        noisekeys = [ftk for ftk in ftclusters.keys() if ftk.find("Noise") >= 0]
        if len(noisekeys) > 0:
            ftclusters["Noise"] = ftclusters[noisekeys[0]]
            del ftclusters[noisekeys[0]]
        groundtruth = {seg: seg.fieldtype
                       for l, segs in ftclusters.items() for seg in segs}

        report = CombinatorialClustersReport(groundtruth, filechecker)
        report.write(ftclusters, titleFormat)

        elementsReport = SegmentClusterGroundtruthReport(comparator, dc.segments, filechecker)
        elementsReport.write(ftclusters)

    filechecker.writeReportMetadata(None)

    if args.interactive:
        IPython.embed()
