"""
Infer messages from PCAPs by Value Delta / Value Variance
and write FMS and other evaluation data to report.

Based on NEMESYS, Usenix WOOT 2018.
"""

import argparse
import time
from typing import Dict, List, Union

import IPython

from nemere.core import reportWriter
from nemere.core.evaluationHelpers import StartupFilecheck, sigmapertrace
from nemere.core.loader import SpecimenLoader
from nemere.core.message import AbstractMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.analyzers import BitCongruenceDeltaGauss, ValueVariance
from nemere.inference.segmentHandler import symbolsFromSegments, charRefinements
from nemere.validation.dissectorMatcher import MessageComparator, FormatMatchScore, DissectorMatcher
from nemere.visualization.multiPlotter import MultiMessagePlotter

debug = False


def mapQualities2Messages(m2q: Dict[AbstractMessage, FormatMatchScore]) \
        -> Dict[float, List[AbstractMessage]]:
    """
    Create a mapping from FMS values to messages of this quality aspects.

    :param m2q: A mapping of Messages to their quality aspects.
    :return: A mapping of FMS (rounded to 3 positions) to a list of messages with that quality.
    """
    q2m = dict()
    for q in m2q.values():
        qkey = round(q.score, 3)
        if qkey not in q2m:
            q2m[qkey] = list()
        q2m[qkey].append(q.message)
    return q2m


def bcDeltaPlot(bcdg_mmm: List[Union[ValueVariance, BitCongruenceDeltaGauss]], specimens: SpecimenLoader,
                comparator: MessageComparator, isInteractive: bool = False):
    """
    Plot values for the messages with the best, average, and worst FMS.

    :param bcdg_mmm: Example message analysis results to plot. Expects three elements in the list.
    :param specimens: Loaded specimens.
    :param comparator: Message comparator.
    :param isInteractive: Whether interactive mode is active.
    """
    fieldEnds = [comparator.fieldEndsPerMessage(bcdg.message) for bcdg in bcdg_mmm]

    mmp = MultiMessagePlotter(specimens, 'valueDelta', 3, 1, isInteractive)
    for ax in mmp._axes.flat:
        ax.tick_params(labelsize=7)
        ax.set_xlabel('Byte Position', fontdict={'fontsize': 7})
    mmp.setFigureSize(3.136, 3 * (.667 * 3.136 + 0.14))
    mmp.plotSubfigs([a.values for a in bcdg_mmm],
                    fieldEnds=fieldEnds, fieldEndMarks=False)
    mmp.printMessageBytes([a.message for a in bcdg_mmm], {'size': 4})
    mmp.writeOrShowFigure()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate segments of messages using Value Variance method and evaluate against tshark dissectors: '
                    'Write a report containing the FMS for each message and other evaluation data.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-i', '--interactive', help='Open IPython prompt after finishing the analysis.',
                        action="store_true")
    parser.add_argument('-s', '--sigma', type=float, help='Sigma for noise reduction (gauss filter), default: trace-specific or 0.6.')
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the topmost payload.')
    parser.add_argument('-e', '--littleendian', help='Toggle presumed endianness to little.',
                        action="store_true")
    parser.add_argument('-p', '--with-plots', dest='with_plots', action='store_true',
                        help='Generate plots for representative messages.')
    parser.add_argument('--bcdg', action='store_true', default=False,
                        help='Use BitCongruenceDeltaGauss instead of ValueVariance.')
    args = parser.parse_args()

    filechecker = StartupFilecheck(args.pcapfilename)

    if not args.sigma:
        sigma = sigmapertrace.get(filechecker.pcapbasename, 0.6)
    else:
        sigma = args.sigma

    print("Load messages...")
    specimens = SpecimenLoader(args.pcapfilename, args.layer)
    comparator = MessageComparator(specimens, layer=args.layer,
                                   failOnUndissectable=False, debug=debug)

    print("Segment messages...")
    if args.bcdg:
        inferenceTitle = f'bcDeltaGauss{sigma:.1f}'
    else:
        inferenceTitle = f'ValueVariance{sigma:.1f}'
    if args.littleendian:
        inferenceTitle += 'le'

    startsegmentation = time.time()
    segmentsPerMsg = list()
    for l4msg in specimens.messages:
        if args.bcdg:
            analyzer = BitCongruenceDeltaGauss(l4msg)
            analyzer.setAnalysisParams(sigma)
        else:
            analyzer = ValueVariance(l4msg)
        analyzer.analyze()
        segmentsPerMsg.append(analyzer.messageSegmentation())
    runtimeSegmentation = time.time() - startsegmentation
    refinedPerMsg = charRefinements(segmentsPerMsg)
    runtimeRefinement = time.time() - startsegmentation

    print('Segmented and refined in {:.3f}s'.format(runtimeRefinement))

    symbols = symbolsFromSegments(segmentsPerMsg)
    refinedSymbols = symbolsFromSegments(refinedPerMsg)

    comparator.pprintInterleaved(refinedSymbols)

    # calc FMS per message
    print("Calculate FMS...")
    message2quality = DissectorMatcher.symbolListFMS(comparator, refinedSymbols)

    if args.with_plots or args.interactive:
        quality2messages = mapQualities2Messages(message2quality)
        msg2analyzer = {segs[0].message: segs[0].analyzer for segs in refinedPerMsg}
        minmeanmax = reportWriter.getMinMeanMaxFMS([round(q.score, 3) for q in message2quality.values()])
        bcdg_mmm = [msg2analyzer[quality2messages[q][0]] for q in minmeanmax]
        bcDeltaPlot(bcdg_mmm, specimens, comparator, args.interactive)

    if args.interactive:
        print('Loaded PCAP in: specimens, comparator')
        print('Inferred messages in: symbols, refinedSymbols')
        print('FMS of messages in: message2quality, quality2messages, minmeanmax')
        IPython.embed()
    else:
        reportFolder = filechecker.reportWithTimestamp(inferenceTitle)
        reportWriter.writeReport(message2quality, runtimeRefinement,
                                 comparator, inferenceTitle, reportFolder)
        reportWriter.writeReport(DissectorMatcher.symbolListFMS(comparator, symbols), runtimeSegmentation,
                                 comparator, inferenceTitle + '_withoutRefinement', reportFolder)
        filechecker.writeReportMetadata()
