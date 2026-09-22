"""
Evaluate Value Variance method against tshark dissectors (research version)

Infer segments of messages by the Value Variance approach and evaluate against tshark dissectors:
Write a report containing the FMS for each message and other evaluation data.
Finally drop to an IPython console and expose API to interact with the result.
"""

import time
from typing import Dict, List

import IPython

from nemere.core import reportWriter
from nemere.core.cli import build_argument_parser, bootstrap_runner
from nemere.core.loader import SpecimenLoader
from nemere.core.message import AbstractMessage
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.analyzers import ValueVariance, BitCongruenceDeltaGauss
from nemere.inference.segmentHandler import (
    charRefinements,
    symbolsFromSegments,
)
from nemere.validation.dissectorMatcher import MessageComparator, FormatMatchScore, DissectorMatcher
from nemere.visualization.multiPlotter import MultiMessagePlotter

debug = False


def mapQualities2Messages(m2q: Dict[AbstractMessage, FormatMatchScore]) \
        -> Dict[float, List[AbstractMessage]]:
    """
    Map FMS to a list of messages that have this score.

    :param m2q: Mapping of messages to their score
    :return: Mapping of score to messages with that score
    """
    q2m = dict()
    for m, q in m2q.items():
        q2m.setdefault(round(q.score, 3), list()).append(m)
    return q2m


def bcDeltaPlot(bcdg_mmm: List[ValueVariance], specimens: SpecimenLoader,
                comparator: MessageComparator, isInteractive: bool = False):
    """
    Plot ValueVariance values for the messages with the best, average, and worst FMS.

    :param bcdg_mmm: Example message analysis results to plot. Expects three elements in the list.
    :param specimens: Loaded specimens.
    :param comparator: Comparator to obtain ground truth fields.
    :param isInteractive: Whether this is called in interactive mode.
    """
    fieldEnds = [comparator.fieldEndsPerMessage(bcdg.message) for bcdg in bcdg_mmm]

    mmp = MultiMessagePlotter(specimens, 'ValueVariance', 3, 1, isInteractive)
    for ax in mmp._axes.flat:
        ax.tick_params(labelsize=7)
        ax.set_xlabel('Byte Position', fontdict={'fontsize': 7})
    # aspect ratio 2:3
    mmp.setFigureSize(3.136, 3 * (.667 * 3.136 + 0.14))
    mmp.plotSubfigs([a.values for a in bcdg_mmm],
                    fieldEnds=fieldEnds, fieldEndMarks=False)
    mmp.writeOrShowFigure()
    del mmp


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Generate segments of messages using Value Variance method and evaluate against tshark dissectors: '
                    'Write a report containing the FMS for each message and other evaluation data.',
        pcap=True,
        interactive=True,
        sigma=True,
        layer=True,
        endian=True,
        plots=True,
        plots_help='Generate plots for representative messages.',
    )
    parser.add_argument('--bcdg', action='store_true', default=False,
                        help='Use BitCongruenceDeltaGauss instead of ValueVariance.')
    args = parser.parse_args()

    ctx = bootstrap_runner(args, sigma_default=0.6, load_specimens=True)
    filechecker = ctx.filechecker
    sigma = ctx.sigma
    specimens = ctx.specimens

    comparator = MessageComparator(specimens, layer=args.layer,
                                   failOnUndissectable=False, debug=debug)

    print("Segment messages...")
    if args.bcdg:
        inferenceTitle = f'bcDeltaGauss{sigma:.1f}'
    else:
        inferenceTitle = f'ValueVariance{sigma:.1f}'
    if ctx.little_endian:
        inferenceTitle += 'le'

    startsegmentation = time.time()
    if args.bcdg:
        bcdg = [BitCongruenceDeltaGauss(msg) for msg in specimens.messagePool.keys()]
        for bc in bcdg:
            bc.setAnalysisParams(sigma)
            bc.analyze()
    else:
        bcdg = [ValueVariance(msg) for msg in specimens.messagePool.keys()]
        for bc in bcdg:
            bc.analyze()
    segmentsPerMsg = [bc.messageSegmentation() for bc in bcdg]
    runtimeSegmentation = time.time() - startsegmentation

    print('Segmented in {:.3f}s'.format(runtimeSegmentation))
    print("Refine segments...")

    startrefinement = time.time()
    refinedPerMsg = charRefinements(segmentsPerMsg)
    runtimeRefinement = time.time() - startrefinement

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
