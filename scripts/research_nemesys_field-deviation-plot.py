"""
Evaluate NEMESYS segmentation against tshark dissectors (research version):
Count deviating boundaries within each message with reference to the dissector
and plot the amount deviating boundaries to a histogram.
Usenix WOOT 2018.
"""

import time

import matplotlib.pyplot as plt
import IPython

from nemere.core.cli import build_argument_parser, bootstrap_runner
from nemere.inference.segmentHandler import (
    bcDeltaGaussMessageSegmentation,
    bcDeltaGaussMessageSegmentationLE,
    charRefinements,
    symbolsFromSegments,
)
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.visualization.singlePlotter import SingleMessagePlotter

debug = False


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Generate segments of messages using the NEMESYS method and evaluate against tshark dissectors: '
                    'Plot the amount of deviating boundaries to a histogram.',
        pcap=True,
        interactive=True,
        sigma=True,
        layer=True,
        endian=True,
    )
    parser.add_argument('-c', '--columns', type=int, default=2,
                        help='Adjust width/aspect ratio for use in one USENIX column wide plot (1) or '
                             'for one USENIX column sideways leaving space for the caption (2).')
    args = parser.parse_args()

    ctx = bootstrap_runner(args, sigma_default=0.6, load_specimens=True)
    filechecker = ctx.filechecker
    sigma = ctx.sigma
    specimens = ctx.specimens

    comparator = MessageComparator(specimens, layer=args.layer,
                                   failOnUndissectable=False, debug=debug)

    print("Segment messages...")
    inferenceTitle = f'bcDeltaGauss{sigma:.1f}'
    if ctx.little_endian:
        inferenceTitle += 'le'

    startsegmentation = time.time()
    if ctx.little_endian:
        segmentsPerMsg = bcDeltaGaussMessageSegmentationLE(specimens, sigma)
    else:
        segmentsPerMsg = bcDeltaGaussMessageSegmentation(specimens, sigma)
    runtimeSegmentation = time.time() - startsegmentation

    print('Segmented in {:.3f}s'.format(runtimeSegmentation))
    print("Refine segments...")

    startrefinement = time.time()
    refinedPerMsg = charRefinements(segmentsPerMsg)
    runtimeRefinement = time.time() - startrefinement

    print('Segmented and refined in {:.3f}s'.format(runtimeRefinement))

    symbols = symbolsFromSegments(segmentsPerMsg)
    refinedSymbols = symbolsFromSegments(refinedPerMsg)

    print("Generate field deviation plot...")

    # Adjust aspect ratio
    if args.columns == 1:
        plt.figure(figsize=(3.136, 3.136 * .667 + 0.14))  # for one USENIX column wide plot
    else:
        plt.figure(figsize=(7, 3.136 + 0.29))  # for one USENIX column sideways leaving space for the caption

    smp = SingleMessagePlotter(specimens, 'distances-distribution_' + inferenceTitle, args.interactive)
    plt.tick_params(labelsize=7)
    plt.xlabel('Aligned Byte Position', fontdict={'fontsize': 7})
    smp.heatMapFieldComparison(comparator, refinedSymbols)
    smp.writeOrShowFigure()

    filechecker.writeReportMetadata()

    if args.interactive:
        IPython.embed()
