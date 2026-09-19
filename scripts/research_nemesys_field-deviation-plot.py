"""
Infer messages from PCAPs by the NEMESYS approach (BCDG-segmentation)
and plot the amount deviating boundaries to a histogram.

Usenix WOOT 2018.
"""

import argparse
import time

import matplotlib.pyplot as plt
import IPython

from nemere.core.evaluationHelpers import StartupFilecheck, sigmapertrace
from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import TOP_LAYER
from nemere.inference.segmentHandler import (
    bcDeltaGaussMessageSegmentation,
    bcDeltaGaussMessageSegmentationLE,
    refinements,
    symbolsFromSegments,
)
from nemere.validation.dissectorMatcher import MessageComparator
from nemere.visualization.singlePlotter import SingleMessagePlotter

debug = False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate segments of messages using the NEMESYS method and evaluate against tshark dissectors: '
                    'Plot the amount of deviating boundaries to a histogram.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-i', '--interactive', help='Open IPython prompt after finishing the analysis.',
                        action="store_true")
    parser.add_argument('-s', '--sigma', type=float, help='Sigma for noise reduction (gauss filter), default: trace-specific or 0.6.')
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the topmost payload.')
    parser.add_argument('-e', '--littleendian', help='Toggle presumed endianness to little.',
                        action="store_true")
    parser.add_argument('-c', '--columns', type=int, default=2,
                        help='Adjust width/aspect ratio for use in one USENIX column wide plot (1) or '
                             'for one USENIX column sideways leaving space for the caption (2).')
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
    inferenceTitle = f'bcDeltaGauss{sigma:.1f}'
    if args.littleendian:
        inferenceTitle += 'le'

    startsegmentation = time.time()
    if args.littleendian:
        segmentsPerMsg = bcDeltaGaussMessageSegmentationLE(specimens, sigma)
    else:
        segmentsPerMsg = bcDeltaGaussMessageSegmentation(specimens, sigma)
    runtimeSegmentation = time.time() - startsegmentation
    refinedPerMsg = refinements(segmentsPerMsg)
    runtimeRefinement = time.time() - startsegmentation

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

    if args.interactive:
        IPython.embed()
