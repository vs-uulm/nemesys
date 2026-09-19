"""
Reference implementation for calling NEMESYS: NEtwork MEssage Syntax analysYS with an unknown protocol.
Usenix WOOT 2018.

Infer messages from PCAPs by the NEMESYS approach (BCDG-segmentation)
and write inference result to the terminal. Finally drop to an IPython console
and expose API to interact with the result.
"""

import argparse
import time
from itertools import islice
from typing import List

import IPython

from nemere.core.evaluationHelpers import StartupFilecheck, sigmapertrace
from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import TOP_LAYER
from nemere.core.symbol import Symbol
from nemere.inference.segmentHandler import (
    bcDeltaGaussMessageSegmentation,
    bcDeltaGaussMessageSegmentationLE,
    refinements,
    symbolsFromSegments,
)
import nemere.visualization.simplePrint as sP


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate segments of messages using the NEMESYS method and print/visualize inferred segments.')
    parser.add_argument('pcapfilename', help='Filename of the PCAP to load.')
    parser.add_argument('-i', '--interactive', help='Open IPython prompt after finishing the analysis.',
                        action="store_true")
    parser.add_argument('-s', '--sigma', type=float, help='Sigma for noise reduction (gauss filter), default: trace-specific or 0.6.')
    parser.add_argument('-l', '--layer', type=int, default=TOP_LAYER,
                        help='Protocol layer to consider. Default is the topmost payload.')
    parser.add_argument('-e', '--littleendian', help='Toggle presumed endianness to little.',
                        action="store_true")
    args = parser.parse_args()

    filechecker = StartupFilecheck(args.pcapfilename)

    if not args.sigma:
        sigma = sigmapertrace.get(filechecker.pcapbasename, 0.6)
    else:
        sigma = args.sigma

    print("Load messages...")
    specimens = SpecimenLoader(args.pcapfilename, args.layer)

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
    refinedSymbols = symbolsFromSegments(refinedPerMsg)  # type: List[Symbol]

    # output visualization of at most 100 messages on terminal and all into file
    segprint = sP.SegmentPrinter(refinedPerMsg)
    segprint.toConsole(islice(specimens.messagePool.keys(), 100))
    segprint.toTikzFile(islice((msg for msg in specimens.messagePool.keys() if len(msg.data) < 200), 100))

    if args.interactive:
        print("\nAccess inferred symbols via variables: symbols, refinedSymbols")
        print("Access inferred message segments via variables: segmentsPerMsg, refinedPerMsg\n")
        IPython.embed()
