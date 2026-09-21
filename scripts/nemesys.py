"""
Reference implementation for calling NEMESYS: NEtwork MEssage Syntax analysYS with an unknown protocol.
Usenix WOOT 2018.

Infer messages from PCAPs by the NEMESYS approach (BCDG-segmentation)
and write inference result to the terminal. Finally drop to an IPython console
and expose API to interact with the result.
"""

import time
from itertools import islice
from typing import List

import IPython

from nemere.core.cli import build_argument_parser, bootstrap_runner
from nemere.core.symbol import Symbol
from nemere.inference.segmentHandler import (
    bcDeltaGaussMessageSegmentation,
    bcDeltaGaussMessageSegmentationLE,
    refinements,
    symbolsFromSegments,
)
import nemere.visualization.simplePrint as sP


if __name__ == '__main__':
    parser = build_argument_parser(
        description='Generate segments of messages using the NEMESYS method and print/visualize inferred segments.',
        pcap=True,
        interactive=True,
        sigma=True,
        layer=True,
        endian=True,
    )
    args = parser.parse_args()

    ctx = bootstrap_runner(args, sigma_default=0.6, load_specimens=True)
    filechecker = ctx.filechecker
    sigma = ctx.sigma
    specimens = ctx.specimens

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
    refinedPerMsg = refinements(segmentsPerMsg)
    runtimeRefinement = time.time() - startsegmentation

    print('Segmented and refined in {:.3f}s'.format(runtimeRefinement))

    symbols = symbolsFromSegments(segmentsPerMsg)
    refinedSymbols = symbolsFromSegments(refinedPerMsg)  # type: List[Symbol]

    # output visualization of at most 100 messages on terminal and all into file
    segprint = sP.SegmentPrinter(refinedPerMsg)
    segprint.toConsole(islice(specimens.messagePool.keys(), 100))
    segprint.toTikzFile(islice((msg for msg in specimens.messagePool.keys() if len(msg.data) < 200), 100))

    filechecker.writeReportMetadata()

    if args.interactive:
        print("\nAccess inferred symbols via variables: symbols, refinedSymbols")
        print("Access inferred message segments via variables: segmentsPerMsg, refinedPerMsg\n")
        IPython.embed()
