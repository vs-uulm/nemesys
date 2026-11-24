"""
Parse PCAP, print some statistics and infos about it, and open an IPython shell.
"""
from itertools import chain
from typing import List, Sequence

import IPython, numpy
from argparse import ArgumentParser
from os.path import isfile, basename
from tabulate import tabulate

from nemere.core.loader import SpecimenLoader


def count_byte_frequency():
    from collections import Counter
    from itertools import chain

    bytefreq = Counter(chain.from_iterable(msg.data for msg in specimens.message_pool.keys()))
    return bytefreq.most_common()


def mean_byte_diff(messages: Sequence) -> List[List[float]]:
    return [[numpy.diff(list(msg.data)).mean()] for msg in messages]


if __name__ == '__main__':
    parser = ArgumentParser(
        description='arse PCAP, print some statistics and infos about it and open a IPython shell.')
    parser.add_argument('pcapfilename', help='pcapfilename')
    parser.add_argument('-l', '--targetlayer', type=int)
    parser.add_argument('-i', '--interactive', help='Open IPython prompt after output of the PCAP infos.',
                        action="store_true")
    args = parser.parse_args()
    if not isfile(args.pcapfilename):
        print('File not found: ' + args.pcapfilename)
        exit(1)
    if args.targetlayer:
        specimens = SpecimenLoader(args.pcapfilename, args.targetlayer)
    else:
        specimens = SpecimenLoader(args.pcapfilename)
    # pkt = list(specimens.messagePool.keys())

    print("Filename:", basename(args.pcapfilename))
    print("PCAP base layer is:", specimens.get_base_layer_of_pcap())
    print(f"Number of messages: {len(specimens.message_pool):,}")
    print("Longest message without its encapsulation:", specimens.maximum_message_length)
    print(f"Sum of message payload: {specimens.cumulated_message_length:,} bytes")
    print("Most frequent byte values:")
    print(tabulate(
        ((hex(b), o) for b, o in count_byte_frequency()[:10])
        , headers=["byte value", "occurrences"]))
    print("Mean difference between bytes per message: "
          f"{numpy.mean(list(chain.from_iterable(mean_byte_diff(specimens.message_pool.keys())))):.3f}")
    # print(tabulate(meanByteDiff(specimens.messagePool.keys())))
    print()

    if args.interactive:
        print('Loaded PCAP in: specimens')
        # start python shell
        IPython.embed()

