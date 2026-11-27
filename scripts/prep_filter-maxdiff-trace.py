"""
Filter a PCAP for the subset of packets that have the maximum difference to all other messages.
For the maximum difference, multiple approaches are conceivable. Here we implement three for comparison and apply
the metric of the average least common segment values per message.
"""

# import the module to ignore scapy's warning
import nemere

import argparse, bisect, csv, IPython, numpy, os, time
import scapy.all as sy
from dataclasses import dataclass
from os.path import isfile, splitext, exists, join
from itertools import chain
from collections import Counter, OrderedDict
from typing import List
from tabulate import tabulate

from nemere.core.message import AbstractMessage
from nemere.core.loader import SpecimenLoader, BaseLoader
from nemere.core import reportFolder
from nemere.core.evaluationHelpers import write_run_metadata

from nemere.validation.dissectorMatcher import MessageComparator
from nemere.validation import DissectionInvalidError
from nemere.inference.segments import MessageSegment
from nemere.inference.analyzers import Value
from nemere.inference.formatRefinement import InvalidSegmentSequenceError
from nemere.inference.segmentHandler import bc_delta_gauss_message_segmentation, base_refinements
from nemere.inference.templates import DelegatingDC, Template



PACKET_LIMIT = 100
sigma = 1.2


@dataclass
class MessageValueCommonality:
    commonality : float
    message : AbstractMessage

    def __typecheck(self, other):
        if not isinstance(other, type(self)):
            raise TypeError("Non-comparable objects.")

    def __lt__(self, other):
        self.__typecheck(other)
        return self.commonality < other.commonality

    def __le__(self, other):
        self.__typecheck(other)
        return self.commonality <= other.commonality

    def __ge__(self, other):
        self.__typecheck(other)
        return self.commonality >= other.commonality

    def __gt__(self, other):
        self.__typecheck(other)
        return self.commonality > other.commonality


# noinspection PyShadowingNames
def canberra_dissim_filter(specimens: BaseLoader, packetcount: int):
    """
    Interpret each message as one segment, calculate their Canberra dissimilarity and filter for the largest mean
    dissimilarities in the resulting DC matrix.

    The result mostly looks alright at first glance, but is heavily computation intense.
    """
    oneSegPerMsg = [MessageSegment(Value(msg), 0, len(msg.data)) for msg in specimens.message_pool.keys()]
    dc = DelegatingDC(oneSegPerMsg)
    # get packetcount largest mean dissimilarities from matrix -> msg-indices.
    preFilteredMsgs = [msg for msg, meanDiss in
        sorted(((msg, meanDiss) for msg, meanDiss in zip(dc.segments, dc.distance_matrix.mean(axis=0))),
               key=lambda x: x[1])[-packetcount:]]
    # replace all templates by one of their base segments. The other messages are duplicates and should be removed.
    filteredMsgs = [msg.base_segments[0] if isinstance(msg, Template) else msg for msg in preFilteredMsgs]
    return filteredMsgs

# noinspection PyShadowingNames
def cosine_commonality_filter(refinedPerMsg: List[List[MessageSegment]], packetcount: int):
    """
    unfinished filter, originally intended to validate simpler filters.

    Calculates the similarity of messages by the cosine similarity from the segment commonalities used as feature
    vectors and filters the most dissimilar messages.

    Is comparably computation intense and, from the looks of it, seems to give a skewed result.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    # all the non-zero-only segment
    valCounter = Counter(s.bytes for s in chain.from_iterable(refinedPerMsg) if set(s.bytes) != {0})
    # mapping from segment values to an index for it and its global count
    valIdx = {val: (idx,cnt) for idx,(val,cnt) in enumerate(valCounter.most_common())}

    # represent global counts of values in a feature matrix
    vectors = numpy.zeros((len(refinedPerMsg), len(valCounter)))
    for mid, msg in enumerate(refinedPerMsg):
        if len(msg) < 1:
            raise InvalidSegmentSequenceError(
                "Encountered empty segment partition in refined messages."
            )
        for seg in msg:
            if seg.bytes in valIdx:
                sid, cnt = valIdx[seg.bytes]
                vectors[mid, sid] = cnt

    cosim = cosine_similarity(vectors)

    # get packetcount lowest mean cosine similarities from matrix -> msg-indices.
    filteredMsgs = [MessageValueCommonality(meanDiss, msg) for msg, meanDiss in
        sorted(((msgSegs[0].message, meanSimi) for msgSegs, meanSimi in zip(refinedPerMsg, cosim.mean(axis=0))),
               key=lambda x: x[1])[-packetcount:]]

    return filteredMsgs

# noinspection PyShadowingNames
def value_commonality_filter(refinedPerMsg: List[List[MessageSegment]], packetcount: int):
    """
    Filter for the messages with the least common segments on average. The average is calculated by the median since it
    is sensitive to the extremes of singular segment values.
    """
    print("Count Segment values...")
    segments = chain.from_iterable(refinedPerMsg)
    valCounter = Counter(s.bytes for s in segments)

    # # number of messages supporting the 100 most common segment values
    # msgCounter = dict()
    # for b, c in valCounter.most_common(100):
#     for msg in refinedPerMsg:
    #         if b in (r.bytes for r in msg):
    #             if b not in msgCounter:
    #                 msgCounter[b] = 0
    #             msgCounter[b] += 1

    # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    # sorted mean commonality of each messages' segments
    print("Determine messages' commonalities...")
    valueCommonalityPerMsg = list()  # type: List[MessageValueCommonality]
    for msg in refinedPerMsg:
        if len(msg) < 1:
            raise InvalidSegmentSequenceError(
                "Encountered empty segment partition in refined messages."
            )
        valCom = float(numpy.median([valCounter[seg.bytes] for seg in msg]))
        mvc = MessageValueCommonality(valCom, msg[0].message)
        bisect.insort(valueCommonalityPerMsg, mvc)

    # Deduplicate
    uniqueMsgs = OrderedDict()
    for valCom in valueCommonalityPerMsg:
        if valCom.message.data in uniqueMsgs:
            continue  # skip the existing packet
        uniqueMsgs[valCom.message.data] = valCom

    # the selected messages of most "uncommon messages"
    filteredMsgs = list(uniqueMsgs.values())[:packetcount]
    return filteredMsgs



filterOptions = ["candis", "coscom", "valcom"]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=
                                     'Filter a PCAP for the subset of packets that have the maximum difference to all '
                                     'and write these packets to a new file with name: '
                                     '[pcapfilename]_maxdiff-[packetcount].pcap')
    parser.add_argument('pcapfilename', help='pcapfilename')
    parser.add_argument('-l', '--layer', type=int, default=4,
                        help='Protocol layer to consider (OSI layer, e.g. 4 for application/transport payload).')
    parser.add_argument('-f', '--filter', choices=filterOptions, default=filterOptions[-1],
                        help="Filter to apply for optimizing the trace.")
    parser.add_argument('-p', '--packetcount', nargs='?', type= int,
                        help='packet count (default: {:d})'.format(PACKET_LIMIT), default=PACKET_LIMIT)
    parser.add_argument('-r', '--no-groundtruth', '--no-ground-truth', dest='no_groundtruth',
                        action='store_true',
                        help='Do not parse ground truth dissection from tshark dissector (skip verification/statistics).')
    parser.add_argument('-i', '--interactive', help='Show interactive plot instead of writing output to file and '
                                                    'open ipython prompt after finishing the analysis.',
                        action="store_true")
    args = parser.parse_args()

    pcapfilename = args.pcapfilename
    packetcount = args.packetcount

    if not isfile(pcapfilename):
        print('File not found: ' + pcapfilename)
        exit(1)

    infile,ext = splitext(pcapfilename)
    outfile = infile + "_maxdiff-" + args.filter + "-{:d}".format(packetcount) + ext
    if exists(outfile):
        print('Output file exists: ' + outfile)
        exit(1)

    print("Loading", pcapfilename)
    # get segments from messages and their common values
    specimens = SpecimenLoader(pcapfilename, args.layer)
    if args.filter in filterOptions[1:]:  # only the second two filters need segments.
        segmentsPerMsg = bc_delta_gauss_message_segmentation(specimens, sigma)
        refinedPerMsg = base_refinements(segmentsPerMsg)

    print("Filter messages by", end=" ")
    filterduration = time.time()
    if args.filter == filterOptions[0]:
        print("Canberra Dissimilarity...")
        filteredMsgs = canberra_dissim_filter(specimens, packetcount)
    elif args.filter == filterOptions[1]:
        print("Cosine Commonality...")
        filteredMsgs = cosine_commonality_filter(refinedPerMsg, packetcount)
    elif args.filter == filterOptions[2]:
        print("Value Commonality...")
        filteredMsgs = value_commonality_filter(refinedPerMsg, packetcount)
    else:
        raise RuntimeError(f"Unknown filter {args.filter} selected.")
    filterduration = time.time() - filterduration
    print(f"Filtered in {filterduration:.2f} s")
    filteredSpecimens = BaseLoader(  # also used for resolving messages from l4 to raw
        (fm.message for fm in filteredMsgs), (specimens.message_pool[fm.message] for fm in filteredMsgs),
        baselayer=specimens.get_base_layer_of_pcap()
    )

    #
    # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    # Statistics about selected message types
    if not args.no_groundtruth:
        try:
            print("Get groundtruth from tshark...")
            comparator = MessageComparator(specimens, args.layer)

            print("\nMessage types found in trace vs. filter result:")
            originalMsgtypes = Counter(
                (pm.protocolname, pm.messagetype) for pm in [pm for pm in comparator.parsed_messages.values()])
            filteredMsgtypes = Counter(
                (comparator.parsed_messages[fm].protocolname, comparator.parsed_messages[fm].messagetype)
                for fm in filteredSpecimens.message_pool.values())
            stats = [(*pm,c,filteredMsgtypes[pm]) for pm,c in originalMsgtypes.most_common()]
            headers = ["Protocol", "Message Type", "Original Count", "Filtered Count"]
            # write print and write statistic into csv
            print(tabulate(stats, headers=headers) + "\n")
            # outbase, ext = splitext(outfile)
            os.makedirs(reportFolder, exist_ok=True)
            csvfile = join(reportFolder, "prep_filter-maxdiff_" + args.filter + ".csv")
            writeHead = True
            if exists(csvfile):
                print('CSV file exists: ' + csvfile, "\nAppending data.")
                writeHead = False
            with open(csvfile, "a") as cf:
                cw = csv.writer(cf)
                if writeHead:
                    cw.writerow(headers)
                cw.writerows(stats)
            write_run_metadata(reportFolder, args.pcapfilename, scriptRuntime=filterduration, append=True)
        except (NotImplementedError, DissectionInvalidError) as e:
            print("Groundtruth not available for unknown protocol, comparison aborted.\n"
                  "Original exception was: ", e)
    else:
        print("Ground truth statistics skipped (--no-groundtruth active).")
    # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    #
    # write back the packets
    linktype = specimens.get_base_layer_of_pcap()
    l2cls = sy.conf.l2types.get(linktype, sy.conf.raw_layer)
    sortedPackets = []
    for rawmsg in filteredSpecimens.message_pool.values():
        pkt = l2cls(rawmsg.data)
        pkt.time = rawmsg.date
        sortedPackets.append(pkt)
    print("Write filtered trace to", outfile)
    sy.wrpcap(outfile, sortedPackets, linktype=linktype)

    if args.interactive:
        IPython.embed()
