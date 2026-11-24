"""
Parse a PCAP file and print its dissection.
This script primarily is intended to check whether the dissection of a specific PCAP works and all fields can be
interpreted correctly to create a baseline to compare inferences to.
"""
import time
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import zip_longest
from os.path import isfile
from sys import exit
from typing import Optional, Dict

from tabulate import tabulate
import IPython

from nemere.core.loader import SpecimenLoader
from nemere.validation.dissectedMessage import DissectedMessage
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.validation.legacy.messageParser import DirectParsedMessage
from nemere.visualization.bcolors import OKGREEN, ENDC
from nemere.core.message import RawMessage


# logging.basicConfig(level=logging.DEBUG)
# logging.getLogger().setLevel(logging.DEBUG)

@dataclass
class MessagePair:
    oldparsed: Optional[DirectParsedMessage]
    newparsed: Optional[DissectedMessage]


def print_all_mismatches(mismatchesToPrint: Dict[RawMessage, MessagePair]):
    for mismatch in mismatchesToPrint.values():
        print(f"\nFrame of {mismatch.newparsed.protocolname}, number: {mismatch.newparsed.frame.number}")
        print(tabulate(
            [(oldfield, newfield) for oldfield, newfield
             in zip_longest(mismatch.oldparsed.get_field_names(), mismatch.newparsed.get_field_names())
             if oldfield != newfield],
            headers=["Legacy parser", "Hierarchical parser"]) + "\n")
    print()


if __name__ == '__main__':
    parser = ArgumentParser(
        description='Dissect PCAP with tshark and parse to python.')
    parser.add_argument('pcapfilename', help='pcapfilename')
    parser.add_argument('-l', '--targetlayer', type=int,
                        help="Default is the topmost layer of the dissection.")
    args = parser.parse_args()

    if not isfile(args.pcapfilename):
        print('File not found: ' + args.pcapfilename)
        exit(1)

    if args.targetlayer:
        specimens = SpecimenLoader(args.pcapfilename, args.targetlayer)
    else:
        specimens = SpecimenLoader(args.pcapfilename)
    print('Loaded PCAP file:', specimens.pcap_file_name)
    pkt = list(specimens.message_pool.values())

    # new parser
    dissectionHandler = DissectionHandler(specimens)
    print(f"Dissection ran in {dissectionHandler.dissection_runtime:3.2f} seconds.")
    dissectedMessages = dissectionHandler.create_dissected_messages()

    # old parser
    st = time.time()
    pms = DirectParsedMessage.parse_oneshot(specimens)
    pms = list(pms.values())
    print("Dissection ran in {:3.2f} seconds.".format(time.time() - st))

    mismatches = {}
    for oldparsed, newparsed in zip(pms, dissectedMessages):
        oldparsed: DirectParsedMessage
        newparsed: DissectedMessage
        if not oldparsed.get_field_names() == newparsed.get_field_names():
            print(f"Field Names for frame {newparsed.frame.number} inconsistent")
            mismatches[newparsed.message] = MessagePair(oldparsed, newparsed)
        if not oldparsed.get_field_sequence() == newparsed.get_field_sequence():
            print(f"Field Sequence for frame {newparsed.frame.number} inconsistent")
        if not oldparsed.get_type_sequence() == newparsed.get_type_sequence():
            print(f"Type Sequence for frame {newparsed.frame.number} inconsistent")
        if not oldparsed.messagetype == newparsed.messagetype:
            print(f"Message type for frame {newparsed.frame.number} inconsistent")

    print(f'\nLoaded PCAP in: {OKGREEN}specimens{ENDC}, messages in: {OKGREEN}pkt{ENDC}')
    print(f'Parsed messages in: {OKGREEN}dissectedMessages{ENDC} and {OKGREEN}pms{ENDC}\n')

    if len(mismatches) > 0:
        print("First Mismatch\n")
        firstMismatch = next(iter(mismatches.values()))
        print(tabulate(
            list(zip_longest(firstMismatch.oldparsed.get_field_names(), firstMismatch.newparsed.get_field_names())),
            headers=["Legacy parser", "Hierarchical parser"]) + "\n")

    print(f'Print diff of all messages with: {OKGREEN}printAllMismatches(mismatches){ENDC}\n')

    #with warnings.catch_warnings(record=True):
    IPython.embed()

