"""
Parse a PCAP file and print its dissection.
This script primarily is intended to check whether the dissection of a specific PCAP works and all fields can be
interpreted correctly to create a baseline to compare inferences to.
"""

from argparse import ArgumentParser
from os.path import isfile
from sys import exit
from tabulate import tabulate

import IPython

from nemere.core.loader import SpecimenLoader
from nemere.validation.dissectedMessage import DissectedMessage
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.visualization.bcolors import OKGREEN, ENDC, WARNING

# logging.basicConfig(level=logging.DEBUG)
# logging.getLogger().setLevel(logging.DEBUG)


if __name__ == '__main__':
    parser = ArgumentParser(
        description='Dissect PCAP with tshark and parse to python.')
    parser.add_argument('pcapfilename', help='pcapfilename')
    parser.add_argument('-l', '--targetlayer', type=int)
    args = parser.parse_args()

    if not isfile(args.pcapfilename):
        print('File not found: ' + args.pcapfilename)
        exit(1)

    if args.targetlayer:
        specimens = SpecimenLoader(args.pcapfilename, args.targetlayer)
    else:
        specimens = SpecimenLoader(args.pcapfilename)
    print('Loaded PCAP file:', specimens.pcapFileName)
    pkt = list(specimens.messagePool.values())

    dissectionHandler = DissectionHandler(specimens)
    print(f"Dissection ran in {dissectionHandler.dissectionRuntime:3.2f} seconds.")
    dissectedMessages = dissectionHandler.createDissectedMessages()
    print(f'\nLoaded PCAP in: {OKGREEN}specimens{ENDC}, messages in: {OKGREEN}pkt{ENDC}')
    print(f'Parsed messages in: {OKGREEN}dissectedMessages{ENDC}\n')

    # Validate that everything checks out
    for idx, parsed in enumerate(dissectedMessages):
        parsed: DissectedMessage
        parsed.getFieldNames()
        parsed.getFieldSequence()
        try:
            parsed.getTypeSequence()
        except NotImplementedError as nie:
            print(nie)
            parsed.printUnknownTypes()
            print()
        _ = parsed.messagetype

    # with warnings.catch_warnings(record=True):
    IPython.embed()

