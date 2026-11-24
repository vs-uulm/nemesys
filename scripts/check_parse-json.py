"""
Parse a PCAP file and print its dissection.
This script primarily is intended to check whether the dissection of a specific PCAP works and all fields can be
interpreted correctly to create a baseline to compare inferences to.
"""

from argparse import ArgumentParser
from os.path import isfile
from sys import exit
from typing import List

from tqdm import tqdm

import IPython

from nemere.core.loader import SpecimenLoader
from nemere.validation.dissectedMessage import DissectedMessage
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.visualization.bcolors import OKGREEN, ENDC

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
    print('Loaded PCAP file:', specimens.pcap_file_name)
    pkt = list(specimens.message_pool.values())

    dissectionHandler = DissectionHandler(specimens, True)
    print(f"Dissection ran in {dissectionHandler.dissection_runtime:3.2f} seconds.")
    dissectedMessages = dissectionHandler.create_dissected_messages()
    print(f'\nLoaded PCAP in: {OKGREEN}specimens{ENDC}, messages in: {OKGREEN}pkt{ENDC}')
    print(f'Parsed messages in: {OKGREEN}dissectedMessages{ENDC}\n')

    # Validate that everything checks out
    messagesWithUnknownTypes: List[DissectedMessage] = []
    for idx, parsed in tqdm(enumerate(dissectedMessages), desc='Validate dissections', total=len(dissectedMessages)):
        parsed: DissectedMessage
        parsed.get_field_names()
        parsed.get_field_sequence()
        try:
            parsed.get_type_sequence()
        except NotImplementedError as nie:
            print(nie)
            messagesWithUnknownTypes.append(parsed)
        # Also check that a message type is defined (raises an Exception if not)
        _ = parsed.messagetype
    if messagesWithUnknownTypes:
        DissectedMessage.print_known_types()
        print()
        for message in messagesWithUnknownTypes:
            print(f"# In frame number {message.frame.number}:")
            message.print_unknown_types()
        print("Add these definitions to the corresponding subclass of ParsingConstants.")

    # with warnings.catch_warnings(record=True):
    IPython.embed()

