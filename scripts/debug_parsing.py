# see notebooks/dissection_parsing.ipynb

import logging
import argparse
import sys
# logging.basicConfig(level=logging.DEBUG)
logging.getLogger(__name__).debug(f"Log level: {logging.getLevelName(logging.getLogger(__name__).getEffectiveLevel())}")

from typing import List, Tuple
from tqdm import tqdm
from tabulate import tabulate

from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import ImportException, RAW_LAYER, LINK_LAYER, NETWORK_LAYER, TRANSPORT_LAYER, TOP_LAYER
from nemere.validation.dissectedMessage import DissectedMessage
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.visualization.bcolors import OKGREEN, ENDC

import os
if os.path.basename(os.path.abspath(os.curdir)) == "scripts":
    os.chdir('..')

# pcapfilename = "data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap"
# pcapfilename = "data/set-2025/smb_smbtorture_filtered_maxdiff-valcom-1000.pcap"
# pcapfilename = "data/set-2025/smb_maccdc2012_filtered.pcap"

pcapsets = {
    "data/maxdiff-fromOrig/": [
        "binaryprotocols_maxdiff-fromOrig-500.pcap",
        "dhcp_SMIA2011101X-filtered_maxdiff-100.pcap",
        "dhcp_SMIA2011101X-filtered_maxdiff-1000.pcap",
        "dns_ictf2010-new_maxdiff-100.pcap",
        "dns_ictf2010-new_maxdiff-1000.pcap",
        "nbns_SMIA20111010-one_maxdiff-100.pcap",
        "nbns_SMIA20111010-one_maxdiff-1000.pcap",
        "ntp_SMIA-20111010_maxdiff-100.pcap",
        "ntp_SMIA-20111010_maxdiff-1000.pcap",
        "smb_SMIA20111010-one-rigid1_maxdiff-100.pcap",
        "smb_SMIA20111010-one-rigid1_maxdiff-1000.pcap",
    ],
    "data/raw-pcaps/": [  # only NETWORK_LAYER!
        'binaryprotocols_merged_500.pcap',
        'binaryprotocols_merged_5000.pcap',
        'random-100-continuous.pcap',
        'random-100-fields.pcap',
        'random-9999-continuous.pcap',
        'random-9999-fields.pcap'
    ],
    "data/set-2025/": [
        "dhcp_digitalcorpora-m57-patents_filtered_maxdiff-valcom-100.pcapng",
        "dhcp_digitalcorpora-m57-patents_filtered_maxdiff-valcom-1000.pcapng",
        "dhcp_wrccdc-inv5.2025_filtered_maxdiff-valcom-100.pcapng",
        "dhcp_wrccdc-inv5.2025_filtered_maxdiff-valcom-1000.pcapng",
        "dns_SMIA20111011_maxdiff-valcom-100.pcap",
        "dns_SMIA20111011_maxdiff-valcom-1000.pcap",
        "dns_digitalcorpora-m57-patents_maxdiff-valcom-100.pcap",
        "dns_digitalcorpora-m57-patents_maxdiff-valcom-1000.pcap",
        "ntp_digitalcorpora-m57-patents_maxdiff-valcom-100.pcap",
        "ntp_digitalcorpora-m57-patents_maxdiff-valcom-1000.pcap",
        "ntp_maccdc2012_filtered_1_maxdiff-valcom-100.pcapng",
        "ntp_maccdc2012_filtered_1_maxdiff-valcom-1000.pcapng",
        "smb_maccdc2012_filtered_maxdiff-valcom-100.pcap",
        "smb_maccdc2012_filtered_maxdiff-valcom-1000.pcap",
        "smb_smbtorture_filtered_maxdiff-valcom-100.pcap",
        "smb_smbtorture_filtered_maxdiff-valcom-1000.pcap",
    ]
}

def main():
    parser = argparse.ArgumentParser(description="Debug PCAP parsing.")
    parser.add_argument("--folder", type=str, help="Folder to process (from pcapsets)")
    parser.add_argument("--file", type=str, help="Specific pcap file to process (path relative to project root)")
    args = parser.parse_args()

    filenames_to_process: List[Tuple[str, str]]

    if args.file:
        filenames_to_process = [(os.path.dirname(args.file) + "/", [os.path.basename(args.file)])]
    elif args.folder:
        if args.folder not in pcapsets:
            print(f"Folder {args.folder} not found in pcapsets.")
            sys.exit(1)
        filenames_to_process = [(args.folder, pcapsets[args.folder])]
    else:
        # Default behavior
        datafolder = "data/maxdiff-fromOrig/"
        # datafolder = "data/raw-pcaps/"
        # datafolder = "data/set-2025/"
        filenames_to_process = [(datafolder, pcapsets[datafolder])]

    # configure
    # targetlayer = RAW_LAYER
    # targetlayer = LINK_LAYER
    # targetlayer = NETWORK_LAYER
    # targetlayer = TRANSPORT_LAYER
    targetlayer = TOP_LAYER

    for datafolder, filenames in filenames_to_process:
        print(f"Available PCAPs: {len(filenames)}")
        for filename in filenames:
            # pcapfilename = datafolder + filenames[9]
            pcapfilename = os.path.join(datafolder, filename)
            print("\n", "="*(len(pcapfilename)+23), "\nStarting PCAP parsing: ", pcapfilename, sep="")

            try:
                specimens = SpecimenLoader(pcapfilename, targetlayer)
            except ImportException as e:
                print(e)
                print("Skipping PCAP file:", pcapfilename)
                continue
            pkt = list(specimens.message_pool.values())
            print(f"PCAP {pcapfilename} imported.")

            dissectionHandler = DissectionHandler(specimens, interactive=False)
            print(f"Dissection ran in {dissectionHandler.dissection_runtime:3.2f} seconds.")
            dissectedMessages = dissectionHandler.create_dissected_messages()
            print(f'\nLoaded PCAP in: {OKGREEN}specimens{ENDC}, messages in: {OKGREEN}pkt{ENDC}')
            print(f'Parsed messages in: {OKGREEN}dissectedMessages{ENDC}\n')

            print("Example message fields (from first five frames):")
            print(tabulate([dm.get_field_names() for dm in dissectedMessages[:5]]))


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
                if targetlayer > 1:  # makes only sense if we have some information from any dissector, which raw does not
                    _ = parsed.messagetype
            if messagesWithUnknownTypes:
                DissectedMessage.print_known_types()
                print()
                uniqueUnknownTypes = {field.name: field.raw for message in messagesWithUnknownTypes for field in message.get_unknown_type_fields()}
                for name, raw in uniqueUnknownTypes.items():
                    print(f"TYPELOOKUP['{name:s}'] = '???'  # has value: {raw:s}")

if __name__ == "__main__":
    main()
