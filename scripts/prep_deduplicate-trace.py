#!/usr/bin/env python3
"""
Limit the number of messages in a trace to a fixed value of unique packets (PACKET_LIMIT).
This way, generates comparable traces as evaluation input.
"""

import warnings
from cryptography.utils import CryptographyDeprecationWarning
warnings.filterwarnings("ignore", category=CryptographyDeprecationWarning)

import argparse
import logging
from os.path import exists, isfile, splitext
from typing import List, Tuple

logging.getLogger("scapy.runtime").setLevel(logging.ERROR)
from scapy.utils import RawPcapWriter

from nemere.core.message import RawMessage
from nemere.core.pcap_importer import (
    PCAPImporter,
    RAW_LAYER,
    LINK_LAYER,
    NETWORK_LAYER,
    TRANSPORT_LAYER,
    TOP_LAYER,
)

PACKET_LIMIT = 1000


class Deduplicate(object):
    """Class to detect identical payloads and de-duplicate traces in this regard."""

    def __init__(self, targetlayer: int, packetlimit: int, ignore_unsupported: bool = True):
        """
        Setup the de-duplicator.

        :param targetlayer: OSI Layer of interest to have unique content.
        :param packetlimit: The number of messages to limit the output trace to.
        :param ignore_unsupported: Gracefully skip packets that do not reach the target layer.
        """
        self.TARGETLAYER = targetlayer
        self.PACKET_LIMIT = packetlimit
        self.ignore_unsupported = ignore_unsupported

    def deduplicate(self, pcap_path: str) -> Tuple[List[RawMessage], int]:
        """
        Ingest the PCAP using PCAPImporter and extract unique packets based on the target layer payload.

        :param pcap_path: Path to input PCAP.
        :return: Tuple of (unique_raw_messages, linktype).
        """
        layer_messages, raw_messages, linktype = PCAPImporter.readMessagesAndRaw(
            filePath=pcap_path,
            importLayer=self.TARGETLAYER,
            ignore_unsupported=self.ignore_unsupported,
        )

        unique_raw_messages: List[RawMessage] = []
        seen_payloads = set()

        for layer_msg, raw_msg in zip(layer_messages, raw_messages):
            payload = bytes(layer_msg.data)
            if not payload:
                continue

            if payload not in seen_payloads:
                seen_payloads.add(payload)
                unique_raw_messages.append(raw_msg)
                if len(unique_raw_messages) >= self.PACKET_LIMIT:
                    break

        return unique_raw_messages, linktype


def main(filename: str, outputfile: str, targetlayer: int, packetlimit: int, ignore_unsupported: bool = True):
    dedup = Deduplicate(targetlayer, packetlimit, ignore_unsupported=ignore_unsupported)
    unique_messages, linktype = dedup.deduplicate(filename)

    if not unique_messages:
        print("No matching packets found to write.")
        return

    with RawPcapWriter(outputfile, linktype=linktype) as writer:
        writer.write_header(unique_messages[0].data)
        for msg in unique_messages:
            s = int(msg.date)
            u = int(round((msg.date - s) * 1_000_000))
            writer.write_packet(msg.data, sec=s, usec=u)

    layer_desc = {
        RAW_LAYER: "L1 (Raw Frame)",
        LINK_LAYER: "L2 (Link Payload)",
        NETWORK_LAYER: "L3 (Network Payload)",
        TRANSPORT_LAYER: "L4 (Transport / App Payload)",
        TOP_LAYER: "Top Layer Payload",
    }.get(targetlayer, f"Layer {targetlayer}")

    print(f"Deduplication of {layer_desc} ({len(unique_messages)} packets) written to {outputfile}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Limit number of packets in pcap outfile to fixed number of unique packets.'
    )
    parser.add_argument('pcapfilename', help='Path to input PCAP file')
    parser.add_argument(
        '-l', '--layer', type=int, default=TRANSPORT_LAYER,
        help='OSI layer to consider for deduplication. '
             '1: Raw Frame (L1), '
             '2: Link Payload (L2), '
             '3: Network Payload (L3), '
             '4: Transport / Application Payload (L4, default), '
             '-1: Top Layer.'
    )
    parser.add_argument(
        '-p', '--packetcount', type=int, default=PACKET_LIMIT,
        help=f'Packet count limit (default: {PACKET_LIMIT})'
    )
    parser.add_argument(
        '--strict', default=False, action='store_true',
        help='Fail if capture contains packets lacking the requested layer (default: False, skip gracefully).'
    )
    args = parser.parse_args()

    FILENAME = args.pcapfilename
    PACKET_LIMIT = args.packetcount

    if not isfile(FILENAME):
        print(f'File not found: {FILENAME}')
        exit(1)

    infile, ext = splitext(FILENAME)
    outfile = f"{infile}_deduped-{PACKET_LIMIT}{ext}"
    if exists(outfile):
        print(f'Output file exists: {outfile}')
        exit(1)

    main(FILENAME, outfile, args.layer, PACKET_LIMIT, ignore_unsupported=not args.strict)
