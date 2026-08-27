"""
PCAP and Capture File ingestion module for nemere.

Replaces legacy Netzob PCAP import routines using Scapy.
"""

from pathlib import Path
from typing import Optional, Union

from scapy.all import IP, TCP, UDP, PcapReader, rdpcap

from nemere.core.message import Message


class PcapLoader:
    """Utility class to read PCAP/PCAPNG files into Message objects."""

    @staticmethod
    def load_pcap(
        filepath: Union[str, Path],
        payload_only: bool = True,
        max_packets: Optional[int] = None,
    ) -> list[Message]:
        """
        Load packets from a PCAP/PCAPNG file and convert them to Message instances.

        :param filepath: Path to the .pcap or .pcapng file.
        :param payload_only: If True, extracts payload starting from transport layer
                             (TCP/UDP) or IP layer. If False, retains full L2/L3 frame bytes.
        :param max_packets: Optional limit on the number of packets to read.
        :return: List of loaded Message instances.
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Capture file not found: {path}")

        messages: list[Message] = []

        # PcapReader yields packets iteratively (memory efficient for large files)
        with PcapReader(str(path)) as pcap_reader:
            for i, pkt in enumerate(pcap_reader):
                if max_packets is not None and i >= max_packets:
                    break

                # Extract metadata
                timestamp = float(pkt.time)
                src: Optional[str] = None
                dst: Optional[str] = None

                if IP in pkt:
                    src = pkt[IP].src
                    dst = pkt[IP].dst

                # Extract payload bytes
                if payload_only:
                    if TCP in pkt:
                        raw_data = bytes(pkt[TCP].payload)
                    elif UDP in pkt:
                        raw_data = bytes(pkt[UDP].payload)
                    elif IP in pkt:
                        raw_data = bytes(pkt[IP].payload)
                    else:
                        raw_data = bytes(pkt.payload)
                else:
                    raw_data = bytes(pkt)

                # Skip empty payloads if payload_only is enabled
                if payload_only and not raw_data:
                    continue

                messages.append(
                    Message(
                        data=raw_data,
                        timestamp=timestamp,
                        source=src,
                        destination=dst,
                    )
                )

        return messages