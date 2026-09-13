"""
PCAP Importer Module {importer|packetReader} Integration.

Provides PCAP capture ingestion and translation to nemere Message structures,
replacing deprecated Netzob PCAP parsing capabilities.
"""

from pathlib import Path
from typing import List, Tuple, Union, Optional
from scapy.utils import PcapReader
from scapy.layers.l2 import Ether, Dot3
from scapy.layers.dot11 import Dot11, RadioTap
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6

from nemere.core import LINKTYPES
from nemere.core.message import (
    AbstractMessage,
    RawMessage,
    L2NetworkMessage,
    L3NetworkMessage,
    L4NetworkMessage,
)

RAW_LAYER = 1
LINK_LAYER = 2
NETWORK_LAYER = 3
TRANSPORT_LAYER = 4
TOP_LAYER = -1

# Mapping Scapy linktypes (DLT_*) to nemere LINKTYPES values
LINKTYPE_TRANSLATION = {
    1: LINKTYPES['ETHERNET'],       # DLT_EN10MB -> Ethernet
    105: LINKTYPES['IEEE802_11'],   # DLT_IEEE802_11 -> Wireless
    127: LINKTYPES['IEEE802_11'],   # DLT_IEEE802_11_RADIO -> Radiotap + Wireless
    101: LINKTYPES['RAW_IP'],       # DLT_RAW -> Raw IP
    12: LINKTYPES['RAW_IP'],        # DLT_RAW (alternative)
}


class ImportException(Exception):
    """Exception raised when PCAP import encounters an unsupported layer or invalid packet."""
    UNSUPPORTED_LINKTYPE = 1
    INVALID_LAYER2 = 2
    INVALID_LAYER3 = 3
    INVALID_LAYER4 = 4

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code


class Vector(list):
    """
    Compatibility wrapper matching legacy Netzob vector interface.
    Allows list of Messages to support slicing, indexed access, and .values().
    """
    def __init__(self, items=None):
        super().__init__(items or [])

    def values(self):
        """Compatibility method for dictionary-like / sequence iteration."""
        return self


class PCAPImporter:
    """
    Ingests PCAP / PCAPNG packet captures and parses them into nemere Message representations.
    """

    @staticmethod
    def readMessagesAndRaw(
        filePath: Union[str, Path],
        importLayer: int = TRANSPORT_LAYER,
        maxMessages: Optional[int] = None,
        bpfFilter: str = "",
        ignore_unsupported: bool = False,
    ) -> Tuple[List[AbstractMessage], List[RawMessage], int]:
        """
        Reads a PCAP file and returns layer-specific messages, raw L1 messages, and the base linktype
        in a single pass.

        :param filePath: Path to the .pcap or .pcapng file.
        :param importLayer: -1 (top layer), 1 (raw), 2 (L2), 3 (L3), or 4 (L4).
        :param maxMessages: Optional maximum number of packets to read.
        :param bpfFilter: Optional Berkeley Packet Filter string.
        :param ignore_unsupported: If True, gracefully skip packets lacking the requested layer.
                                   If False (default), raise ImportException on unsupported packets.
        :return: Tuple of (layerMessages, rawMessages, linktype)
        """
        path = Path(filePath)
        if not path.is_file():
            raise FileNotFoundError(f"Capture file not found: {path}")

        if importLayer not in (RAW_LAYER, LINK_LAYER, NETWORK_LAYER, TRANSPORT_LAYER, TOP_LAYER):
            raise ValueError(f"Unsupported importLayer: {importLayer}. Must be 1, 2, 3, or 4.")

        layer_messages: List[AbstractMessage] = []
        raw_messages: List[RawMessage] = []
        linktype = LINKTYPES['undecoded']

        with PcapReader(str(path)) as reader:
            raw_linktype = getattr(reader, 'linktype', None)
            if raw_linktype is not None:
                linktype = LINKTYPE_TRANSLATION.get(raw_linktype, raw_linktype)

            for i, pkt in enumerate(reader):
                if linktype == LINKTYPES['undecoded'] or linktype == -1:
                    if Ether in pkt or isinstance(pkt, Ether):
                        linktype = LINKTYPES['ETHERNET']
                    elif Dot11 in pkt or isinstance(pkt, Dot11) or RadioTap in pkt:
                        linktype = LINKTYPES['IEEE802_11']
                    elif (IP in pkt or IPv6 in pkt) and not (Ether in pkt or Dot11 in pkt):
                        linktype = LINKTYPES['RAW_IP']

                if maxMessages is not None and len(layer_messages) >= maxMessages:
                    break

                ts = float(pkt.time)
                stack_info: dict = {}

                # Capture Ethernet / L2 info
                if Ether in pkt:
                    stack_info["l2"] = {"src": pkt[Ether].src, "dst": pkt[Ether].dst, "type": pkt[Ether].type}
                elif Dot3 in pkt:
                    stack_info["l2"] = {"src": pkt[Dot3].src, "dst": pkt[Dot3].dst}
                elif Dot11 in pkt:
                    stack_info["l2"] = {"src": pkt[Dot11].addr1, "dst": pkt[Dot11].addr2, "type": pkt[Dot11].type}

                # Capture IP / L3 info
                src_ip, dst_ip = None, None
                if IP in pkt:
                    src_ip, dst_ip = pkt[IP].src, pkt[IP].dst
                    stack_info["l3"] = {"src": src_ip, "dst": dst_ip, "proto": pkt[IP].proto}
                elif IPv6 in pkt:
                    src_ip, dst_ip = pkt[IPv6].src, pkt[IPv6].dst
                    stack_info["l3"] = {"src": src_ip, "dst": dst_ip, "nh": pkt[IPv6].nh}

                # Capture L4 info
                src_port, dst_port = None, None
                if TCP in pkt:
                    src_port, dst_port = pkt[TCP].sport, pkt[TCP].dport
                    stack_info["l4"] = {"sport": src_port, "dport": dst_port, "proto": "TCP"}
                elif UDP in pkt:
                    src_port, dst_port = pkt[UDP].sport, pkt[UDP].dport
                    stack_info["l4"] = {"sport": src_port, "dport": dst_port, "proto": "UDP"}

                actual_layer = importLayer
                if actual_layer == TOP_LAYER:
                    if "l4" in stack_info:
                        actual_layer = TRANSPORT_LAYER
                    elif "l3" in stack_info:
                        actual_layer = NETWORK_LAYER
                    elif "l2" in stack_info:
                        actual_layer = LINK_LAYER
                    else:
                        actual_layer = RAW_LAYER

                raw_bytes = getattr(pkt, 'original', bytes(pkt))
                raw_msg = RawMessage(raw_bytes, date=ts)

                # Extract payload & create specific Message subclass
                if actual_layer == RAW_LAYER:
                    msg = raw_msg
                elif actual_layer == LINK_LAYER:
                    if Ether in pkt:
                        payload = bytes(pkt[Ether].payload)
                    elif Dot3 in pkt:
                        payload = bytes(pkt[Dot3].payload)
                    elif Dot11 in pkt:
                        payload = bytes(pkt[Dot11].payload)
                    else:
                        if ignore_unsupported:
                            continue
                        raise ImportException(
                            f"Unsupported layer 2 protocol in frame {i}: {pkt}. Must be Ether, Dot3, or Dot11.",
                            ImportException.INVALID_LAYER2
                        )
                    msg = L2NetworkMessage(
                        data=payload,
                        date=ts,
                        source=stack_info.get("l2", {}).get("src"),
                        destination=stack_info.get("l2", {}).get("dst"),
                        protocol_stack=stack_info,
                    )

                elif actual_layer == NETWORK_LAYER:
                    if IP in pkt:
                        payload = bytes(pkt[IP].payload)
                        if pkt[IP].len is not None:
                            ip_len = pkt[IP].len
                            ip_ihl = pkt[IP].ihl * 4 if pkt[IP].ihl is not None else 20
                            payload = payload[:max(0, ip_len - ip_ihl)]
                    elif IPv6 in pkt:
                        payload = bytes(pkt[IPv6].payload)
                        if pkt[IPv6].plen is not None:
                            payload = payload[:pkt[IPv6].plen]
                    else:
                        if ignore_unsupported:
                            continue
                        raise ImportException(
                            f"Unsupported layer 3 protocol in frame {i}: {pkt}. Must be IP or IPv6.",
                            ImportException.INVALID_LAYER3
                        )
                    msg = L3NetworkMessage(
                        data=payload,
                        date=ts,
                        source=src_ip,
                        destination=dst_ip,
                        protocol_stack=stack_info,
                    )

                elif actual_layer == TRANSPORT_LAYER:
                    if TCP in pkt:
                        payload = bytes(pkt[TCP].payload)
                        if IP in pkt and pkt[IP].len is not None:
                            ip_len = pkt[IP].len
                            ip_ihl = pkt[IP].ihl * 4 if pkt[IP].ihl is not None else 20
                            tcp_dataofs = pkt[TCP].dataofs * 4 if pkt[TCP].dataofs is not None else 20
                            tcp_payload_len = (ip_len - ip_ihl) - tcp_dataofs
                            payload = payload[:max(0, tcp_payload_len)]
                        elif IPv6 in pkt and pkt[IPv6].plen is not None:
                            ipv6_plen = pkt[IPv6].plen
                            tcp_dataofs = pkt[TCP].dataofs * 4 if pkt[TCP].dataofs is not None else 20
                            tcp_payload_len = ipv6_plen - tcp_dataofs
                            payload = payload[:max(0, tcp_payload_len)]
                    elif UDP in pkt:
                        payload = bytes(pkt[UDP].payload)
                        if pkt[UDP].len is not None:
                            udp_payload_len = max(0, pkt[UDP].len - 8)
                            payload = payload[:udp_payload_len]
                    else:
                        if ignore_unsupported:
                            continue
                        raise ImportException(
                            f"Unsupported layer 4 protocol in frame {i}: {pkt}. Must be TCP or UDP.",
                            ImportException.INVALID_LAYER4
                        )
                    if not payload:
                        continue  # Skip pure ACKs / empty L4 payloads
                    msg = L4NetworkMessage(
                        data=payload,
                        date=ts,
                        source=src_ip,
                        destination=dst_ip,
                        source_port=src_port,
                        destination_port=dst_port,
                        protocol_stack=stack_info,
                    )
                else:
                    raise ValueError(f"Invalid import layer in frame {i}: {actual_layer}")

                layer_messages.append(msg)
                raw_messages.append(raw_msg)

        return layer_messages, raw_messages, linktype

    @staticmethod
    def readFile(
        filePath: Union[str, Path],
        importLayer: int = TRANSPORT_LAYER,
        maxMessages: Optional[int] = None,
        bpfFilter: str = "",
        ignore_unsupported: bool = False,
    ) -> Vector:
        """
        Reads a PCAP file and returns a Vector of layer-specific Messages.
        """
        layer_messages, _, _ = PCAPImporter.readMessagesAndRaw(
            filePath=filePath,
            importLayer=importLayer,
            maxMessages=maxMessages,
            bpfFilter=bpfFilter,
            ignore_unsupported=ignore_unsupported,
        )
        return Vector(layer_messages)
