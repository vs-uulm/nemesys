"""
Drop-in replacement for netzob.Import.PCAPImporter.PCAPImporter using pcapy-ng.

Provides backwards compatibility for legacy Netzob interfaces while using modern,
lightweight byte reading via pcapy-ng under the hood.
"""

from pathlib import Path
from typing import Optional, Union, List, Tuple
from scapy.all import PcapReader, Ether, Dot3, Dot11, IP, IPv6, TCP, UDP, Raw

from nemere.core.message import AbstractMessage, RawMessage, L2NetworkMessage, L3NetworkMessage, L4NetworkMessage

TOP_LAYER = -1
RAW_LAYER = 1
LINK_LAYER = 2
NETWORK_LAYER = 3
TRANSPORT_LAYER = 4


class ImportException(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status

    INVALID_LAYER = 1
    INVALID_LAYER2 = 2
    INVALID_LAYER3 = 3
    INVALID_LAYER4 = 4


class Vector:
    """
    Minimal shim representing Netzob's Symbol/Vector container for compatibility.
    """

    def __init__(self, messages: Optional[List[AbstractMessage]] = None) -> None:
        self.messages: List[AbstractMessage] = messages if messages is not None else []

    def __len__(self) -> int:
        return len(self.messages)

    def __getitem__(self, item: int) -> AbstractMessage:
        return self.messages[item]

    def __iter__(self):
        return iter(self.messages)

    def values(self):
        """Only for compatibility with netzob's SortedTypedList"""
        return self


class PCAPImporter:
    """
    Legacy PCAPImporter interface compatible with Netzob function signatures,
    implemented via pcapy-ng.

    To be integrated into SpecimenLoader in the future.
    """

    @staticmethod
    def readMessagesAndRaw(
        filePath: Union[str, Path],
        importLayer: int = TRANSPORT_LAYER,
        maxMessages: Optional[int] = None,
        bpfFilter: str = "",
    ) -> Tuple[List[AbstractMessage], List[RawMessage]]:
        """
        Reads a PCAP file and returns both the layer-specific messages and corresponding
        raw messages in a single pass.

        :param filePath: Path to the .pcap or .pcapng file.
        :param importLayer: -1 (top layer), 1 (raw), 2 (L2), 3 (L3), or 4 (L4).
        :param maxMessages: Optional maximum number of packets to read.
        :param bpfFilter: Optional Berkeley Packet Filter string.
        :return: Tuple of (layerMessages, rawMessages)
        """
        path = Path(filePath)
        if not path.is_file():
            raise FileNotFoundError(f"Capture file not found: {path}")

        layer_messages: List[AbstractMessage] = []
        raw_messages: List[RawMessage] = []

        with PcapReader(str(path)) as reader:
            for i, pkt in enumerate(reader):
                if maxMessages is not None and i >= maxMessages:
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

                raw_msg = RawMessage(bytes(pkt), date=ts)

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
                        raise ImportException(f"Unsupported layer 2 protocol: {pkt}. Must be Ether, Dot3, or Dot11.",
                                              ImportException.INVALID_LAYER2)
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
                    elif IPv6 in pkt:
                        payload = bytes(pkt[IPv6].payload)
                    else:
                        raise ImportException(f"Unsupported layer 3 protocol: {pkt}. Must be IP or IPv6.",
                                              ImportException.INVALID_LAYER3)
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
                    elif UDP in pkt:
                        payload = bytes(pkt[UDP].payload)
                    else:
                        raise ImportException(f"Unsupported layer 4 protocol: {pkt}. Must be TCP or UDP.",
                                              ImportException.INVALID_LAYER3)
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
                    raise ImportException(f"Unsupported importLayer: {actual_layer}. Must be 1, 2, 3, or 4.",
                                          ImportException.INVALID_LAYER)

                layer_messages.append(msg)
                raw_messages.append(raw_msg)

        return layer_messages, raw_messages

    @staticmethod
    def readFile(
        filePath: Union[str, Path],
        importLayer: int = TRANSPORT_LAYER,
        maxMessages: Optional[int] = None,
        bpfFilter: str = "",
    ) -> Vector:
        """
        Reads a PCAP file using pcapy-ng and returns a Vector of Message objects.

        :param filePath: Path to the .pcap or .pcapng file.
        :param importLayer: 2 (L2 frame), 3 (L3 packet), or 4 (L4 payload).
        :param maxMessages: Optional maximum number of packets to read.
        :param bpfFilter: Optional Berkeley Packet Filter string (e.g. "tcp port 80").
        :return: A Vector containing nemere.core.message.Message instances.
        """
        layer_messages, _ = PCAPImporter.readMessagesAndRaw(filePath, importLayer, maxMessages, bpfFilter)
        return Vector(layer_messages)
