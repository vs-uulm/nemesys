"""
PCAP Importer Module {importer|packetReader} Integration.

Provides PCAP capture ingestion and translation to nemere Message structures,
replacing deprecated Netzob PCAP parsing capabilities.
"""

from pathlib import Path
from typing import List, Tuple, Union, Optional
import warnings
from scapy.utils import PcapReader
from scapy.layers.l2 import Ether, Dot3, Dot1Q, CookedLinux
from scapy.packet import Padding
from scapy.layers.dot11 import Dot11, RadioTap
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.vxlan import VXLAN
try:
    from scapy.layers.l2 import Dot1AD
except ImportError:
    Dot1AD = None
try:
    from scapy.layers.l2 import CookedLinuxV2
except ImportError:
    CookedLinuxV2 = None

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


class PCAPImporter:
    """
    Ingests PCAP / PCAPNG packet captures and parses them into nemere Message representations.
    """

    @staticmethod
    def decapsulate_packet(pkt) -> Tuple[object, bool, Optional[str]]:
        """
        Decapsulates nested tunnels (VXLAN, GRE, IP-in-IP) down to inner payload
        and normalizes Linux Cooked Capture (SLL / SLL2) into standard Ethernet frames.

        :param pkt: Raw Scapy packet.
        :return: (decapsulated_pkt, was_decapsulated, tunnel_type)
        """
        curr = pkt
        was_decapsulated = False
        tunnel_type = None

        while True:
            if VXLAN in curr:
                vx = curr[VXLAN]
                inner = vx.payload
                if isinstance(inner, (Ether, Dot3)):
                    curr = inner
                else:
                    curr = Ether(dst="ff:ff:ff:ff:ff:ff", src="00:00:00:00:00:00") / inner
                was_decapsulated = True
                tunnel_type = "VXLAN"
                continue

            # GRE tunnel check (scapy GRE layer)
            if curr.haslayer("GRE"):
                gre = curr.getlayer("GRE")
                inner = gre.payload
                if isinstance(inner, (Ether, Dot3)):
                    curr = inner
                elif isinstance(inner, (IP, IPv6)):
                    curr = Ether(dst="ff:ff:ff:ff:ff:ff", src="00:00:00:00:00:00") / inner
                else:
                    curr = inner
                was_decapsulated = True
                tunnel_type = "GRE"
                continue

            # IP-in-IP tunnel check (e.g. IP / IP or IP / IPv6)
            if IP in curr and (IP in curr[IP].payload or IPv6 in curr[IP].payload):
                inner = curr[IP].payload
                curr = Ether(dst="ff:ff:ff:ff:ff:ff", src="00:00:00:00:00:00") / inner
                was_decapsulated = True
                tunnel_type = "IP-in-IP"
                continue

            break

        # Normalize Linux Cooked capture (SLL / SLL2) to Ether so all frames in the trace share linktype 1 (Ethernet)
        if isinstance(curr, CookedLinux) or (CookedLinuxV2 is not None and isinstance(curr, CookedLinuxV2)):
            curr = Ether(dst="ff:ff:ff:ff:ff:ff", src="00:00:00:00:00:00") / curr.payload
            was_decapsulated = True

        return curr, was_decapsulated, tunnel_type

    SUPPORTED_IMPORT_LAYERS: Tuple[int, ...] = (
        RAW_LAYER,
        LINK_LAYER,
        NETWORK_LAYER,
        TRANSPORT_LAYER,
        TOP_LAYER,
    )

    @classmethod
    def _validate_import_layer(cls, importLayer: int) -> None:
        if importLayer not in cls.SUPPORTED_IMPORT_LAYERS:
            raise ValueError(f"Unsupported importLayer: {importLayer}. Must be 1, 2, 3, or 4.")

    _L2_LAYERS = (Ether, Dot3, Dot11)
    _L2_SKIP_LAYERS = tuple(layer for layer in (Dot1Q, Dot1AD) if layer is not None)

    @staticmethod
    def _strip_trailing_padding(pkt, payload: bytes) -> bytes:
        """Strip trailing Ethernet/L2 padding bytes so extracted bytes match tshark dissection."""
        if Padding in pkt:
            pad_bytes = bytes(pkt[Padding])
            if pad_bytes and payload.endswith(pad_bytes):
                return payload[:-len(pad_bytes)]
        return payload

    @staticmethod
    def _handle_unsupported(ignore_unsupported: bool, message: str, error_code: int) -> None:
        if ignore_unsupported:
            return None
        raise ImportException(message, error_code)

    @staticmethod
    def _ipv4_ihl(ip_layer) -> int:
        return ip_layer.ihl * 4 if ip_layer.ihl is not None else 20

    @staticmethod
    def _tcp_dataofs(tcp_layer) -> int:
        return tcp_layer.dataofs * 4 if tcp_layer.dataofs is not None else 20

    @classmethod
    def _extract_layer_message(
        cls,
        decapsulated_pkt,
        raw_msg: RawMessage,
        actual_layer: int,
        ts: float,
        stack_info: dict,
        src_ip: Optional[str],
        dst_ip: Optional[str],
        src_port: Optional[int],
        dst_port: Optional[int],
        frame_idx: int,
        ignore_unsupported: bool,
    ) -> Optional[AbstractMessage]:
        """Extract the target layer message from a decapsulated Scapy packet. Return None to skip."""
        if actual_layer == RAW_LAYER:
            return raw_msg
        elif actual_layer == LINK_LAYER:
            l2_layer = next((layer for layer in cls._L2_LAYERS if layer in decapsulated_pkt), None)
            if l2_layer is None:
                return cls._handle_unsupported(
                    ignore_unsupported,
                    f"Unsupported layer 2 protocol in frame {frame_idx}: {decapsulated_pkt}. Must be Ether, Dot3, or Dot11.",
                    ImportException.INVALID_LAYER2,
                )
            payload_pkt = decapsulated_pkt[l2_layer].payload
            while isinstance(payload_pkt, cls._L2_SKIP_LAYERS):
                payload_pkt = payload_pkt.payload
            payload = bytes(payload_pkt)
            if isinstance(payload_pkt, IP) and payload_pkt.len is not None:
                payload = payload[:max(0, payload_pkt.len)]
            elif isinstance(payload_pkt, IPv6) and payload_pkt.plen is not None:
                payload = payload[:40 + max(0, payload_pkt.plen)]
            else:
                payload = cls._strip_trailing_padding(payload_pkt, payload)
            return L2NetworkMessage(
                data=payload,
                date=ts,
                source=stack_info.get("l2", {}).get("src"),
                destination=stack_info.get("l2", {}).get("dst"),
                protocol_stack=stack_info,
            )

        elif actual_layer == NETWORK_LAYER:
            if IP in decapsulated_pkt:
                payload = bytes(decapsulated_pkt[IP].payload)
                if decapsulated_pkt[IP].len is not None:
                    ip_len = decapsulated_pkt[IP].len
                    ip_ihl = cls._ipv4_ihl(decapsulated_pkt[IP])
                    payload = payload[:max(0, ip_len - ip_ihl)]
            elif IPv6 in decapsulated_pkt:
                payload = bytes(decapsulated_pkt[IPv6].payload)
                if decapsulated_pkt[IPv6].plen is not None:
                    payload = payload[:decapsulated_pkt[IPv6].plen]
            else:
                return cls._handle_unsupported(
                    ignore_unsupported,
                    f"Unsupported layer 3 protocol in frame {frame_idx}: {decapsulated_pkt}. Must be IP or IPv6.",
                    ImportException.INVALID_LAYER3,
                )
            return L3NetworkMessage(
                data=payload,
                date=ts,
                source=src_ip,
                destination=dst_ip,
                protocol_stack=stack_info,
            )

        elif actual_layer == TRANSPORT_LAYER:
            if TCP in decapsulated_pkt:
                payload = bytes(decapsulated_pkt[TCP].payload)
                tcp_dataofs = cls._tcp_dataofs(decapsulated_pkt[TCP])
                if IP in decapsulated_pkt and decapsulated_pkt[IP].len is not None:
                    ip_len = decapsulated_pkt[IP].len
                    ip_ihl = cls._ipv4_ihl(decapsulated_pkt[IP])
                    tcp_payload_len = (ip_len - ip_ihl) - tcp_dataofs
                    payload = payload[:max(0, tcp_payload_len)]
                elif IPv6 in decapsulated_pkt and decapsulated_pkt[IPv6].plen is not None:
                    tcp_payload_len = decapsulated_pkt[IPv6].plen - tcp_dataofs
                    payload = payload[:max(0, tcp_payload_len)]
            elif UDP in decapsulated_pkt:
                payload = bytes(decapsulated_pkt[UDP].payload)
                if decapsulated_pkt[UDP].len is not None:
                    udp_payload_len = max(0, decapsulated_pkt[UDP].len - 8)
                    payload = payload[:udp_payload_len]
            else:
                return cls._handle_unsupported(
                    ignore_unsupported,
                    f"Unsupported layer 4 protocol in frame {frame_idx}: {decapsulated_pkt}. Must be TCP or UDP.",
                    ImportException.INVALID_LAYER4,
                )
            if not payload:
                return None  # Skip pure ACKs / empty L4 payloads
            return L4NetworkMessage(
                data=payload,
                date=ts,
                source=src_ip,
                destination=dst_ip,
                source_port=src_port,
                destination_port=dst_port,
                protocol_stack=stack_info,
            )
        else:
            raise ValueError(f"Invalid import layer in frame {frame_idx}: {actual_layer}")

    @classmethod
    def read_messages_and_raw(
        cls,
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

        cls._validate_import_layer(importLayer)

        layer_messages: List[AbstractMessage] = []
        raw_messages: List[RawMessage] = []
        linktype = LINKTYPES['undecoded']
        encapsulation_detected = False
        encapsulation_types = set()

        with PcapReader(str(path)) as reader:
            raw_linktype = getattr(reader, 'linktype', None)
            if raw_linktype is not None:
                linktype = LINKTYPE_TRANSLATION.get(raw_linktype, raw_linktype)

            for i, pkt in enumerate(reader):
                decapsulated_pkt, was_decapsulated, t_type = cls.decapsulate_packet(pkt)
                if was_decapsulated:
                    encapsulation_detected = True
                    if t_type:
                        encapsulation_types.add(t_type)

                if linktype == LINKTYPES['undecoded'] or linktype == -1:
                    if Ether in decapsulated_pkt or isinstance(decapsulated_pkt, Ether):
                        linktype = LINKTYPES['ETHERNET']
                    elif Dot11 in decapsulated_pkt or isinstance(decapsulated_pkt, Dot11) or RadioTap in decapsulated_pkt:
                        linktype = LINKTYPES['IEEE802_11']
                    elif (IP in decapsulated_pkt or IPv6 in decapsulated_pkt) and not (Ether in decapsulated_pkt or Dot11 in decapsulated_pkt):
                        linktype = LINKTYPES['RAW_IP']

                if maxMessages is not None and len(layer_messages) >= maxMessages:
                    break

                ts = float(pkt.time)
                stack_info: dict = {}

                # Capture Ethernet / L2 info
                if Ether in decapsulated_pkt:
                    stack_info["l2"] = {"src": decapsulated_pkt[Ether].src, "dst": decapsulated_pkt[Ether].dst, "type": decapsulated_pkt[Ether].type}
                elif Dot3 in decapsulated_pkt:
                    stack_info["l2"] = {"src": decapsulated_pkt[Dot3].src, "dst": decapsulated_pkt[Dot3].dst}
                elif Dot11 in decapsulated_pkt:
                    stack_info["l2"] = {"src": decapsulated_pkt[Dot11].addr1, "dst": decapsulated_pkt[Dot11].addr2, "type": decapsulated_pkt[Dot11].type}

                # Capture IP / L3 info
                src_ip, dst_ip = None, None
                if IP in decapsulated_pkt:
                    src_ip, dst_ip = decapsulated_pkt[IP].src, decapsulated_pkt[IP].dst
                    stack_info["l3"] = {"src": src_ip, "dst": dst_ip, "proto": decapsulated_pkt[IP].proto}
                elif IPv6 in decapsulated_pkt:
                    src_ip, dst_ip = decapsulated_pkt[IPv6].src, decapsulated_pkt[IPv6].dst
                    stack_info["l3"] = {"src": src_ip, "dst": dst_ip, "nh": decapsulated_pkt[IPv6].nh}

                # Capture L4 info
                src_port, dst_port = None, None
                if TCP in decapsulated_pkt:
                    src_port, dst_port = decapsulated_pkt[TCP].sport, decapsulated_pkt[TCP].dport
                    stack_info["l4"] = {"sport": src_port, "dport": dst_port, "proto": "TCP"}
                elif UDP in decapsulated_pkt:
                    src_port, dst_port = decapsulated_pkt[UDP].sport, decapsulated_pkt[UDP].dport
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

                raw_bytes = bytes(decapsulated_pkt) if was_decapsulated else getattr(pkt, 'original', bytes(pkt))
                raw_msg = RawMessage(raw_bytes, date=ts)
                if was_decapsulated:
                    raw_msg.is_decapsulated = True

                msg = cls._extract_layer_message(
                    decapsulated_pkt,
                    raw_msg,
                    actual_layer,
                    ts,
                    stack_info,
                    src_ip,
                    dst_ip,
                    src_port,
                    dst_port,
                    i,
                    ignore_unsupported,
                )
                if msg is None:
                    continue

                layer_messages.append(msg)
                raw_messages.append(raw_msg)

        if encapsulation_detected:
            type_str = ", ".join(sorted(encapsulation_types)) if encapsulation_types else "SLL/Tunnel"
            warnings.warn(
                f"Trace contains encapsulated tunnel layers ({type_str}). Decapsulated packets to inner frames.",
                UserWarning
            )

        return layer_messages, raw_messages, linktype

    @classmethod
    def read_file(
        cls,
        filePath: Union[str, Path],
        importLayer: int = TRANSPORT_LAYER,
        maxMessages: Optional[int] = None,
        bpfFilter: str = "",
        ignore_unsupported: bool = False,
    ) -> List[AbstractMessage]:
        """
        Reads a PCAP file and returns a List of layer-specific Messages.
        """
        layer_messages, _, _ = cls.read_messages_and_raw(
            filePath=filePath,
            importLayer=importLayer,
            maxMessages=maxMessages,
            bpfFilter=bpfFilter,
            ignore_unsupported=ignore_unsupported,
        )
        return layer_messages

    import_messages = read_file
    read_pcap = read_file

    @staticmethod
    def get_linktype(filePath: Union[str, Path]) -> int:
        """
        Returns the base linktype of a PCAP file.
        """
        _, _, linktype = PCAPImporter.read_messages_and_raw(filePath=filePath, maxMessages=1)
        return linktype
