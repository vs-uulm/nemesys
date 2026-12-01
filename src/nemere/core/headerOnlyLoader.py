"""
Header-Only PCAP Importer and Specimen Loader (L2-L4 via Scapy).

Provides isolated subclasses of ``PCAPImporter`` and ``SpecimenLoader`` that extract
strictly the header bytes of the selected protocol layer (omitting all encapsulated
payload bytes) for header-only protocol reverse engineering and FMS evaluation.

Layer mapping (aligned with ``nemere.core.pcapImporter`` and ``ParsedMessage._absolute_layer_number``):
    - ``RAW_LAYER`` (1): L2 header (Ethernet / Dot3 / Dot11), or L3 IP/IPv6 header on RAW_IP traces.
    - ``LINK_LAYER`` (2): L3 header (IPv4 including options / IPv6 including extension headers / ARP).
    - ``NETWORK_LAYER`` (3): L4 header (TCP including options / UDP / ICMP).
"""

from typing import Optional, Tuple

from scapy.layers.dot11 import Dot11
from scapy.layers.inet import ICMP, IP, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import ARP, Dot3, Ether

try:
    from scapy.layers.inet6 import _IPv6ExtHdr
except ImportError:
    _IPv6ExtHdr = None

from nemere.core.loader import SpecimenLoader
from nemere.core.message import (
    AbstractMessage,
    L2NetworkMessage,
    L3NetworkMessage,
    L4NetworkMessage,
    RawMessage,
)
from nemere.core.pcapImporter import (
    ImportException,
    LINK_LAYER,
    NETWORK_LAYER,
    PCAPImporter,
    RAW_LAYER,
)

HEADER_ONLY_LAYERS: Tuple[int, ...] = (RAW_LAYER, LINK_LAYER, NETWORK_LAYER)


def _scapy_header_bytes(layer) -> bytes:
    """Return only the header bytes of a Scapy layer, excluding its payload."""
    raw = bytes(layer)
    payload_len = len(bytes(layer.payload)) if layer.payload else 0
    return raw[: max(0, len(raw) - payload_len)]


def _extract_ipv4_header(ip_layer) -> bytes:
    """Return the IPv4 header bytes (including IP options, excluding encapsulated payload)."""
    ihl = ip_layer.ihl * 4 if ip_layer.ihl is not None else 20
    return bytes(ip_layer)[:ihl]


def _extract_ipv6_header(ipv6_layer) -> bytes:
    """Return the IPv6 fixed header (40 bytes) plus any chained IPv6 extension headers."""
    header = bytes(ipv6_layer)[:40]
    curr = ipv6_layer.payload
    while _IPv6ExtHdr is not None and isinstance(curr, _IPv6ExtHdr):
        header += _scapy_header_bytes(curr)
        curr = curr.payload
    return header


class HeaderOnlyPCAPImporter(PCAPImporter):
    """
    PCAP importer subclass extracting strictly the header bytes of L2, L3, or L4 protocols.

    The returned ``raw_messages`` still hold complete L1 frames so that tshark can
    dissect the full protocol stack accurately, while ``layer_messages`` contain only
    the header bytes of the target protocol layer.
    """

    SUPPORTED_IMPORT_LAYERS: Tuple[int, ...] = HEADER_ONLY_LAYERS

    @classmethod
    def _validate_import_layer(cls, importLayer: int) -> None:
        if importLayer not in cls.SUPPORTED_IMPORT_LAYERS:
            raise ValueError(
                f"Unsupported importLayer for header-only mode: {importLayer}. "
                f"Header-only mode supports layers 1 (L2 header), 2 (L3 header), or 3 (L4 header)."
            )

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
        """Extract strictly the target protocol header bytes from a decapsulated Scapy packet."""
        if actual_layer == RAW_LAYER:
            if Ether in decapsulated_pkt:
                header = _scapy_header_bytes(decapsulated_pkt[Ether])
                return L2NetworkMessage(
                    data=header,
                    date=ts,
                    source=stack_info.get("l2", {}).get("src"),
                    destination=stack_info.get("l2", {}).get("dst"),
                    protocol_stack=stack_info,
                )
            if Dot3 in decapsulated_pkt:
                header = _scapy_header_bytes(decapsulated_pkt[Dot3])
                return L2NetworkMessage(
                    data=header,
                    date=ts,
                    source=stack_info.get("l2", {}).get("src"),
                    destination=stack_info.get("l2", {}).get("dst"),
                    protocol_stack=stack_info,
                )
            if Dot11 in decapsulated_pkt:
                header = _scapy_header_bytes(decapsulated_pkt[Dot11])
                return L2NetworkMessage(
                    data=header,
                    date=ts,
                    source=stack_info.get("l2", {}).get("src"),
                    destination=stack_info.get("l2", {}).get("dst"),
                    protocol_stack=stack_info,
                )
            # RAW_IP traces have no L2 header: layer 1 targets the base IP/IPv6 header
            if IP in decapsulated_pkt:
                header = _extract_ipv4_header(decapsulated_pkt[IP])
                return L3NetworkMessage(
                    data=header,
                    date=ts,
                    source=src_ip,
                    destination=dst_ip,
                    protocol_stack=stack_info,
                )
            if IPv6 in decapsulated_pkt:
                header = _extract_ipv6_header(decapsulated_pkt[IPv6])
                return L3NetworkMessage(
                    data=header,
                    date=ts,
                    source=src_ip,
                    destination=dst_ip,
                    protocol_stack=stack_info,
                )
            if ignore_unsupported:
                return None
            raise ImportException(
                f"Unsupported base layer protocol in frame {frame_idx}: {decapsulated_pkt}. "
                f"Must be Ether, Dot3, Dot11, IP, or IPv6.",
                ImportException.INVALID_LAYER2,
            )

        if actual_layer == LINK_LAYER:
            if not (Ether in decapsulated_pkt or Dot3 in decapsulated_pkt or Dot11 in decapsulated_pkt):
                if ignore_unsupported:
                    return None
                raise ImportException(
                    f"Unsupported layer 2 protocol in frame {frame_idx}: {decapsulated_pkt}. "
                    f"Must be Ether, Dot3, or Dot11.",
                    ImportException.INVALID_LAYER2,
                )
            if IP in decapsulated_pkt:
                header = _extract_ipv4_header(decapsulated_pkt[IP])
            elif IPv6 in decapsulated_pkt:
                header = _extract_ipv6_header(decapsulated_pkt[IPv6])
            elif ARP in decapsulated_pkt:
                header = _scapy_header_bytes(decapsulated_pkt[ARP])
            else:
                if ignore_unsupported:
                    return None
                raise ImportException(
                    f"Unsupported layer 3 protocol in frame {frame_idx}: {decapsulated_pkt}. "
                    f"Must be IP, IPv6, or ARP.",
                    ImportException.INVALID_LAYER3,
                )
            return L3NetworkMessage(
                data=header,
                date=ts,
                source=src_ip,
                destination=dst_ip,
                protocol_stack=stack_info,
            )

        if actual_layer == NETWORK_LAYER:
            if not (IP in decapsulated_pkt or IPv6 in decapsulated_pkt):
                if ignore_unsupported:
                    return None
                raise ImportException(
                    f"Unsupported layer 3 protocol in frame {frame_idx}: {decapsulated_pkt}. "
                    f"Must be IP or IPv6.",
                    ImportException.INVALID_LAYER3,
                )
            if TCP in decapsulated_pkt:
                tcp_layer = decapsulated_pkt[TCP]
                dataofs = tcp_layer.dataofs * 4 if tcp_layer.dataofs is not None else 20
                header = bytes(tcp_layer)[:dataofs]
            elif UDP in decapsulated_pkt:
                header = bytes(decapsulated_pkt[UDP])[:8]
            elif ICMP in decapsulated_pkt:
                icmp_bytes = bytes(decapsulated_pkt[ICMP])
                if IP in decapsulated_pkt and decapsulated_pkt[IP].len is not None:
                    ip_ihl = decapsulated_pkt[IP].ihl * 4 if decapsulated_pkt[IP].ihl is not None else 20
                    icmp_bytes = icmp_bytes[: max(0, decapsulated_pkt[IP].len - ip_ihl)]
                header = icmp_bytes
            else:
                if ignore_unsupported:
                    return None
                raise ImportException(
                    f"Unsupported layer 4 protocol in frame {frame_idx}: {decapsulated_pkt}. "
                    f"Must be TCP, UDP, or ICMP.",
                    ImportException.INVALID_LAYER4,
                )
            return L4NetworkMessage(
                data=header,
                date=ts,
                source=src_ip,
                destination=dst_ip,
                source_port=src_port,
                destination_port=dst_port,
                protocol_stack=stack_info,
            )

        raise ValueError(
            f"Unsupported importLayer for header-only mode in frame {frame_idx}: {actual_layer}. "
            f"Expected one of {cls.SUPPORTED_IMPORT_LAYERS}."
        )


class HeaderOnlySpecimenLoader(SpecimenLoader):
    """
    SpecimenLoader subclass that loads strictly the header bytes of the selected L2-L4 layer.
    """

    _importer_cls = HeaderOnlyPCAPImporter

    def __init__(self, pcap: str, layer: int = LINK_LAYER):
        super().__init__(pcap, layer=layer)
