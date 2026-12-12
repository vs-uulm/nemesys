"""
Real-tshark alignment and independent oracle tests for PCAPImporter, SpecimenLoader,
DissectionHandler, DissectedMessage, and MessageComparator.

Unlike mock-based unit tests, every test here runs real ``tshark`` on real packets
(both self-contained Scapy-crafted PCAPs and optional real traces under ``data/``)
and verifies the parsed/dissected representation against raw ``tshark`` output
queried independently of ``TsharkParser`` and ``ParsingConstants``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pytest
from scapy.all import (
    ARP,
    DNS,
    DNSQR,
    Dot1Q,
    Ether,
    ICMP,
    IP,
    IPv6,
    Padding,
    Raw,
    TCP,
    UDP,
    VXLAN,
    rdpcap,
    wrpcap,
)

from helpers import PROJECT_ROOT
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import (
    LINK_LAYER,
    NETWORK_LAYER,
    RAW_LAYER,
    TOP_LAYER,
    TRANSPORT_LAYER,
)
from nemere.inference.analyzers import Value
from nemere.inference.segments import MessageSegment
from nemere.validation import DissectionInvalidError
from nemere.validation.dissectionHandler import DissectionHandler
from nemere.validation.dissectorMatcher import MessageComparator


pytestmark = pytest.mark.skipif(
    shutil.which("tshark") is None,
    reason="tshark binary is required for real-tshark alignment tests",
)


# ---------------------------------------------------------------------------
# Self-contained synthetic protocol payloads dissected natively by tshark
# ---------------------------------------------------------------------------

def _build_nbss_smb1_payload() -> bytes:
    """Construct a valid NBSS Session Message + SMB1 Negotiate Protocol Request."""
    smb_hdr = (
        b"\xffSMB"              # Protocol magic
        b"\x72"                 # Command: Negotiate (0x72)
        b"\x00\x00\x00\x00"     # NT Status
        b"\x18"                 # Flags
        b"\x53\xc8"             # Flags2
        b"\x00\x00"             # PID High
        + b"\x00" * 8           # Signature
        + b"\x00\x00"           # Reserved
        + b"\x00\x00"           # TID
        + b"\xfe\xff"           # PID
        + b"\x00\x00"           # UID
        + b"\x00\x00"           # MID
    )
    dialect = b"\x02NT LM 0.12\x00"
    smb_body = b"\x00" + len(dialect).to_bytes(2, "little") + dialect
    smb_msg = smb_hdr + smb_body
    return b"\x00\x00" + len(smb_msg).to_bytes(2, "big") + smb_msg


def _build_tpkt_cotp_payload() -> bytes:
    """Construct a valid TPKT header + COTP Connection Request."""
    cotp_cr = b"\x06\xe0\x00\x00\x00\x01\x00"
    return b"\x03\x00" + (4 + len(cotp_cr)).to_bytes(2, "big") + cotp_cr


# ---------------------------------------------------------------------------
# Independent tshark oracle helpers (bypassing TsharkParser & ParsingConstants)
# ---------------------------------------------------------------------------

def _tshark_jsonraw_frames(pcap_path: Path) -> List[Dict[str, Any]]:
    """Run raw ``tshark -T jsonraw`` directly without nemere's parser."""
    proc = subprocess.run(
        ["tshark", "-r", str(pcap_path), "-T", "jsonraw"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def _tshark_oracle_transport_payloads(pcap_path: Path) -> List[Tuple[str, str]]:
    """Return ``(frame.protocols, tcp.payload or udp.payload)`` directly from tshark."""
    proc = subprocess.run(
        [
            "tshark",
            "-r",
            str(pcap_path),
            "-T",
            "fields",
            "-e",
            "frame.protocols",
            "-e",
            "tcp.payload",
            "-e",
            "udp.payload",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows: List[Tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        protos = parts[0] if len(parts) > 0 else ""
        tcp_pl = parts[1] if len(parts) > 1 else ""
        udp_pl = parts[2] if len(parts) > 2 else ""
        rows.append((protos, (tcp_pl or udp_pl).replace(":", "").lower()))
    return rows


def _collect_raw_tuples_from_jsonraw(node: Any) -> Set[Tuple[int, int, str]]:
    """
    Collect all ``(offset, length, hex_raw)`` tuples present anywhere in a raw
    ``tshark -T jsonraw`` frame dict (independent of field-name normalization).
    """
    found: Set[Tuple[int, int, str]] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("_raw") and isinstance(value, list):
                if len(value) >= 3 and isinstance(value[0], str):
                    found.add((int(value[1]), int(value[2]), value[0].lower()))
                else:
                    for item in value:
                        if isinstance(item, list) and len(item) >= 3 and isinstance(item[0], str):
                            found.add((int(item[1]), int(item[2]), item[0].lower()))
            else:
                found.update(_collect_raw_tuples_from_jsonraw(value))
    elif isinstance(node, list):
        for item in node:
            found.update(_collect_raw_tuples_from_jsonraw(item))
    return found


def _assert_full_alignment_with_oracle(
    pcap_path: Path,
    layer: int,
    *,
    expected_protocol_name: str,
    check_transport_oracle: bool = True,
    check_jsonraw_tuples: bool = True,
) -> None:
    """
    Verify that ``SpecimenLoader`` + ``DissectionHandler`` + ``MessageComparator``
    align byte-for-byte with both the extracted messages and raw ``tshark`` output.
    """
    specimens = SpecimenLoader(str(pcap_path), layer=layer)
    handler = DissectionHandler(specimens)
    dissections = handler.create_dissected_messages()
    comparator = MessageComparator(specimens, layer=layer)

    assert len(dissections) == len(specimens.message_pool) > 0

    oracle_payloads = _tshark_oracle_transport_payloads(pcap_path) if check_transport_oracle else None
    oracle_jsonraw = _tshark_jsonraw_frames(pcap_path) if check_jsonraw_tuples else None

    for idx, ((extracted_msg, raw_msg), dissection) in enumerate(
        zip(specimens.message_pool.items(), dissections)
    ):
        extracted_hex = extracted_msg.data.hex()
        assert dissection.protocolname == expected_protocol_name

        # 1. Cross-boundary payload equality: SpecimenLoader vs DissectedMessage
        assert dissection.protocolbytes == extracted_hex
        assert "".join(f.raw for f in dissection.flattened_layers) == extracted_hex
        assert sum(length for _, length in dissection.get_field_sequence()) == len(extracted_msg.data)

        # 2. Independent tshark transport payload oracle
        if oracle_payloads is not None:
            _, oracle_hex = oracle_payloads[idx]
            assert oracle_hex == extracted_hex
            assert oracle_hex == dissection.protocolbytes

        # 3. Contiguous slice partition & raw tshark jsonraw field-tuple verification
        base_offset = dissection.protocollayer.offset
        expected_offset = base_offset
        raw_tuples = (
            _collect_raw_tuples_from_jsonraw(oracle_jsonraw[idx])
            if oracle_jsonraw is not None
            else None
        )
        for fld in dissection.flattened_layers:
            assert fld.offset == expected_offset
            rel_start = fld.offset - base_offset
            rel_end = rel_start + fld.length
            assert extracted_msg.data[rel_start:rel_end].hex() == fld.raw
            if raw_tuples is not None and not fld.name.startswith("unknown"):
                # Every dissected field must correspond either directly to a tshark *_raw
                # entry or be a sub-slice of a frame byte range (e.g. hook-split fields).
                assert (fld.offset, fld.length, fld.raw.lower()) in raw_tuples or (
                    dissection.framebytes[fld.offset * 2 : (fld.offset + fld.length) * 2].lower()
                    == fld.raw.lower()
                )
            expected_offset += fld.length
        assert expected_offset == base_offset + len(extracted_msg.data)

        # 4. Downstream MessageComparator.field_overlap at start, middle, and final bytes
        analyzer = Value(extracted_msg)
        msg_len = len(extracted_msg.data)
        probe_spans = [
            (0, min(2, msg_len)),
            (msg_len // 2, max(1, min(3, msg_len - msg_len // 2))),
            (max(0, msg_len - 4), min(4, msg_len)),
            (msg_len - 1, 1),
        ]
        for start, length in probe_spans:
            seg = MessageSegment(analyzer, start, length)
            ratio, field_idx, ov_start, ov_end = comparator.field_overlap(seg)
            assert 0.0 <= ratio <= 1.0
            assert 0 <= ov_start <= ov_end <= msg_len
            if field_idx is not None:
                assert 0 <= field_idx < len(dissection.flattened_layers)


# ---------------------------------------------------------------------------
# Self-contained multi-protocol alignment tests
# ---------------------------------------------------------------------------

class TestRealTsharkAlignment:
    """End-to-end alignment tests against real tshark across diverse protocol stacks."""

    @pytest.mark.parametrize("layer", [TOP_LAYER, TRANSPORT_LAYER])
    def test_multilayer_nbss_smb_over_tcp(self, tmp_path: Path, layer: int) -> None:
        """Multi-layer L5+ (eth:ip:tcp:nbss:smb) must include the 4-byte NBSS header under TOP_LAYER."""
        pcap = tmp_path / "nbss_smb.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / TCP(sport=49152, dport=445, flags="PA")
            / Raw(_build_nbss_smb1_payload())
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(pcap, layer, expected_protocol_name="nbss")

    @pytest.mark.parametrize("layer", [TOP_LAYER, TRANSPORT_LAYER])
    def test_multilayer_vlan_nbss_smb_over_tcp(self, tmp_path: Path, layer: int) -> None:
        """VLAN-tagged multi-layer L5+ (eth:vlan:ip:tcp:nbss:smb) aligns with tshark tcp.payload."""
        pcap = tmp_path / "vlan_nbss_smb.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / Dot1Q(vlan=100)
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / TCP(sport=49153, dport=445, flags="PA")
            / Raw(_build_nbss_smb1_payload())
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(pcap, layer, expected_protocol_name="nbss")

    @pytest.mark.parametrize("layer", [TOP_LAYER, TRANSPORT_LAYER])
    def test_multilayer_tpkt_cotp_over_tcp(self, tmp_path: Path, layer: int) -> None:
        """Multi-layer L5+ (eth:ip:tcp:tpkt:cotp) must start at TPKT under TOP_LAYER."""
        pcap = tmp_path / "tpkt_cotp.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / TCP(sport=49154, dport=102, flags="PA")
            / Raw(_build_tpkt_cotp_payload())
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(pcap, layer, expected_protocol_name="tpkt")

    @pytest.mark.parametrize("layer", [TOP_LAYER, TRANSPORT_LAYER])
    def test_single_layer_dns_over_udp(self, tmp_path: Path, layer: int) -> None:
        """Single-layer L5 (eth:ip:udp:dns) aligns with tshark udp.payload."""
        pcap = tmp_path / "dns.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / UDP(sport=53000, dport=53)
            / DNS(id=0x1234, rd=1, qd=DNSQR(qname="example.com"))
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(pcap, layer, expected_protocol_name="dns")

    @pytest.mark.parametrize("layer", [TOP_LAYER, TRANSPORT_LAYER])
    def test_vxlan_encapsulated_dns_decapsulation_alignment(self, tmp_path: Path, layer: int) -> None:
        """VXLAN-encapsulated DNS is decapsulated consistently between PCAPImporter and tshark."""
        pcap = tmp_path / "vxlan_dns.pcap"
        inner = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.1.0.1", dst="10.1.0.2")
            / UDP(sport=53001, dport=53)
            / DNS(id=0x5678, rd=1, qd=DNSQR(qname="vxlan.example"))
        )
        outer = (
            Ether(src="aa:bb:cc:dd:ee:01", dst="aa:bb:cc:dd:ee:02")
            / IP(src="192.168.1.1", dst="192.168.1.2")
            / UDP(sport=47890, dport=4789)
            / VXLAN(vni=42)
            / inner
        )
        wrpcap(str(pcap), [outer])
        # Oracle transport payload on the outer PCAP contains VXLAN, whereas PCAPImporter
        # decapsulates to the inner frame before handing raw_messages to tshark.
        _assert_full_alignment_with_oracle(
            pcap,
            layer,
            expected_protocol_name="dns",
            check_transport_oracle=False,
            check_jsonraw_tuples=False,
        )

    @pytest.mark.parametrize("layer", [TOP_LAYER, NETWORK_LAYER])
    def test_icmp_l3_payload_under_top_layer(self, tmp_path: Path, layer: int) -> None:
        """ICMP (eth:ip:icmp) resolves to L3 payload under TOP_LAYER, matching PCAPImporter."""
        pcap = tmp_path / "icmp.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / ICMP(type=8, id=1, seq=1)
            / Raw(b"0123456789abcdef")
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(
            pcap,
            layer,
            expected_protocol_name="icmp",
            check_transport_oracle=False,
        )

    @pytest.mark.parametrize("layer", [TOP_LAYER, LINK_LAYER])
    def test_arp_l2_payload_under_top_layer(self, tmp_path: Path, layer: int) -> None:
        """ARP (eth:arp) resolves to L2 payload under TOP_LAYER, matching PCAPImporter."""
        pcap = tmp_path / "arp.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="ff:ff:ff:ff:ff:ff")
            / ARP(op=1, hwsrc="00:11:22:33:44:55", psrc="10.0.0.1", pdst="10.0.0.2")
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(
            pcap,
            layer,
            expected_protocol_name="arp",
            check_transport_oracle=False,
        )

    @pytest.mark.parametrize(
        "layer,expected_proto",
        [
            (RAW_LAYER, "eth"),
            (LINK_LAYER, "ip"),
            (NETWORK_LAYER, "udp"),
            (TRANSPORT_LAYER, "dns"),
            (TOP_LAYER, "dns"),
        ],
    )
    def test_vlan_and_ethernet_padding_all_layers(
        self, tmp_path: Path, layer: int, expected_proto: str
    ) -> None:
        """VLAN-tagged frame with Ethernet trailer padding aligns across every layer (L1..L4, TOP_LAYER)."""
        pcap = tmp_path / "vlan_padded_dns.pcap"
        pkt = (
            Ether(src="00:0c:29:0f:3a:70", dst="00:0c:29:8e:51:88")
            / Dot1Q(vlan=79)
            / IP(src="172.20.1.2", dst="172.20.3.40")
            / UDP(sport=53, dport=62076)
            / DNS(id=0xBA9E, qr=1, aa=1, rcode=5)
            / Padding(b"\x00\x00")
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(
            pcap,
            layer,
            expected_protocol_name=expected_proto,
            check_transport_oracle=(layer in (TRANSPORT_LAYER, TOP_LAYER)),
        )

    def test_qinq_stacked_vlan_link_layer(self, tmp_path: Path) -> None:
        """Stacked QinQ (eth:vlan:vlan:ip:udp:dns) strips all VLAN tags at LINK_LAYER."""
        pcap = tmp_path / "qinq_dns.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / Dot1Q(vlan=10)
            / Dot1Q(vlan=20)
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / UDP(sport=53000, dport=53)
            / DNS(id=0x4321, rd=1, qd=DNSQR(qname="qinq.example"))
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(
            pcap,
            LINK_LAYER,
            expected_protocol_name="ip",
            check_transport_oracle=False,
        )

    @pytest.mark.parametrize(
        "layer,expected_proto",
        [
            (RAW_LAYER, "eth"),
            (LINK_LAYER, "arp"),
            (TOP_LAYER, "arp"),
        ],
    )
    def test_padded_arp_all_layers(
        self, tmp_path: Path, layer: int, expected_proto: str
    ) -> None:
        """60-byte Ethernet-padded ARP frame aligns on RAW_LAYER, LINK_LAYER, and TOP_LAYER."""
        pcap = tmp_path / "padded_arp.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="ff:ff:ff:ff:ff:ff")
            / ARP(op=1, hwsrc="00:11:22:33:44:55", psrc="10.0.0.1", pdst="10.0.0.2")
            / Padding(b"\x00" * 18)
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(
            pcap,
            layer,
            expected_protocol_name=expected_proto,
            check_transport_oracle=False,
        )

    @pytest.mark.parametrize(
        "layer,expected_proto",
        [
            (LINK_LAYER, "ipv6"),
            (NETWORK_LAYER, "udp"),
            (TRANSPORT_LAYER, "dns"),
            (TOP_LAYER, "dns"),
        ],
    )
    def test_ipv6_with_padding_layers(
        self, tmp_path: Path, layer: int, expected_proto: str
    ) -> None:
        """IPv6 over Ethernet with trailing padding aligns across L2..L4 and TOP_LAYER."""
        pcap = tmp_path / "ipv6_padded_dns.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IPv6(src="2001:db8::1", dst="2001:db8::2")
            / UDP(sport=53000, dport=53)
            / DNS(id=0xBEEF, rd=1, qd=DNSQR(qname="v6.example"))
            / Padding(b"\x00\x00\x00\x00")
        )
        wrpcap(str(pcap), [pkt])
        _assert_full_alignment_with_oracle(
            pcap,
            layer,
            expected_protocol_name=expected_proto,
            check_transport_oracle=(layer in (TRANSPORT_LAYER, TOP_LAYER)),
        )


# ---------------------------------------------------------------------------
# Runtime guardrail tests (ensure silent misinterpretations fail loudly)
# ---------------------------------------------------------------------------

class TestDissectionHandlerGuardrails:
    """Verify DissectionHandler rejects payload-length/byte drift and non-contiguous fields."""

    def test_detects_extracted_vs_dissected_payload_mismatch(self, tmp_path: Path) -> None:
        """Simulating a 4-byte layer-selection shift must raise DissectionInvalidError."""
        pcap = tmp_path / "smb_shift.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / TCP(sport=49152, dport=445, flags="PA")
            / Raw(_build_nbss_smb1_payload())
        )
        wrpcap(str(pcap), [pkt])

        specimens = SpecimenLoader(str(pcap), layer=TOP_LAYER)
        handler = DissectionHandler(specimens)

        # Corrupt the extracted message data by dropping 4 bytes (like the old nbss/smb shift)
        extracted_msg = next(iter(specimens.message_pool.keys()))
        extracted_msg.data = extracted_msg.data[4:]

        with pytest.raises(DissectionInvalidError, match="does not match dissected layer"):
            handler.create_dissected_messages()

    def test_detects_non_contiguous_field_offsets(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A field with shifted offset (gap/overlap) must raise DissectionInvalidError."""
        pcap = tmp_path / "dns_gap.pcap"
        pkt = (
            Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
            / IP(src="10.0.0.1", dst="10.0.0.2")
            / UDP(sport=53000, dport=53)
            / DNS(id=0x1234, rd=1, qd=DNSQR(qname="example.com"))
        )
        wrpcap(str(pcap), [pkt])

        specimens = SpecimenLoader(str(pcap), layer=TOP_LAYER)
        handler = DissectionHandler(specimens)

        orig_cls = DissectionHandler._dissected_message_cls

        class _CorruptOffsetDissectedMessage(orig_cls):
            def __init__(self, frame, message, layernumber):
                super().__init__(frame, message, layernumber)
                # Shift the first field's offset by +1 while keeping raw bytes intact
                self.flattened_layers[0].offset += 1

        monkeypatch.setattr(DissectionHandler, "_dissected_message_cls", _CorruptOffsetDissectedMessage)
        with pytest.raises(DissectionInvalidError, match="Non-contiguous or mismatched field"):
            handler.create_dissected_messages()


# ---------------------------------------------------------------------------
# Real trace regression tests (skipped cleanly when data/ traces are absent)
# ---------------------------------------------------------------------------

REAL_TRACES = [
    ("data/maxdiff-fromOrig/smb_SMIA20111010-one-rigid1_maxdiff-100.pcap", "nbss", 25),
    ("data/wo-gt/cotp_uulm-vs-1_maxdiff-valcom-100.pcapng", "tpkt", 25),
    ("data/maxdiff-fromOrig/dhcp_SMIA2011101X-filtered_maxdiff-100.pcap", "dhcp", 15),
    ("data/maxdiff-fromOrig/dns_ictf2010-new_maxdiff-100.pcap", "dns", 15),
    ("data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap", "ntp", 15),
    ("data/maxdiff-fromOrig/nbns_SMIA20111010-one_maxdiff-100.pcap", "nbns", 15),
]


@pytest.mark.parametrize("rel_path,expected_proto,slice_count", REAL_TRACES)
def test_real_trace_top_layer_alignment(
    tmp_path: Path, rel_path: str, expected_proto: str, slice_count: int
) -> None:
    """Verify real benchmark traces align under TOP_LAYER (-1) against raw tshark output."""
    src_pcap = PROJECT_ROOT / rel_path
    if not src_pcap.is_file():
        pytest.skip(f"Real trace not available: {src_pcap}")

    sliced = tmp_path / f"slice_{src_pcap.stem}.pcap"
    wrpcap(str(sliced), rdpcap(str(src_pcap), count=slice_count))
    _assert_full_alignment_with_oracle(
        sliced,
        TOP_LAYER,
        expected_protocol_name=expected_proto,
        check_transport_oracle=True,
        check_jsonraw_tuples=True,
    )
