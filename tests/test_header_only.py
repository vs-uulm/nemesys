"""
Comprehensive unit and integration tests for the isolated header-only analysis path
(L2-L4 via Scapy + tshark header-only dissection + CLI/pipeline wiring).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pytest
import scapy.all as scapy
from scapy.layers.inet import ICMP, IP, IPOption_NOP, IPOption_RR, TCP, UDP
from scapy.layers.inet6 import IPv6
from scapy.layers.l2 import ARP, Dot1Q, Ether

from nemere.alignment.pipeline import build_nemetyl_run_title
from nemere.core.cli import build_argument_parser
from nemere.core.evaluationHelpers import CachedDistances, StartupFilecheck
from nemere.core.headerOnlyEvaluation import HeaderOnlyCachedDistances
from nemere.core.headerOnlyLoader import (
    HEADER_ONLY_LAYERS,
    HeaderOnlyPCAPImporter,
    HeaderOnlySpecimenLoader,
)
from nemere.core.loader import SpecimenLoader
from nemere.core.message import L2NetworkMessage, L3NetworkMessage, L4NetworkMessage
from nemere.core.pcapImporter import (
    ImportException,
    LINK_LAYER,
    NETWORK_LAYER,
    PCAPImporter,
    RAW_LAYER,
    TOP_LAYER,
    TRANSPORT_LAYER,
)
from nemere.inference.nemeftrPipeline import build_nemeftr_run_title
from nemere.inference.pipeline import (
    build_titles,
    run_cached_pipeline,
    run_direct_segmentation,
)
from nemere.validation.dissectorMatcher import BaseDissectorMatcher, MessageComparator
from nemere.validation.headerOnlyDissection import (
    HeaderOnlyDissectedMessage,
    HeaderOnlyDissectionHandler,
    HeaderOnlyMessageComparator,
)
from nemere.validation.tsharkParser import Frame, Layer, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DHCP_PCAP = PROJECT_ROOT / "data" / "deduped-orig" / "dhcp_SMIA2011101X_deduped-100.pcap"
SMB_PCAP = PROJECT_ROOT / "data" / "deduped-orig" / "smb_SMIA20111010-one_deduped-100.pcap"
DNS_RAWIP_PCAP = PROJECT_ROOT / "data" / "deduped-orig" / "dns_ictf2010-new-deduped-100.pcap"


def _load_script_module(script_name: str):
    script_path = PROJECT_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic PCAP fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_tcp_pcap(tmp_path_factory) -> Path:
    """TCP packets covering empty-payload SYN with options, ACK, and PSH/ACK with HTTP payload."""
    tmp_dir = tmp_path_factory.mktemp("hdr_tcp")
    pcap_path = tmp_dir / "tcp_varied.pcap"
    pkts = [
        # SYN with MSS + NOP + WScale options (28 B TCP header, empty payload)
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / IP(src="10.0.0.1", dst="10.0.0.2", id=1)
        / TCP(sport=40001, dport=80, flags="S", seq=100, options=[("MSS", 1460), ("NOP", None), ("WScale", 7)]),
        # Plain ACK (20 B TCP header, empty payload)
        Ether(dst="66:77:88:99:aa:bb", src="00:11:22:33:44:55")
        / IP(src="10.0.0.2", dst="10.0.0.1", id=2)
        / TCP(sport=80, dport=40001, flags="A", seq=200, ack=101),
        # PSH/ACK with HTTP payload (20 B TCP header + 37 B HTTP payload)
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / IP(src="10.0.0.1", dst="10.0.0.2", id=3)
        / TCP(sport=40001, dport=80, flags="PA", seq=101, ack=201)
        / scapy.Raw(load=b"GET /index.html HTTP/1.1\r\nHost: x\r\n\r\n"),
        # PSH/ACK with TCP timestamp option (32 B TCP header + payload)
        Ether(dst="66:77:88:99:aa:bb", src="00:11:22:33:44:55")
        / IP(src="10.0.0.2", dst="10.0.0.1", id=4)
        / TCP(
            sport=80,
            dport=40001,
            flags="PA",
            seq=201,
            ack=138,
            options=[("NOP", None), ("NOP", None), ("Timestamp", (12345, 67890))],
        )
        / scapy.Raw(load=b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"),
    ]
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


@pytest.fixture(scope="module")
def synthetic_ipv4_options_pcap(tmp_path_factory) -> Path:
    """IPv4 packets with and without IP options + UDP payloads (and VLAN tag)."""
    tmp_dir = tmp_path_factory.mktemp("hdr_ipv4_opts")
    pcap_path = tmp_dir / "ipv4_options.pcap"
    pkts = [
        # Plain IPv4 (20 B) + UDP (8 B) + payload
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / IP(src="192.168.1.1", dst="192.168.1.2", id=10)
        / UDP(sport=5000, dport=53)
        / scapy.Raw(load=b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x03www\x04test\x00\x00\x01\x00\x01"),
        # IPv4 with 4-byte NOP options (24 B) + UDP (8 B) + payload
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / IP(
            src="192.168.1.3",
            dst="192.168.1.4",
            id=11,
            options=[IPOption_NOP(), IPOption_NOP(), IPOption_NOP(), IPOption_NOP()],
        )
        / UDP(sport=5001, dport=5353)
        / scapy.Raw(load=b"payload-bytes-should-be-omitted"),
        # VLAN-tagged Ethernet + IPv4 with Record Route option (28 B) + UDP
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / Dot1Q(vlan=42)
        / IP(
            src="192.168.1.5",
            dst="192.168.1.6",
            id=12,
            options=[IPOption_RR(length=7, pointer=4, routers=["10.1.1.1"]), IPOption_NOP()],
        )
        / UDP(sport=5002, dport=1234)
        / scapy.Raw(load=b"more-payload-bytes"),
    ]
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


@pytest.fixture(scope="module")
def synthetic_ipv6_pcap(tmp_path_factory) -> Path:
    """IPv6 + UDP packets."""
    tmp_dir = tmp_path_factory.mktemp("hdr_ipv6")
    pcap_path = tmp_dir / "ipv6_udp.pcap"
    pkts = [
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / IPv6(src="2001:db8::1", dst="2001:db8::2", hlim=64)
        / UDP(sport=10000 + i, dport=20000 + i)
        / scapy.Raw(load=f"ipv6-payload-{i:04d}".encode())
        for i in range(4)
    ]
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


@pytest.fixture(scope="module")
def synthetic_arp_pcap(tmp_path_factory) -> Path:
    """ARP packets over Ethernet (including Ethernet minimum-frame padding)."""
    tmp_dir = tmp_path_factory.mktemp("hdr_arp")
    pcap_path = tmp_dir / "arp.pcap"
    pkts = [
        Ether(dst="ff:ff:ff:ff:ff:ff", src="66:77:88:99:aa:bb")
        / ARP(op=1, hwsrc="66:77:88:99:aa:bb", psrc="10.0.0.1", pdst=f"10.0.0.{i + 2}")
        for i in range(4)
    ]
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


@pytest.fixture(scope="module")
def synthetic_icmp_pcap(tmp_path_factory) -> Path:
    """ICMP Echo Request/Reply packets."""
    tmp_dir = tmp_path_factory.mktemp("hdr_icmp")
    pcap_path = tmp_dir / "icmp.pcap"
    pkts = [
        Ether(dst="00:11:22:33:44:55", src="66:77:88:99:aa:bb")
        / IP(src="10.0.0.1", dst="10.0.0.2", id=100 + i)
        / ICMP(type=8, code=0, id=0x1234, seq=i + 1)
        / scapy.Raw(load=b"abcdef0123456789")
        for i in range(4)
    ]
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


@pytest.fixture(scope="module")
def small_dhcp_pcap(tmp_path_factory) -> Path:
    """15-packet slice of the VLAN-tagged DHCP trace for fast end-to-end tests."""
    if not DHCP_PCAP.is_file():
        pytest.skip(f"Test PCAP not available: {DHCP_PCAP}")
    tmp_dir = tmp_path_factory.mktemp("dhcp_slice")
    pcap_path = tmp_dir / "dhcp_slice_15.pcap"
    pkts = scapy.rdpcap(str(DHCP_PCAP), count=15)
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


@pytest.fixture(scope="module")
def small_dns_rawip_pcap(tmp_path_factory) -> Path:
    """10-packet slice of the RAW_IP DNS trace."""
    if not DNS_RAWIP_PCAP.is_file():
        pytest.skip(f"Test PCAP not available: {DNS_RAWIP_PCAP}")
    tmp_dir = tmp_path_factory.mktemp("dns_rawip_slice")
    pcap_path = tmp_dir / "dns_rawip_10.pcap"
    pkts = scapy.rdpcap(str(DNS_RAWIP_PCAP), count=10)
    scapy.wrpcap(str(pcap_path), pkts)
    return pcap_path


# ---------------------------------------------------------------------------
# 1. HeaderOnlyPCAPImporter & HeaderOnlySpecimenLoader tests
# ---------------------------------------------------------------------------


def test_header_only_importer_layer_validation(synthetic_tcp_pcap):
    assert HEADER_ONLY_LAYERS == (RAW_LAYER, LINK_LAYER, NETWORK_LAYER)
    for bad_layer in (0, TRANSPORT_LAYER, TOP_LAYER, -2, 5):
        with pytest.raises(ValueError, match="header-only"):
            HeaderOnlyPCAPImporter.read_messages_and_raw(str(synthetic_tcp_pcap), importLayer=bad_layer)
        with pytest.raises(ValueError, match="header-only"):
            HeaderOnlySpecimenLoader(str(synthetic_tcp_pcap), layer=bad_layer)


def test_header_only_loader_tcp_headers_and_raw_preservation(synthetic_tcp_pcap):
    # Layer 1 (Ethernet): 14 bytes strictly
    l2_spec = HeaderOnlySpecimenLoader(str(synthetic_tcp_pcap), layer=RAW_LAYER)
    assert len(l2_spec.message_pool) == 4
    for msg, raw in l2_spec.message_pool.items():
        assert isinstance(msg, L2NetworkMessage)
        assert len(msg.data) == 14
        # RawMessage still holds the complete Ethernet frame (>= 54 B)
        assert len(raw.data) >= 54

    # Layer 2 (IPv4): 20 bytes strictly
    l3_spec = HeaderOnlySpecimenLoader(str(synthetic_tcp_pcap), layer=LINK_LAYER)
    assert len(l3_spec.message_pool) == 4
    for msg in l3_spec.message_pool:
        assert isinstance(msg, L3NetworkMessage)
        assert len(msg.data) == 20

    # Layer 3 (TCP): exact header lengths including options, keeping empty-payload SYN/ACK packets
    l4_spec = HeaderOnlySpecimenLoader(str(synthetic_tcp_pcap), layer=NETWORK_LAYER)
    assert len(l4_spec.message_pool) == 4
    lengths = sorted(len(msg.data) for msg in l4_spec.message_pool)
    assert lengths == [20, 20, 28, 32]
    for msg in l4_spec.message_pool:
        assert isinstance(msg, L4NetworkMessage)
        assert b"GET /index.html" not in msg.data
        assert b"HTTP/1.1 200 OK" not in msg.data


def test_header_only_loader_ipv4_options_and_vlan(synthetic_ipv4_options_pcap):
    l2_spec = HeaderOnlySpecimenLoader(str(synthetic_ipv4_options_pcap), layer=RAW_LAYER)
    assert [len(m.data) for m in l2_spec.message_pool] == [14, 14, 14]

    l3_spec = HeaderOnlySpecimenLoader(str(synthetic_ipv4_options_pcap), layer=LINK_LAYER)
    assert sorted(len(m.data) for m in l3_spec.message_pool) == [20, 24, 28]
    for msg in l3_spec.message_pool:
        assert b"payload-bytes" not in msg.data

    l4_spec = HeaderOnlySpecimenLoader(str(synthetic_ipv4_options_pcap), layer=NETWORK_LAYER)
    assert [len(m.data) for m in l4_spec.message_pool] == [8, 8, 8]


def test_header_only_loader_ipv6_arp_icmp(synthetic_ipv6_pcap, synthetic_arp_pcap, synthetic_icmp_pcap):
    # IPv6 + UDP
    ipv6_l3 = HeaderOnlySpecimenLoader(str(synthetic_ipv6_pcap), layer=LINK_LAYER)
    assert len(ipv6_l3.message_pool) == 4
    assert all(len(m.data) == 40 for m in ipv6_l3.message_pool)

    ipv6_l4 = HeaderOnlySpecimenLoader(str(synthetic_ipv6_pcap), layer=NETWORK_LAYER)
    assert len(ipv6_l4.message_pool) == 4
    assert all(len(m.data) == 8 for m in ipv6_l4.message_pool)

    # ARP
    arp_l3 = HeaderOnlySpecimenLoader(str(synthetic_arp_pcap), layer=LINK_LAYER)
    assert len(arp_l3.message_pool) == 4
    assert all(len(m.data) == 28 for m in arp_l3.message_pool)

    # ICMP
    icmp_l4 = HeaderOnlySpecimenLoader(str(synthetic_icmp_pcap), layer=NETWORK_LAYER)
    assert len(icmp_l4.message_pool) == 4
    assert all(len(m.data) == 24 for m in icmp_l4.message_pool)  # 8 B ICMP hdr + 16 B ICMP data


def test_header_only_loader_raw_ip_trace(small_dns_rawip_pcap):
    # RAW_IP has no L2 header: layer 1 extracts IPv4 header (20 B)
    l1_spec = HeaderOnlySpecimenLoader(str(small_dns_rawip_pcap), layer=RAW_LAYER)
    assert len(l1_spec.message_pool) > 0
    assert all(isinstance(m, L3NetworkMessage) and len(m.data) == 20 for m in l1_spec.message_pool)

    # Layer 2 expects L2 encapsulation -> ImportException on RAW_IP
    with pytest.raises(ImportException):
        HeaderOnlySpecimenLoader(str(small_dns_rawip_pcap), layer=LINK_LAYER)

    # Layer 3 extracts UDP header (8 B)
    l3_spec = HeaderOnlySpecimenLoader(str(small_dns_rawip_pcap), layer=NETWORK_LAYER)
    assert len(l3_spec.message_pool) > 0
    assert all(isinstance(m, L4NetworkMessage) and len(m.data) == 8 for m in l3_spec.message_pool)


def test_standard_pcap_importer_unaffected(synthetic_tcp_pcap):
    """Standard PCAPImporter still includes encapsulated payloads as before."""
    msgs, _raws, _linktype = PCAPImporter.read_messages_and_raw(str(synthetic_tcp_pcap), importLayer=LINK_LAYER)
    # Full IP packets (including TCP header + HTTP payload) are > 20 bytes
    assert all(len(m.data) >= 40 for m in msgs)
    assert any(b"GET /index.html" in m.data for m in msgs)


# ---------------------------------------------------------------------------
# 2. HeaderOnlyDissectedMessage, Handler & MessageComparator tests
# ---------------------------------------------------------------------------


def test_frame_flatten_layers_does_not_mutate_layer_subfields():
    """Verify our defensive shallow copy in Frame.flatten_layers() avoids mutating layer.subfields."""
    f1 = Field(
        name="udp.srcport", interpretation="", subfields=[], supplement=None,
        raw="0035", offset=34, length=2, value3=0, value4=0,
    )
    f_rest = Field(
        name="udp.dstport", interpretation="", subfields=[], supplement=None,
        raw="00350012abcd", offset=36, length=6, value3=0, value4=0,
    )
    f2 = Field(
        name="udp.payload", interpretation="", subfields=[], supplement=None,
        raw="00" * 10, offset=42, length=10, value3=0, value4=0,
    )
    udp_layer = Field(
        name="udp", interpretation="", subfields=[f1, f_rest, f2], supplement=None,
        raw="00" * 8, offset=34, length=8, value3=0, value4=0,
    )
    dns_f1 = Field(
        name="dns.id", interpretation="", subfields=[], supplement=None,
        raw="1234", offset=42, length=2, value3=0, value4=0,
    )
    dns_f2 = Field(
        name="dns.flags", interpretation="", subfields=[], supplement=None,
        raw="00" * 8, offset=44, length=8, value3=0, value4=0,
    )
    dns_layer = Field(
        name="dns", interpretation="", subfields=[dns_f1, dns_f2], supplement=None,
        raw="00" * 10, offset=42, length=10, value3=0, value4=0,
    )
    frame = Frame(
        raw="00" * 52,
        protocol_stack=["eth", "ip", "udp", "dns"],
        metadata={"frame.len": "52", "frame.number": "1"},
        layers=[udp_layer, dns_layer],
        json=[],
    )
    original_subfields = list(udp_layer.subfields)
    flattened = list(frame.flatten_layers())
    assert udp_layer.subfields == original_subfields
    assert any(f.name == "udp.srcport" for f in flattened)
    assert any(f.name == "dns.id" for f in flattened)
    assert not any(f.name == "udp.payload" for f in flattened)


@pytest.mark.parametrize(
    "layer,expected_proto,forbidden_prefixes",
    [
        (RAW_LAYER, "eth", ("ip.", "tcp.", "http.")),
        (LINK_LAYER, "ip", ("eth.", "tcp.", "http.")),
        (NETWORK_LAYER, "tcp", ("eth.", "ip.", "http.", "tcp.payload", "tcp.segment_data")),
    ],
)
def test_header_only_dissection_strictly_target_layer_tcp(
    synthetic_tcp_pcap, layer, expected_proto, forbidden_prefixes
):
    specimens = HeaderOnlySpecimenLoader(str(synthetic_tcp_pcap), layer=layer)
    comparator = HeaderOnlyMessageComparator(specimens, layer=layer)

    assert len(comparator.parsed_messages) == len(specimens.message_pool)
    for msg, raw in specimens.message_pool.items():
        dissection = comparator.parsed_messages[raw]
        assert isinstance(dissection, HeaderOnlyDissectedMessage)
        assert dissection.protocolname == expected_proto
        assert len(dissection.protocolbytes) == len(msg.data) * 2
        dissected_bytes = "".join(f.raw for f in dissection.flattened_layers if f.raw is not None)
        assert dissected_bytes == dissection.protocolbytes
        assert dissection.protocolbytes == msg.data.hex()

        field_names = dissection.get_field_names()
        assert len(field_names) > 0
        for fname in field_names:
            for forbidden in forbidden_prefixes:
                assert not fname.startswith(forbidden), f"Unexpected field {fname} in layer {layer}"

        # Total field lengths must exactly cover the header bytes
        assert sum(length for _name, length in dissection.get_field_sequence()) == len(msg.data)


def test_header_only_dissection_ipv4_options_ipv6_arp_icmp(
    synthetic_ipv4_options_pcap, synthetic_ipv6_pcap, synthetic_arp_pcap, synthetic_icmp_pcap
):
    # IPv4 with options + VLAN
    for layer, proto in ((RAW_LAYER, "eth"), (LINK_LAYER, "ip"), (NETWORK_LAYER, "udp")):
        spec = HeaderOnlySpecimenLoader(str(synthetic_ipv4_options_pcap), layer=layer)
        comp = HeaderOnlyMessageComparator(spec, layer=layer)
        for msg, raw in spec.message_pool.items():
            dis = comp.parsed_messages[raw]
            assert dis.protocolname == proto
            assert dis.protocolbytes == msg.data.hex()
            assert sum(l for _, l in dis.get_field_sequence()) == len(msg.data)

    # IPv6 + UDP
    for layer, proto in ((LINK_LAYER, "ipv6"), (NETWORK_LAYER, "udp")):
        spec = HeaderOnlySpecimenLoader(str(synthetic_ipv6_pcap), layer=layer)
        comp = HeaderOnlyMessageComparator(spec, layer=layer)
        for msg, raw in spec.message_pool.items():
            dis = comp.parsed_messages[raw]
            assert dis.protocolname == proto
            assert dis.protocolbytes == msg.data.hex()
            assert sum(l for _, l in dis.get_field_sequence()) == len(msg.data)

    # ARP
    arp_spec = HeaderOnlySpecimenLoader(str(synthetic_arp_pcap), layer=LINK_LAYER)
    arp_comp = HeaderOnlyMessageComparator(arp_spec, layer=LINK_LAYER)
    for msg, raw in arp_spec.message_pool.items():
        dis = arp_comp.parsed_messages[raw]
        assert dis.protocolname == "arp"
        assert dis.protocolbytes == msg.data.hex()
        assert sum(l for _, l in dis.get_field_sequence()) == len(msg.data)

    # ICMP
    icmp_spec = HeaderOnlySpecimenLoader(str(synthetic_icmp_pcap), layer=NETWORK_LAYER)
    icmp_comp = HeaderOnlyMessageComparator(icmp_spec, layer=NETWORK_LAYER)
    for msg, raw in icmp_spec.message_pool.items():
        dis = icmp_comp.parsed_messages[raw]
        assert dis.protocolname == "icmp"
        assert dis.protocolbytes == msg.data.hex()
        assert sum(l for _, l in dis.get_field_sequence()) == len(msg.data)


def test_header_only_dissection_raw_ip_dns(small_dns_rawip_pcap):
    for layer, expected_proto, expected_len in (
        (RAW_LAYER, "ip", 20),
        (NETWORK_LAYER, "udp", 8),
    ):
        spec = HeaderOnlySpecimenLoader(str(small_dns_rawip_pcap), layer=layer)
        comp = HeaderOnlyMessageComparator(spec, layer=layer)
        for msg, raw in spec.message_pool.items():
            dis = comp.parsed_messages[raw]
            assert dis.protocolname == expected_proto
            assert len(msg.data) == expected_len
            assert dis.protocolbytes == msg.data.hex()
            assert not any(f.startswith("dns.") for f in dis.get_field_names())


def test_header_only_comparator_guardrails(synthetic_tcp_pcap):
    assert HeaderOnlyDissectionHandler._allow_raw_fallback is False

    spec_l3 = HeaderOnlySpecimenLoader(str(synthetic_tcp_pcap), layer=LINK_LAYER)

    # dissectOneshot=False is rejected
    with pytest.raises(NotImplementedError, match="dissectOneshot=True"):
        HeaderOnlyMessageComparator(spec_l3, layer=LINK_LAYER, dissectOneshot=False)

    # Mismatched layer is rejected
    with pytest.raises(ValueError, match="must match specimens.layer"):
        HeaderOnlyMessageComparator(spec_l3, layer=NETWORK_LAYER)

    # Default layer=None inherits specimens.layer
    comp_default = HeaderOnlyMessageComparator(spec_l3)
    assert comp_default._targetlayer == LINK_LAYER

    # Pairing standard full-payload SpecimenLoader with HeaderOnlyMessageComparator raises length mismatch
    full_spec = SpecimenLoader(str(synthetic_tcp_pcap), layer=LINK_LAYER)
    with pytest.raises(ValueError, match="Header-only length mismatch"):
        HeaderOnlyMessageComparator(full_spec, layer=LINK_LAYER)


# ---------------------------------------------------------------------------
# 3. HeaderOnlyCachedDistances & Pipeline Integration tests
# ---------------------------------------------------------------------------


def test_header_only_cached_distances_cache_isolation(small_dhcp_pcap):
    std_gt = CachedDistances(str(small_dhcp_pcap), "value", layer=LINK_LAYER)
    std_gt.dissect_groundtruth = True
    hdr_gt = HeaderOnlyCachedDistances(str(small_dhcp_pcap), "value", layer=LINK_LAYER)
    hdr_gt.dissect_groundtruth = True

    std_nogt = CachedDistances(str(small_dhcp_pcap), "value", layer=LINK_LAYER)
    std_nogt.dissect_groundtruth = False
    hdr_nogt = HeaderOnlyCachedDistances(str(small_dhcp_pcap), "value", layer=LINK_LAYER)
    hdr_nogt.dissect_groundtruth = False

    assert std_gt._cache_prefix() == "cache-dc"
    assert hdr_gt._cache_prefix() == "cache-dc-headeronly"
    assert std_nogt._cache_prefix() == "cache-dc-nogt"
    assert hdr_nogt._cache_prefix() == "cache-dc-headeronly-nogt"


def test_header_only_run_title_builders():
    inf_std, ref_std = build_titles("nemesys", 0.9, "original", header_only=False)
    inf_hdr, ref_hdr = build_titles("nemesys", 0.9, "original", header_only=True)
    assert inf_std == inf_hdr == "nemesys-s0.9"
    assert ref_std == "nemesys-s0.9_original-refined"
    assert ref_hdr == "nemesys-s0.9_original-refined-headeronly"

    assert build_nemetyl_run_title("nemesys", 0.9, "base", header_only=True).endswith("_headeronly")
    assert not build_nemetyl_run_title("nemesys", 0.9, "base", header_only=False).endswith("_headeronly")

    assert build_nemeftr_run_title("cluster", "nemesys", 0.9, "base", header_only=True).endswith("_headeronly")
    assert not build_nemeftr_run_title("cluster", "nemesys", 0.9, "base", header_only=False).endswith("_headeronly")


@pytest.mark.parametrize("layer", [RAW_LAYER, LINK_LAYER, NETWORK_LAYER])
def test_header_only_direct_segmentation_and_fms(small_dhcp_pcap, layer):
    """End-to-end segmentation, FMS scoring, and field_overlap across L2, L3, and L4 headers."""
    specimens = HeaderOnlySpecimenLoader(str(small_dhcp_pcap), layer=layer)
    comparator = HeaderOnlyMessageComparator(specimens, layer=layer, failOnUndissectable=False)

    direct = run_direct_segmentation(
        specimens,
        analyzer="bcdg",
        sigma=0.6,
        refinement="original",
    )
    assert len(direct.refined_messages) == len(specimens.message_pool)

    fms_map = BaseDissectorMatcher.segment_list_fms(comparator, direct.refined_messages)
    assert len(fms_map) == len(specimens.message_pool)
    for msg, quality in fms_map.items():
        assert 0.0 <= quality.score <= 1.0

    # Verify field_overlap and lookup_field work cleanly on header-only segments
    first_seg = direct.refined_messages[0][0]
    ratio, _idx, start, end = comparator.field_overlap(first_seg)
    assert 0.0 <= ratio <= 1.0
    assert start <= end
    _mtype, fname, _ftype = comparator.lookup_field(first_seg)
    assert isinstance(fname, str)


def test_header_only_cached_pipeline_end_to_end(small_dhcp_pcap, tmp_path):
    """End-to-end run_cached_pipeline with header_only=True (without touching global cache)."""
    fc = StartupFilecheck(str(small_dhcp_pcap), reportFullPath=str(tmp_path))
    result = run_cached_pipeline(
        str(small_dhcp_pcap),
        fc,
        tokenizer="nemesys",
        sigma=0.6,
        layer=LINK_LAYER,
        refinement="original",
        dissect_groundtruth=True,
        disable_cache=True,
        header_only=True,
    )
    assert isinstance(result.from_cache, HeaderOnlyCachedDistances)
    assert isinstance(result.specimens, HeaderOnlySpecimenLoader)
    assert isinstance(result.comparator, HeaderOnlyMessageComparator)
    assert result.refinement_title.endswith("-headeronly")
    assert all(len(m.data) == 20 for m in result.specimens.message_pool)

    fms_map = BaseDissectorMatcher.segment_list_fms(result.comparator, result.refined_messages)
    assert len(fms_map) == len(result.specimens.message_pool)


# ---------------------------------------------------------------------------
# 4. CLI wiring & smoke tests
# ---------------------------------------------------------------------------


def test_cli_parsers_expose_header_only_flag():
    # Core shared parser builder
    base_parser = build_argument_parser("test", header_only=True)
    base_args = base_parser.parse_args(["--header-only", "dummy.pcap"])
    assert base_args.header_only is True
    assert base_parser.parse_args(["dummy.pcap"]).header_only is False

    # nemesys.py
    nemesys_mod = _load_script_module("nemesys.py")
    ns_args = nemesys_mod.build_parser().parse_args(["--header-only", "-l", "2", "dummy.pcap"])
    assert ns_args.header_only is True
    assert ns_args.layer == 2

    # nemesys_eval.py (all 3 subcommands)
    nemesys_eval_mod = _load_script_module("nemesys_eval.py")
    for subcmd in ("full", "direct", "deviation-plot"):
        args = nemesys_eval_mod.build_parser().parse_args([subcmd, "--header-only", "-l", "2", "dummy.pcap"])
        assert args.header_only is True

    # nemetyl.py
    nemetyl_mod = _load_script_module("nemetyl.py")
    nt_args = nemetyl_mod.build_parser().parse_args(["--header-only", "-l", "2", "dummy.pcap"])
    assert nt_args.header_only is True

    # nemetyl_eval.py (both subcommands)
    nemetyl_eval_mod = _load_script_module("nemetyl_eval.py")
    for subcmd in ("full", "meta-merge"):
        args = nemetyl_eval_mod.build_parser().parse_args([subcmd, "--header-only", "-l", "2", "dummy.pcap"])
        assert args.header_only is True

    # nemeftr.py
    nemeftr_mod = _load_script_module("nemeftr.py")
    nf_args = nemeftr_mod.build_parser().parse_args(["--header-only", "-l", "2", "dummy.pcap"])
    assert nf_args.header_only is True

    # nemeftr_eval.py (all 5 subcommands)
    nemeftr_eval_mod = _load_script_module("nemeftr_eval.py")
    for subcmd in ("cluster", "cluster-eps", "true-fields", "true-fields-eps", "visualize"):
        args = nemeftr_eval_mod.build_parser().parse_args([subcmd, "--header-only", "-l", "2", "dummy.pcap"])
        assert args.header_only is True


def test_cli_smoke_nemesys_and_nemesys_eval_header_only(small_dhcp_pcap, tmp_path):
    nemesys_mod = _load_script_module("nemesys.py")
    out_prod = tmp_path / "nemesys_prod"
    rc = nemesys_mod.main([
        "--header-only",
        "-l", "2",
        "-f", "original",
        "--no-tikz",
        "-o", str(out_prod),
        str(small_dhcp_pcap),
    ])
    assert rc == 0

    nemesys_eval_mod = _load_script_module("nemesys_eval.py")
    out_direct = tmp_path / "nemesys_eval_direct"
    rc = nemesys_eval_mod.main([
        "direct",
        "--header-only",
        "-l", "2",
        "-f", "original",
        "--no-plot",
        "-o", str(out_direct),
        str(small_dhcp_pcap),
    ])
    assert rc == 0
    assert any("headeronly" in p.name for p in out_direct.iterdir())

    out_full = tmp_path / "nemesys_eval_full"
    rc = nemesys_eval_mod.main([
        "full",
        "--header-only",
        "-l", "2",
        "-f", "original",
        "--no-cache",
        "-o", str(out_full),
        str(small_dhcp_pcap),
    ])
    assert rc == 0
    assert any("headeronly" in p.name for p in out_full.iterdir())
