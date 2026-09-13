"""Unit tests for Netzob message compatibility shims."""

import pytest
from scapy.all import Ether, IP, UDP, Raw, wrpcap
import itertools
from pathlib import Path
from nemere.core.message import L2NetworkMessage, L4NetworkMessage
from nemere.core.symbol import Field, Symbol
from nemere.core.pcap_importer import PCAPImporter, RAW_LAYER, LINK_LAYER, NETWORK_LAYER, TRANSPORT_LAYER


def test_l2_network_message_compat() -> None:
    msg = L2NetworkMessage(data=b"\x01\x02\x03", date=100.5, source="AA:BB:CC", destination="DD:EE:FF")

    # Test Netzob property accessors
    assert msg.message == b"\x01\x02\x03"
    assert msg.date == 100.5
    assert len(msg) == 3
    assert "AA:BB:CC" in msg.abstract()

    # Test mutation via legacy setter
    msg.message = b"\x04\x05"
    assert len(msg) == 2


def test_l4_network_message_compat() -> None:
    msg = L4NetworkMessage(
        data=b"GET / HTTP/1.1",
        date=200.0,
        source="192.168.1.1",
        destination="192.168.1.2",
        source_port=1234,
        destination_port=80,
    )

    assert msg.message == b"GET / HTTP/1.1"
    assert msg.source_port == 1234
    assert msg.destination_port == 80
    assert "192.168.1.1:1234" in msg.abstract()


class TestAbstractFieldCompat:
    """Test requirement about distinct instances of Field."""

    def test_distinct_field_instances(self) -> None:
        afs = [Field(name="NEMESYS") for _ in range(5)]
        for afA, afB in itertools.combinations(afs, 2):
            assert afA is not afB


class TestSymbolCompat:
    """Test requirement about hashability / unique IDs of Symbol."""

    def test_symbol_unique_ids(self) -> None:
        symbols = [Symbol(fields=[], messages=[], name="NEMESYS") for _ in range(5)]
        for symA, symB in itertools.combinations(symbols, 2):
            assert symA.id != symB.id
            assert id(symA) != id(symB)


@pytest.fixture
def udp_pcap_fixture(tmp_path: Path):
    """Generates an in-house synthetic UDP PCAP file for multi-layer import testing."""
    pcap_path = tmp_path / "test_import_udp.pcap"
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="127.0.0.1", dst="127.0.0.1")
        / UDP(sport=57831, dport=4242)
        / Raw(load=b"NEMESYS_TEST_PAYLOAD#12345")
    )
    wrpcap(str(pcap_path), [pkt])
    return pcap_path, pkt

class TestPCAPImporterCompat:
    """
    Test import from PCAP file across layers 1..4 ensuring correct payload boundaries.
    """
    def test_layer1_raw_frame(self, udp_pcap_fixture) -> None:
        pcap_path, pkt = udp_pcap_fixture
        messages = PCAPImporter.readFile(pcap_path, importLayer=RAW_LAYER).values()
        assert messages[0].data == bytes(pkt)

    def test_layer2_ethernet_payload(self, udp_pcap_fixture) -> None:
        pcap_path, pkt = udp_pcap_fixture
        messages = PCAPImporter.readFile(pcap_path, importLayer=LINK_LAYER).values()
        assert messages[0].data == bytes(pkt[IP])

    def test_layer3_ip_payload(self, udp_pcap_fixture) -> None:
        pcap_path, pkt = udp_pcap_fixture
        messages = PCAPImporter.readFile(pcap_path, importLayer=NETWORK_LAYER).values()
        assert messages[0].data == bytes(pkt[UDP])

    def test_layer4_udp_payload(self, udp_pcap_fixture) -> None:
        pcap_path, pkt = udp_pcap_fixture
        messages = PCAPImporter.readFile(pcap_path, importLayer=TRANSPORT_LAYER).values()
        assert messages[0].data == b"NEMESYS_TEST_PAYLOAD#12345"
