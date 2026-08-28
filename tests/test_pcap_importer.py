"""Unit tests for the pcapy-ng PCAPImporter drop-in replacement."""

from pathlib import Path
import pytest
from scapy.all import wrpcap, Ether, IP, TCP, UDP, Raw

from nemere.core.pcap_importer import PCAPImporter, TRANSPORT_LAYER, NETWORK_LAYER, LINK_LAYER, RAW_LAYER


def test_pcap_importer_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pcap"
    with pytest.raises(FileNotFoundError):
        PCAPImporter.readFile(missing)


def test_pcap_importer_empty_pcap(tmp_path: Path) -> None:
    """Test reading an empty PCAP file."""
    empty_pcap = tmp_path / "empty.pcap"
    # Create an empty pcap by wrapping an empty list
    wrpcap(str(empty_pcap), [])

    result = PCAPImporter.readFile(empty_pcap)
    assert len(result) == 0


def test_pcap_importer_layer_validation(tmp_path: Path) -> None:
    """Test that invalid layer values raise appropriate exceptions."""
    # Create a simple PCAP file for testing
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
        / TCP(sport=80, dport=12345)
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    # Test invalid layer values for each defined constant
    for layer_name in ['RAW_LAYER', 'LINK_LAYER']:
        invalid_layer = 6
        with pytest.raises(Exception, match=f"Unsupported importLayer: {invalid_layer}. Must be 1, 2, 3, or 4."):
            PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=invalid_layer)


def test_pcap_importer_single_packet(tmp_path: Path) -> None:
    """Test importing a single packet and verifying message properties."""
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
        / TCP(sport=80, dport=12345)
        / Raw(load="DummyAppPayloadData")
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    # Test L4 import (transport layer - just the payload)
    l4_vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=TRANSPORT_LAYER)

    assert len(l4_vec) == 1
    msg = l4_vec[0]
    assert isinstance(msg, bytes) or hasattr(msg, 'data')


def test_pcap_importer_single_empty_packet(tmp_path: Path) -> None:
    """Test importing a single packet and verifying message properties."""
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
        / TCP(sport=80, dport=12345)
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    # Test L4 import (transport layer - just the payload)
    l4_vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=TRANSPORT_LAYER)

    assert len(l4_vec) == 0


def test_pcap_importer_multiple_packets(tmp_path: Path) -> None:
    """Test importing multiple packets and verifying order preservation."""
    pkt1 = (
        Ether(src="AA:BB:CC:DD:EE:FF", dst="11:22:33:44:55:66")
        / IP(src="192.168.1.100", dst="192.168.1.200")
        / TCP(sport=50000, dport=80)
    )

    pkt2 = (
        Ether(src="AA:BB:CC:DD:EE:FF", dst="11:22:33:44:55:66")
        / IP(src="192.168.1.200", dst="192.168.1.100")
        / UDP(sport=1234, dport=5678)
    )

    wrpcap(str(tmp_path / "multi.pcap"), [pkt1, pkt2])

    # Test L2 import (full frame)
    l2_vec = PCAPImporter.readFile(tmp_path / "multi.pcap", importLayer=2)
    assert len(l2_vec) == 2

    # Verify packet order is preserved
    msg1 = l2_vec[0]
    msg2 = l2_vec[1]
    assert msg1.data[:6] != msg2.data[:6]  # Different source MACs


def test_vector_iteration_and_slicing(tmp_path: Path) -> None:
    """Test Vector class iteration and slicing functionality."""
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=3)
    assert len(vec) == 1

    # Test iteration
    count = 0
    for msg in vec:
        count += 1
    assert count == 1

    # Test slicing
    sliced = vec[:1]
    assert len(sliced) == 1


def test_vector_values_method(tmp_path: Path) -> None:
    """Test Vector.values() method."""
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=3)
    values = list(vec.values())
    assert len(values) == len(vec)


def test_pcap_importer_layer_type_compliance(tmp_path: Path) -> None:
    """Test that imported messages match expected layer types."""
    # Import valid packets at different layers
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
        / TCP(sport=80, dport=12345)
        / Raw(load="DummyAppPayloadData")
    )
    wrpcap(str(tmp_path / "layer_test.pcap"), [pkt])

    # Import at different layers should work
    for layer in [RAW_LAYER, LINK_LAYER, NETWORK_LAYER, TRANSPORT_LAYER]:
        vec = PCAPImporter.readFile(tmp_path / "layer_test.pcap", importLayer=layer)
        assert len(vec) == 1


def test_pcap_importer_timestamp_extraction(tmp_path: Path) -> None:
    """Test that timestamps are correctly extracted from packets."""
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=RAW_LAYER)
    assert len(vec) == 1

    # Timestamp should be non-negative float or default value
    msg = vec[0]
    assert isinstance(msg.timestamp, (int, float))


def test_pcap_importer_bytes_conversion(tmp_path: Path) -> None:
    """Test that payload data is correctly converted to bytes."""
    pkt = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.1", dst="192.168.1.2")
        / Raw(load=b"HTTP/1.1 GET /test\n")
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt])

    vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=NETWORK_LAYER)
    assert len(vec) == 1

    # Payload should be accessible as bytes
    msg = vec[0]
    if hasattr(msg, 'data'):
        assert isinstance(msg.data, (bytes, bytearray))


def test_pcap_importer_layer_order(tmp_path: Path) -> None:
    """Test consistency of layer ordering in import results."""
    pkt1 = (
        Ether(src="AA:BB", dst="CC:DD")
        / IP(src="1.1.1.1", dst="2.2.2.2")
        / TCP(sport=8080, dport=4711)
        / Raw(load="DummyAppPayloadData1")
    )

    pkt2 = (
        Ether(src="EE:FF", dst="AA:BB")
        / IP(src="3.3.3.3", dst="4.4.4.4")
        / TCP(sport=4711, dport=8443)
        / Raw(load="DummyAppPayloadData2")
    )

    wrpcap(str(tmp_path / "order_test.pcap"), [pkt1, pkt2])

    # Import at different layers should return same number of packets
    l2_count = len(PCAPImporter.readFile(tmp_path / "order_test.pcap", importLayer=2))
    l3_count = len(PCAPImporter.readFile(tmp_path / "order_test.pcap", importLayer=3))
    l4_count = len(PCAPImporter.readFile(tmp_path / "order_test.pcap", importLayer=4))

    assert l2_count == 2
    assert l3_count == 2
    assert l4_count == 2


def test_pcap_importer_vector_len_method(tmp_path: Path) -> None:
    """Test Vector.__len__() method."""
    pkt = (
        Ether(src="00:00", dst="11:11")
        / IP(src="1.1", dst="2.2")
    )
    wrpcap(str(tmp_path / "test.pcap"), [pkt] * 3)  # Three identical packets

    vec = PCAPImporter.readFile(tmp_path / "test.pcap", importLayer=3)
    assert len(vec) == 3