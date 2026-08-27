"""Unit tests for nemere.core.capture."""

from pathlib import Path

import pytest
from scapy.all import IP, TCP, UDP, Raw, wrpcap

from nemere.core.capture import PcapLoader


@pytest.fixture
def sample_pcap_file(tmp_path: Path) -> Path:
    """Generates a temporary dummy PCAP file with 3 packets."""
    pcap_path = tmp_path / "test_sample.pcap"

    pkt1 = IP(src="192.168.1.10", dst="192.168.1.20") / TCP(sport=1234, dport=80) / Raw(load=b"GET / HTTP/1.1\r\n")
    pkt2 = IP(src="192.168.1.20", dst="192.168.1.10") / TCP(sport=80, dport=1234) / Raw(load=b"HTTP/1.1 200 OK\r\n")
    pkt3 = IP(src="10.0.0.1", dst="10.0.0.2") / UDP(sport=53, dport=53) / Raw(load=b"\x00\x01\x02\x03")

    wrpcap(str(pcap_path), [pkt1, pkt2, pkt3])
    return pcap_path


class TestPcapLoader:
    def test_load_pcap_payload_only(self, sample_pcap_file: Path) -> None:
        messages = PcapLoader.load_pcap(sample_pcap_file, payload_only=True)

        assert len(messages) == 3
        assert messages[0].data == b"GET / HTTP/1.1\r\n"
        assert messages[0].source == "192.168.1.10"
        assert messages[0].destination == "192.168.1.20"

        assert messages[1].data == b"HTTP/1.1 200 OK\r\n"
        assert messages[2].data == b"\x00\x01\x02\x03"

    def test_load_pcap_full_frame(self, sample_pcap_file: Path) -> None:
        messages = PcapLoader.load_pcap(sample_pcap_file, payload_only=False)

        assert len(messages) == 3
        # Full frame should be larger than payload
        assert len(messages[0].data) > len(b"GET / HTTP/1.1\r\n")

    def test_load_pcap_max_packets(self, sample_pcap_file: Path) -> None:
        messages = PcapLoader.load_pcap(sample_pcap_file, max_packets=2)
        assert len(messages) == 2

    def test_file_not_found(self, tmp_path: Path) -> None:
        non_existent = tmp_path / "missing.pcap"
        with pytest.raises(FileNotFoundError, match="Capture file not found"):
            PcapLoader.load_pcap(non_existent)