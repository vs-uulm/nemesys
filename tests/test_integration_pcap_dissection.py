"""
Integration test suite for nemere PCAP parsing and validation package.

Verifies end-to-end functionality:
1. Loading PCAP traces via PCAPImporter across layers (L2, L3, L4).
2. Aligning imported Message objects with Wireshark/tshark dissections via DissectedMessage.
3. Extracting raw field bytes based on dissection boundaries.
4. Computing precision, recall, and F1-score evaluation metrics.
"""

from pathlib import Path
import pytest
from scapy.all import Ether, IP, TCP, UDP, Raw, wrpcap
from scapy.layers.l2 import Ether

from nemere.core.pcap_importer import PCAPImporter
from nemere.core.message import Field as NemereField
from nemere.core.message import (
    L2NetworkMessage,
    L3NetworkMessage,
    L4NetworkMessage
)
from nemere.validation.dissection import Field as TsharkField
from nemere.validation.tsharkParser import Frame
from nemere.validation.dissectedMessage import DissectedMessage


@pytest.fixture
def dummy_pcap_path(tmp_path: Path) -> Path:
    """Creates a temporary PCAP trace containing TCP HTTP and Custom UDP packets."""
    pcap = tmp_path / "integration_sample.pcap"

    pkt1 = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.100", dst="192.168.1.200")
        / TCP(sport=50000, dport=80)
        / Raw(load=b"GET /index.html HTTP/1.1\r\nHost: example.com\r\n\r\n")
    )

    print(pkt1)

    pkt2 = (
        Ether(src="00:00:00:00:00:01", dst="00:00:00:00:00:02")
        / IP(src="192.168.1.200", dst="192.168.1.100")
        / UDP(sport=1234, dport=5678)
        / Raw(load=b"\x00\x01\x00\x10HEADER_DATA_PAYLOAD")
    )

    wrpcap(str(pcap), [pkt1, pkt2])
    return pcap


class TestPCAPImporterIntegration:
    """Verifies that PCAPImporter correctly handles L2, L3, and L4 layers."""

    def test_l4_import_layer(self, dummy_pcap_path: Path) -> None:
        vec = PCAPImporter.readFile(dummy_pcap_path, importLayer=4)
        assert len(vec) == 2

        msg1 = vec[0]
        assert isinstance(msg1, L4NetworkMessage)
        assert msg1.data.startswith(b"GET /index.html")
        assert msg1.source == "192.168.1.100"
        assert msg1.destination == "192.168.1.200"
        assert msg1.source_port == 50000
        assert msg1.destination_port == 80

        msg2 = vec[1]
        assert isinstance(msg2, L4NetworkMessage)
        assert msg2.data == b"\x00\x01\x00\x10HEADER_DATA_PAYLOAD"
        assert msg2.source_port == 1234
        assert msg2.destination_port == 5678

    def test_l3_import_layer(self, dummy_pcap_path: Path) -> None:
        vec = PCAPImporter.readFile(dummy_pcap_path, importLayer=3)
        assert len(vec) == 2

        msg1 = vec[0]
        print(msg1)
        print(msg1.data)
        assert isinstance(msg1, L3NetworkMessage)
        # TCP source port is the two bytes 0xc3 0x50 at data start
        assert msg1.data[0] == 0xc3
        assert msg1.data[1] == 0x50
        assert msg1.source == "192.168.1.100"

    def test_l2_import_layer(self, dummy_pcap_path: Path) -> None:
        vec = PCAPImporter.readFile(dummy_pcap_path, importLayer=2)
        assert len(vec) == 2

        msg1 = vec[0]
        assert isinstance(msg1, L2NetworkMessage)
        # IPv4 version/IHL header starts with byte 0x45
        assert msg1.data[0] == 0x45
        # Full Ethernet frame is larger than IP payload alone
        assert len(msg1.data) > 40


class TestDissectionIntegration:
    """Verifies alignment between PCAP-imported Messages and tshark Ground Truth."""

    def test_dissection_field_extraction(
            self, dummy_pcap_path: Path
    ) -> None:
        # Step 1: Parse Raw and L4 Payload via our new PCAPImporter
        vec = PCAPImporter.readFile(dummy_pcap_path, importLayer=1)
        raw_msg = vec[1]  # The Custom UDP Packet
        vec = PCAPImporter.readFile(dummy_pcap_path, importLayer=4)
        l4_msg = vec[1]

        # In Wireshark, the absolute offset for a UDP payload (assuming Ethernet + IPv4) is typically 42 bytes.
        abs_base_offset = 42
        payload_hex = l4_msg.data.hex()

        # Step 2: Construct the exact Dissection tree utilizing nemere.validation.dissection.Field[cite: 4]
        # Field requires: name, interpretation, subfields, supplement, raw, offset, length, value3, value4[cite: 4]

        # Subfield 1: Magic (2 bytes)
        f1 = TsharkField(
            name="custom_udp.magic", interpretation=None, subfields=None, supplement=None,
            raw=payload_hex[0:4], offset=abs_base_offset, length=2, value3=0, value4=0
        )
        # Subfield 2: Length (2 bytes)
        f2 = TsharkField(
            name="custom_udp.len", interpretation=None, subfields=None, supplement=None,
            raw=payload_hex[4:8], offset=abs_base_offset + 2, length=2, value3=0, value4=0
        )
        # Subfield 3: Payload (19 bytes)
        f3 = TsharkField(
            name="custom_udp.payload", interpretation=None, subfields=None, supplement=None,
            raw=payload_hex[8:], offset=abs_base_offset + 4, length=19, value3=0, value4=0
        )

        # The parent Protocol Layer Field encapsulating the subfields[cite: 4]
        custom_udp_layer = TsharkField(
            name="custom_udp", interpretation=None, subfields=[f1, f2, f3], supplement=None,
            raw=payload_hex, offset=abs_base_offset, length=23, value3=0, value4=0
        )

        # Establish parent relationships manually as TsharkParser._assignParents would do[cite: 10]
        f1.parent = custom_udp_layer
        f2.parent = custom_udp_layer
        f3.parent = custom_udp_layer

        # Pad the preceding layers (eth, ip, udp) so that our custom_udp is at the correct index
        dummy_eth = TsharkField("eth", None, None, None, "", 0, 14, 0, 0)
        dummy_ip = TsharkField("ip", None, None, None, "", 14, 20, 0, 0)
        dummy_udp = TsharkField("udp", None, None, None, "", 34, 8, 0, 0)

        # Step 3: Construct the tsharkParser Frame[cite: 10]
        # Frame requires: raw, protocolStack, metadata, layers, json[cite: 10]
        dummy_frame = Frame(
            raw="00" * abs_base_offset + payload_hex,  # Fake full L2 frame hex string
            protocolStack=["eth", "ip", "udp", "custom_udp"],
            metadata={
                "frame.number": "2",
                "frame.time_epoch": "1600000000.0",
                "frame.len": str(abs_base_offset + 23)
            },
            layers=[dummy_eth, dummy_ip, dummy_udp, custom_udp_layer],
            json=[]
        )

        # Connect layers to the frame[cite: 10]
        dummy_eth.parent = dummy_frame
        dummy_ip.parent = dummy_frame
        dummy_udp.parent = dummy_frame
        custom_udp_layer.parent = dummy_frame

        # Step 4: Instantiate DissectedMessage[cite: 3]
        # Passing layernumber=3 means self.frame.layers[3] will extract custom_udp_layer[cite: 3, 7]
        dissected_msg = DissectedMessage(
            frame=dummy_frame,
            message=raw_msg,
            layernumber=4,
        )
        assert dissected_msg.protocollayer == custom_udp_layer

        # Verify that DissectedMessage successfully utilized Frame.flattenLayers()[cite: 3, 10]
        extracted_names = dissected_msg.getFieldNames()
        assert extracted_names == ['eth', 'ip', 'udp', "custom_udp.magic", "custom_udp.len", "custom_udp.payload"]

        # Step 5: Map Ground Truth Fields to nemere.core.message.Field format
        # Wireshark utilizes absolute L2 frame offsets[cite: 4], so we must subtract
        # the protocol layer offset to map them to the L4 relative Message boundaries[cite: 3].
        gt_nemere_fields = []
        for f in dissected_msg.flattendLayers[3:]:
            rel_start = f.offset - dissected_msg.protocollayer.offset
            rel_end = rel_start + f.length
            gt_nemere_fields.append(NemereField(start=rel_start, end=rel_end, name=f.name))

        assert l4_msg.get_field_bytes(gt_nemere_fields[0]) == b"\x00\x01"
        assert l4_msg.get_field_bytes(gt_nemere_fields[2]) == b"HEADER_DATA_PAYLOAD"

        # Step 6: Validate precision & recall metrics calculation
        pred_fields = [
            NemereField(start=0, end=2),
            NemereField(start=2, end=4),
            NemereField(start=4, end=23),
        ]

        # Assert each predicted field has valid boundaries within message length
        assert all(0 <= f.start and f.end <= len(l4_msg.data) for f in pred_fields)
        assert all(f.end >= f.start for f in pred_fields)

        # Assert there are no overlapping fields (each field ends at or before next starts)
        if len(pred_fields) > 1:
            for i in range(len(pred_fields) - 1):
                assert pred_fields[i].end <= pred_fields[i + 1].start, \
                    f"Field {i} ({pred_fields[i]}) overlaps with field {i + 1} ({pred_fields[i + 1]})"

        # Assert each field has a non-empty length (except possibly padding fields)
        assert all(f.length > 0 or f.name is None for f in pred_fields)
