"""Unit tests for Netzob message compatibility shims."""

from nemere.core.message import L2NetworkMessage, L4NetworkMessage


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

