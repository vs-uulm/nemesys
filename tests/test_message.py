"""Unit tests for nemere.core.message."""

import pytest
from nemere.core.message import (
    Field,
    Message,
    AbstractMessage,
    RawMessage,
    L2NetworkMessage,
    L3NetworkMessage,
    L4NetworkMessage,
)


class TestField:
    def test_valid_field(self) -> None:
        f = Field(start=0, end=4, name="Header")
        assert f.start == 0
        assert f.end == 4
        assert f.length == 4
        assert f.name == "Header"

    def test_invalid_field_indices(self) -> None:
        with pytest.raises(ValueError, match="cannot be negative"):
            Field(start=-1, end=5)

        with pytest.raises(ValueError, match="must be >= start"):
            Field(start=5, end=3)


class TestMessage:
    def test_message_creation_and_len(self) -> None:
        raw = b"\x01\x02\x03\x04\x05"
        msg = Message(data=raw, timestamp=1600000000.0)
        assert len(msg) == 5
        assert msg.data == raw
        assert msg.timestamp == 1600000000.0

    def test_message_slicing(self) -> None:
        msg = Message(data=b"HELLO WORLD")
        assert msg[0] == b"H" # ord("H")
        assert msg[0:5] == b"HELLO"

    def test_field_extraction(self) -> None:
        msg = Message(data=b"\xaa\xbb\xcc\xdd\xee\xff")
        f1 = Field(start=0, end=2, name="Header")
        f2 = Field(start=2, end=6, name="Payload")

        assert msg.get_field_bytes(f1) == b"\xaa\xbb"
        assert msg.get_field_bytes(f2) == b"\xcc\xdd\xee\xff"

    def test_field_extraction_out_of_bounds(self) -> None:
        msg = Message(data=b"\x01\x02")
        invalid_field = Field(start=0, end=5)
        with pytest.raises(IndexError, match="exceed message length"):
            msg.get_field_bytes(invalid_field)

    def test_set_fields_convenience(self) -> None:
        msg = Message(data=b"1234567890")
        msg.set_fields([(0, 2), (2, 8), (8, 10)])
        assert len(msg.fields) == 3
        assert msg.fields[0] == Field(start=0, end=2)
        assert msg.get_field_bytes(msg.fields[1]) == b"345678"

    def test_message_invalid_data_type(self) -> None:
        with pytest.raises(TypeError, match="Message data must be bytes-like"):
            # noinspection PyTypeChecker
            Message(data="not bytes")

        with pytest.raises(TypeError, match="Message data must be bytes-like"):
            # noinspection PyTypeChecker
            Message(data=123)

    def test_message_bytearray_conversion(self) -> None:
        ba = bytearray(b"test bytearray")
        msg = Message(data=ba)
        assert msg.data == b"test bytearray"
        assert isinstance(msg.data, bytes)


class TestAbstractMessage:
    def test_abstract_message_defaults(self) -> None:
        msg = AbstractMessage()
        assert msg.data == b""
        assert msg.date == 0.0
        assert msg.timestamp == 0.0
        assert msg.source is None
        assert msg.destination is None
        assert msg.protocol_stack == {}
        assert msg.message == b""

    def test_abstract_message_custom_init(self) -> None:
        proto_stack = {"raw": AbstractMessage(data=b"rawdata")}
        msg = AbstractMessage(
            data=b"\x01\x02\x03",
            date=123.456,
            source="10.0.0.1",
            destination="10.0.0.2",
            protocol_stack=proto_stack,
        )
        assert msg.message == b"\x01\x02\x03"
        assert msg.date == 123.456
        assert msg.source == "10.0.0.1"
        assert msg.destination == "10.0.0.2"
        assert msg.protocol_stack == proto_stack
        assert msg.id == hash(msg)

    def test_abstract_message_setters(self) -> None:
        msg = AbstractMessage(data=b"orig", date=1.0)
        msg.date = 2.5
        assert msg.date == 2.5
        assert msg.timestamp == 2.5

        msg.message = b"updated"
        assert msg.message == b"updated"
        assert msg.data == b"updated"

        msg.message = bytearray(b"from_bytearray")
        assert msg.message == b"from_bytearray"

    def test_abstract_message_representation(self) -> None:
        msg1 = AbstractMessage(data=b"\xde\xad\xbe\xef", source="A", destination="B")
        assert msg1.abstract() == "L2Message (A -> B): deadbeef"

        msg2 = AbstractMessage(data=b"\x01\x02")
        assert msg2.abstract() == "L2Message (unknown -> unknown): 0102"

    def test_abstract_message_equality_and_hash(self) -> None:
        msg1 = AbstractMessage(data=b"\x01\x02", date=10.0, source="S", destination="D")
        msg2 = AbstractMessage(data=b"\x01\x02", date=10.0, source="S", destination="D")
        msg3 = AbstractMessage(data=b"\x01\x03", date=10.0, source="S", destination="D")
        msg4 = AbstractMessage(data=b"\x01\x02", date=20.0, source="S", destination="D")

        assert msg1 == msg2
        assert hash(msg1) == hash(msg2)
        assert msg1 != msg3
        assert msg1 != msg4
        assert msg1 != "not an AbstractMessage"

        msg_set = {msg1, msg2, msg3}
        assert len(msg_set) == 2
        assert msg1 in msg_set
        assert msg3 in msg_set


class TestMessageSubclasses:
    def test_raw_message(self) -> None:
        raw = RawMessage(data=b"\xaa\xbb", date=1.0)
        assert isinstance(raw, AbstractMessage)
        assert raw.data == b"\xaa\xbb"

    def test_l2_network_message(self) -> None:
        l2 = L2NetworkMessage(data=b"\x11\x22\x33", date=2.0, source="src", destination="dst")
        assert isinstance(l2, AbstractMessage)
        assert l2.source == "src"
        assert l2.destination == "dst"

    def test_l3_network_message(self) -> None:
        l3 = L3NetworkMessage(data=b"\x44\x55", date=3.0)
        assert isinstance(l3, AbstractMessage)
        assert len(l3) == 2

    def test_l4_network_message(self) -> None:
        l4 = L4NetworkMessage(
            data=b"\xca\xfe",
            date=4.0,
            source="192.168.0.1",
            destination="192.168.0.2",
            source_port=8080,
            destination_port=80,
        )
        assert isinstance(l4, AbstractMessage)
        assert l4.source_port == 8080
        assert l4.destination_port == 80
        assert l4.abstract() == "L4Message (192.168.0.1:8080 -> 192.168.0.2:80): cafe"

        l4_anon = L4NetworkMessage(data=b"\x00")
        assert l4_anon.abstract() == "L4Message (unknown -> unknown): 00"