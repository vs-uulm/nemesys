"""Unit tests for nemere.core.message."""

import pytest
from nemere.core.message import Field, Message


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