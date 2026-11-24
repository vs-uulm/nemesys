"""Unit tests for nemere.core.symbol."""

import pytest
from nemere.core.message import RawMessage, AbstractMessage
from nemere.core.symbol import (
    HexaString,
    TypeEncodingFunction,
    DataType,
    Raw,
    Field,
    Symbol,
)
from nemere.inference.segments import MessageSegment
from nemere.inference.analyzers import Value
from nemere.inference.segmentHandler import symbols_from_segments, segments_from_symbols


class TestHexaStringAndEncoding:
    def test_hexastring_instantiation(self) -> None:
        hexa = HexaString()
        assert isinstance(hexa, HexaString)

    def test_type_encoding_function(self) -> None:
        tef_default = TypeEncodingFunction()
        assert tef_default.encoding == HexaString

        tef_custom = TypeEncodingFunction(encoding="CustomEncoding")
        assert tef_custom.encoding == "CustomEncoding"


class TestDataTypeAndRaw:
    def test_datatype_default_and_custom(self) -> None:
        dt_default = DataType()
        assert dt_default.size == (0, 0)

        dt_custom = DataType(size=(16, 32))
        assert dt_custom.size == (16, 32)

    def test_raw_from_bytes(self) -> None:
        r = Raw(b"\x01\x02\x03\x04")
        assert r.value == b"\x01\x02\x03\x04"
        assert r.nb_bytes == 4
        assert r.size == (32, 32)
        assert r.data_type.size == (32, 32)
        assert len(r) == 4
        assert repr(r) == "Raw(b'\\x01\\x02\\x03\\x04')"

    def test_raw_from_bytearray(self) -> None:
        r = Raw(bytearray(b"\xaa\xbb"))
        assert r.value == b"\xaa\xbb"
        assert r.nb_bytes == 2
        assert len(r) == 2

    def test_raw_from_int(self) -> None:
        r = Raw(8)
        assert r.value is None
        assert r.nb_bytes == 8
        assert r.size == (64, 64)
        assert len(r) == 8
        assert repr(r) == "Raw(nbBytes=8)"

    def test_raw_from_nb_bytes_kwarg(self) -> None:
        r = Raw(nbBytes=16)
        assert r.value is None
        assert r.nb_bytes == 16
        assert r.size == (128, 128)
        assert len(r) == 16

    def test_raw_empty(self) -> None:
        r = Raw()
        assert r.value is None
        assert r.nb_bytes is None
        assert r.size == (0, 0)
        assert len(r) == 0
        assert repr(r) == "Raw(nbBytes=None)"


class TestSymbolField:
    def test_field_default(self) -> None:
        f = Field()
        assert f.name == "Field"
        assert f.domain is None
        assert f.fields == []
        assert f.parent is None
        assert f.length == 0
        assert len(f) == 0
        assert repr(f) == "Field(domain=None, name='Field')"

    def test_field_with_bytes_domain(self) -> None:
        f = Field(b"\x01\x02\x03", name="Header")
        assert f.name == "Header"
        assert isinstance(f.domain, Raw)
        assert f.domain.value == b"\x01\x02\x03"
        assert f.length == 3
        assert len(f) == 3

    def test_field_with_int_domain(self) -> None:
        f = Field(4, name="LengthField")
        assert f.name == "LengthField"
        assert isinstance(f.domain, Raw)
        assert f.domain.nb_bytes == 4
        assert f.length == 4

    def test_field_with_raw_domain(self) -> None:
        raw_domain = Raw(b"\xde\xad\xbe\xef")
        f = Field(domain=raw_domain, name="Magic")
        assert f.domain == raw_domain
        assert f.length == 4

    def test_field_with_subfields(self) -> None:
        sub1 = Field(2, name="Sub1")
        sub2 = Field(4, name="Sub2")
        parent = Field(fields=[sub1, sub2], name="Parent")
        assert parent.name == "Parent"
        assert parent.fields == [sub1, sub2]
        assert parent.length == 6
        assert len(parent) == 6


class TestSymbol:
    def test_symbol_init_with_string_name(self) -> None:
        s = Symbol("MySymbol")
        assert s.name == "MySymbol"
        assert s.fields == []
        assert s.messages == []
        assert isinstance(s.id, int)

    def test_symbol_init_with_fields_and_messages(self) -> None:
        msg1 = RawMessage(b"\x01\x02\x03\x04")
        msg2 = RawMessage(b"\x05\x06\x07\x08")
        f1 = Field(2, name="F1")
        f2 = Field(2, name="F2")
        s = Symbol(fields=[f1, f2], messages=[msg1, msg2], name="TestSymbol")
        assert s.name == "TestSymbol"
        assert s.fields == [f1, f2]
        assert s.messages == [msg1, msg2]

    def test_symbol_encoding_functions_and_clearing(self) -> None:
        s = Symbol("EncSymbol")
        func1 = TypeEncodingFunction()
        s.add_encoding_function(func1)
        assert len(s._encoding_functions) == 1
        s.clear_encoding_functions()
        assert len(s._encoding_functions) == 0

        msg = RawMessage(b"\x01\x02")
        s.messages.append(msg)
        assert len(s.messages) == 1
        s.clear_messages()
        assert len(s.messages) == 0

    def test_symbol_get_message_cells_with_fields(self) -> None:
        msg1 = RawMessage(b"ABCD1234")
        msg2 = RawMessage(b"EFGH5678")
        f1 = Field(4, name="Letters")
        f2 = Field(4, name="Numbers")
        f3 = Field(0, name="Empty")
        s = Symbol(fields=[f1, f2, f3], messages=[msg1, msg2], name="AlphaNum")

        cells = s.get_message_cells(encoded=False)
        assert cells[msg1] == [b"ABCD", b"1234", b""]
        assert cells[msg2] == [b"EFGH", b"5678", b""]

    def test_symbol_get_message_cells_without_fields(self) -> None:
        msg = RawMessage(b"\xaa\xbb\xcc")
        s = Symbol(fields=[], messages=[msg], name="RawSymbol")
        cells = s.get_message_cells(encoded=False)
        assert cells[msg] == [b"\xaa\xbb\xcc"]

    def test_symbol_get_cells(self) -> None:
        msg1 = RawMessage(b"ABCD1234")
        msg2 = RawMessage(b"EFGH5678")
        f1 = Field(4, name="Letters")
        f2 = Field(4, name="Numbers")
        s = Symbol(fields=[f1, f2], messages=[msg1, msg2], name="AlphaNum")

        cells = s.get_cells()
        assert cells == [[b"ABCD", b"1234"], [b"EFGH", b"5678"]]

    def test_symbol_str_data_no_fields(self) -> None:
        s = Symbol("EmptySym")
        assert s.str_data() == "Symbol EmptySym (no fields)"

    def test_symbol_str_data_formatting(self) -> None:
        msg = RawMessage(b"HELLO\x00\x01WORLD")
        f1 = Field(5, name="Word1")
        f2 = Field(2, name="Bin")
        f3 = Field(5, name="Word2")
        s = Symbol(fields=[f1, f2, f3], messages=[msg], name="Mixed")

        output = s.str_data()
        assert "Word1" in output
        assert "Bin" in output
        assert "Word2" in output
        assert "'HELLO'" in output
        assert "'0001'" in output
        assert "'WORLD'" in output
        assert str(s) == output
        assert "Mixed" in repr(s)

    def test_symbol_str_data_non_ascii_fallback(self) -> None:
        msg = RawMessage(bytes([0xff, 0xfe, 0x80, 0x81]))
        f = Field(4, name="BinaryField")
        s = Symbol(fields=[f], messages=[msg], name="BinSym")
        output = s.str_data()
        assert "'fffe8081'" in output
        assert "BinaryField" in output


class TestSymbolSegmentHandlerIntegration:
    def test_symbols_from_segments_and_segments_from_symbols(self) -> None:
        msg = RawMessage(bytes(range(50, 70)))
        ana = Value(msg)
        gapped_segments = [[
            MessageSegment(ana, 0, 2),
            MessageSegment(ana, 5, 2),
            MessageSegment(ana, 7, 6),
            MessageSegment(ana, 17, 2),
        ]]

        symbols = symbols_from_segments(gapped_segments)
        assert len(symbols) == 1
        sym = symbols[0]
        assert isinstance(sym, Symbol)
        assert len(sym.fields) == 7

        segmented_back = segments_from_symbols(symbols)
        assert len(segmented_back) == 1
        assert len(segmented_back[0]) == 7
        total_len = sum(seg.length for seg in segmented_back[0])
        assert total_len == len(msg.data)
