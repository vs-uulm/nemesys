"""
Drop-in replacement for Netzob message objects.

This module provides data structures representing raw network packets and extracted
protocol payloads at different network layers (L2, L3, L4).
"""

from typing import Optional, Union, List


class Field:
    """
    Field representation within a parsed or segmented message.
    """
    def __init__(
        self,
        data: Optional[Union[bytes, bytearray]] = None,
        offset: Optional[int] = None,
        length: Optional[int] = None,
        start: Optional[int] = None,
        end: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        if start is not None and end is not None:
            self.offset = start
            self.length = max(0, end - start)
        else:
            self.offset = offset if offset is not None else 0
            self.length = length if length is not None else (len(data) if data is not None else 0)

        if data is not None:
            self.data: bytes = bytes(data)
        else:
            self.data: bytes = b""
        self.name: Optional[str] = name

    @property
    def start(self) -> int:
        return self.offset

    @property
    def end(self) -> int:
        return self.offset + self.length

    @property
    def bytes(self) -> bytes:
        return self.data

    def __repr__(self) -> str:
        return f"<Field offset={self.offset} length={self.length} hex={self.data.hex()}>"


class Message:
    """
    Generic message container with slicing, field extraction, and byte operations.
    """
    def __init__(
        self,
        data: Union[bytes, bytearray],
        timestamp: float = 0.0,
        source: Optional[str] = None,
        destination: Optional[str] = None,
        fields: Optional[List[Field]] = None,
    ) -> None:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"data must be bytes or bytearray, got {type(data).__name__}")
        self.data: bytes = bytes(data)
        self.timestamp: float = float(timestamp)
        self.source: Optional[str] = source
        self.destination: Optional[str] = destination
        self.fields: List[Field] = fields if fields is not None else []

    def get_field(self, offset: int, length: int) -> Field:
        """Extract a field at the given byte offset and length."""
        if offset < 0 or length < 0 or (offset + length) > len(self.data):
            raise ValueError(f"Slice ({offset}:{offset+length}) out of bounds for message of length {len(self.data)}")
        field_data = self.data[offset:offset + length]
        return Field(field_data, offset, length)

    def get_field_bytes(self, field: Field) -> bytes:
        """Extract byte slice corresponding to the given field."""
        return self.data[field.offset:field.offset + field.length]

    def set_fields(self, field_indices: List[tuple[int, int]]) -> None:
        """Helper to create and populate fields from list of (offset, length) tuples."""
        self.fields = [self.get_field(off, length) for off, length in field_indices]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, item: Union[int, slice]) -> bytes:
        return self.data[item]

    def __bytes__(self) -> bytes:
        return self.data

    def __repr__(self) -> str:
        src = self.source if self.source else "unknown"
        dst = self.destination if self.destination else "unknown"
        return f"<{self.__class__.__name__} len={len(self.data)} time={self.timestamp} {src}->{dst}>"


class AbstractMessage(Message):
    """
    Represents a single network message/packet containing raw payload bytes,
    Drop-in replacement for netzob.Model.Vocabulary.Messages.AbstractMessage
    """
    def __init__(
        self,
        data: bytes = b"",
        date: float = 0.0,
        source: Optional[str] = None,
        destination: Optional[str] = None,
        protocol_stack: Optional[dict[str, 'AbstractMessage']] = None,
    ) -> None:
        super().__init__(
            data=bytes(data),
            timestamp=float(date),
            source=source,
            destination=destination,
        )
        self.protocol_stack = protocol_stack if protocol_stack is not None else {}

    @property
    def id(self) -> int:
        """Netzob compatibility unique ID (stable across processes)."""
        return id(self)

    @property
    def date(self) -> float:
        """Netzob compatibility alias for timestamp."""
        return self.timestamp

    @date.setter
    def date(self, value: float) -> None:
        self.timestamp = float(value)

    @property
    def message(self) -> bytes:
        """Netzob compatibility getter for raw byte payload."""
        return self.data

    @message.setter
    def message(self, value: Union[bytes, bytearray]) -> None:
        """Netzob compatibility setter for raw byte payload."""
        self.data = bytes(value)

    def abstract(self) -> str:
        """Emulates Netzob's abstract() string representation."""
        src_str = self.source if self.source else "unknown"
        dst_str = self.destination if self.destination else "unknown"
        return f"L2Message ({src_str} -> {dst_str}): {self.data.hex()}"


class RawMessage(AbstractMessage):
    """
    Represents a single network message/packet containing raw payload bytes of the
    Full Link-Layer Frame (e.g. Ethernet / WLAN).
    Drop-in replacement for netzob.Model.Vocabulary.Messages.RawMessage
    """
    pass


class L2NetworkMessage(AbstractMessage):
    """
    Full Link-Layer Frame (e.g. Ethernet / WLAN).
    Drop-in replacement for netzob.Model.Vocabulary.Messages.L2NetworkMessage.
    """
    pass


class L3NetworkMessage(AbstractMessage):
    """
    Network-Layer Packet payload (e.g. IPv4 / IPv6 payload).
    Drop-in replacement for netzob.Model.Vocabulary.Messages.L3NetworkMessage.
    """
    pass


class L4NetworkMessage(AbstractMessage):
    """
    Transport-Layer Segment payload (e.g. UDP / TCP payload).
    Drop-in replacement for netzob.Model.Vocabulary.Messages.L4NetworkMessage.
    """
    def __init__(
        self,
        data: bytes = b"",
        date: float = 0.0,
        source: Optional[str] = None,
        destination: Optional[str] = None,
        source_port: Optional[int] = None,
        destination_port: Optional[int] = None,
        protocol_stack: Optional[dict[str, 'AbstractMessage']] = None,
    ) -> None:
        super().__init__(
            data=data,
            date=date,
            source=source,
            destination=destination,
            protocol_stack=protocol_stack,
        )
        self.source_port = source_port
        self.destination_port = destination_port

    def abstract(self) -> str:
        src = f"{self.source}:{self.source_port}" if self.source and self.source_port else (self.source or "unknown")
        dst = f"{self.destination}:{self.destination_port}" if self.destination and self.destination_port else (self.destination or "unknown")
        return f"L4Message ({src} -> {dst}): {self.data.hex()}"
