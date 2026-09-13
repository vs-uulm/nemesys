"""
Core Message and Field abstractions for nemere.

Replaces the legacy Netzob Symbol/Message dependency with clean,
type-annotated Python dataclasses
and drop-in compatibility wrappers for Netzob NetworkMessage classes.

netzob.Model.Vocabulary.Messages.AbstractMessage, replacement for netzob.Model.Vocabulary.Messages.RawMessage
Replaces netzob.Model.Vocabulary.Messages.L2NetworkMessage, and
netzob.Model.Vocabulary.Messages.L4NetworkMessage.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union


@dataclass(frozen=True)
class Field:
    """Represents a segmented field boundary within a message."""

    start: int
    end: int
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"Field start index cannot be negative: {self.start}")
        if self.end < self.start:
            raise ValueError(
                f"Field end index ({self.end}) must be >= start index ({self.start})"
            )

    @property
    def length(self) -> int:
        """Return the length of the field in bytes."""
        return self.end - self.start


@dataclass
class Message:
    """
    Represents a single network message/packet containing raw payload bytes,
    optional metadata, and inferenced field boundaries.
    """
    data: bytes
    timestamp: float = 0.0
    source: Optional[str] = None
    destination: Optional[str] = None
    fields: list[Field] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.data, (bytes, bytearray)):
            raise TypeError(f"Message data must be bytes-like, got {type(self.data)}")
        self.data = bytes(self.data)

    def __len__(self) -> int:
        """Return total length of raw bytes."""
        return len(self.data)

    def __getitem__(self, item: int | slice) -> bytes:
        """Allow slicing directly into the raw payload bytes."""
        return self.data[item] if isinstance(item, slice) else bytes([self.data[item]])

    def get_field_bytes(self, field_obj: Field) -> bytes:
        """Extract the byte slice corresponding to a specific Field boundary."""
        if field_obj.end > len(self.data):
            raise IndexError(
                f"Field boundaries [{field_obj.start}:{field_obj.end}] "
                f"exceed message length ({len(self.data)})"
            )
        return self.data[field_obj.start : field_obj.end]

    def set_fields(self, field_boundaries: Sequence[tuple[int, int]]) -> None:
        """Convenience method to set field boundaries from tuples of (start, end)."""
        self.fields = [
            Field(start=start, end=end) for start, end in field_boundaries
        ]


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
        return hash(self)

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

    def __hash__(self) -> int:
        return hash((self.data, self.timestamp, self.source, self.destination))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AbstractMessage):
            return False
        return (
                self.data == other.data
                and self.timestamp == other.timestamp
                and self.source == other.source
                and self.destination == other.destination
        )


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
    """Network-Layer Payload (e.g. IP Packet with Ethernet header stripped)."""

    pass


class L4NetworkMessage(AbstractMessage):
    """
    Drop-in replacement for netzob.Model.Vocabulary.Messages.L4NetworkMessage.
    Transport-Layer Payload (e.g. TCP/UDP Payload with L2+L3 stripped).
    """

    def __init__(
        self,
        data: bytes = b"",
        date: float = 0.0,
        source: Optional[str] = None,
        destination: Optional[str] = None,
        source_port: Optional[int] = None,
        destination_port: Optional[int] = None,
        protocol_stack: Optional[dict[str, AbstractMessage]] = None,
    ) -> None:
        super().__init__(
            data=bytes(data),
            date=float(date),
            source=source,
            destination=destination,
            protocol_stack=protocol_stack,
        )
        self.source_port = source_port
        self.destination_port = destination_port

    # --- Netzob Attribute Compatibility Properties ---

    def abstract(self) -> str:
        """Emulates Netzob's abstract() string representation for L4 messages."""
        src_str = f"{self.source}:{self.source_port}" if self.source else "unknown"
        dst_str = f"{self.destination}:{self.destination_port}" if self.destination else "unknown"
        return f"L4Message ({src_str} -> {dst_str}): {self.data.hex()}"
