"""
Drop-in replacements for legacy Netzob Symbol and Field abstractions.

Provides:
- Symbol: Represents a message format or cluster of messages with field definitions.
- Field: Represents a field within a Symbol.
- Raw: Represents a raw domain/byte size specification.
- TypeEncodingFunction: Specification for data encoding during serialization.
- HexaString: Hexadecimal encoding format identifier.
"""

from typing import Optional, Sequence, List, Dict, Union, Any, Tuple
import copy
import logging

logger = logging.getLogger(__name__)
from nemere.core.message import (
    AbstractMessage,
    RawMessage,
    L2NetworkMessage,
    L3NetworkMessage,
    L4NetworkMessage,
)


class HexaString:
    """Represents hexadecimal string encoding format."""
    pass


class TypeEncodingFunction:
    """Type encoding function specification for symbol data rendering."""
    def __init__(self, encoding: Any = HexaString):
        self.encoding = encoding


class DataType:
    """Represents data type size metadata for Raw domains."""
    def __init__(self, size: Tuple[int, int] = (0, 0)):
        self.size = size


class Raw:
    """
    Domain representing raw bytes or a byte length specification.
    Compatible with legacy netzob.Raw.
    """
    def __init__(self, value: Union[bytes, bytearray, int, None] = None, nbBytes: Optional[int] = None):
        if isinstance(value, (bytes, bytearray)):
            self.value: Optional[bytes] = bytes(value)
            self.nb_bytes: Optional[int] = len(self.value)
        elif isinstance(value, int) and nbBytes is None:
            self.value = None
            self.nb_bytes = value
        else:
            self.value = None
            self.nb_bytes = nbBytes

        size_bits = (self.nb_bytes * 8, self.nb_bytes * 8) if self.nb_bytes is not None else (0, 0)
        self.data_type = DataType(size=size_bits)

    @property
    def size(self) -> Tuple[int, int]:
        return (self.nb_bytes * 8, self.nb_bytes * 8) if self.nb_bytes is not None else (0, 0)

    def __len__(self) -> int:
        if self.nb_bytes is not None:
            return self.nb_bytes
        if self.value is not None:
            return len(self.value)
        return 0

    def __repr__(self) -> str:
        if self.value is not None:
            return f"Raw({self.value!r})"
        return f"Raw(nbBytes={self.nb_bytes})"


class Field:
    """
    Vocabulary field representing a message field in a Symbol.
    Compatible with legacy netzob.Field.
    """
    def __init__(
        self,
        domain: Union[Raw, bytes, bytearray, int, None] = None,
        name: Optional[str] = None,
        fields: Optional[Sequence['Field']] = None
    ):
        self.name = name if name is not None else "Field"
        if isinstance(domain, (bytes, bytearray)):
            self.domain = Raw(domain)
        elif isinstance(domain, int):
            self.domain = Raw(nbBytes=domain)
        else:
            self.domain = domain
        self.fields: List['Field'] = list(fields) if fields is not None else []
        self.parent: Any = None

    @property
    def length(self) -> int:
        return len(self)

    def __len__(self) -> int:
        if self.domain is not None and hasattr(self.domain, '__len__'):
            return len(self.domain)
        if self.fields:
            return sum(len(f) for f in self.fields)
        return 0

    def __repr__(self) -> str:
        return f"Field(domain={self.domain!r}, name={self.name!r})"


class Symbol:
    """
    Vocabulary symbol representing a message format or cluster of messages.
    Compatible with legacy netzob.Symbol.
    """
    def __init__(
        self,
        fields: Optional[Sequence[Field]] = None,
        messages: Optional[Sequence[AbstractMessage]] = None,
        name: Optional[str] = None,
        message_cells: Optional[Dict[AbstractMessage, List[bytes]]] = None
    ):
        if isinstance(fields, str) and name is None:
            name = fields
            fields = None

        self.name: str = name if name is not None else "Symbol"
        self.fields: List[Field] = list(fields) if fields is not None else []
        self.messages: List[AbstractMessage] = list(messages) if messages is not None else []
        self._encoding_functions: List[Any] = []
        self._message_cells: Optional[Dict[AbstractMessage, List[bytes]]] = message_cells

    @property
    def id(self) -> int:
        return id(self)

    @property
    def message_cells(self) -> Optional[Dict[AbstractMessage, List[bytes]]]:
        return self._message_cells

    @message_cells.setter
    def message_cells(self, cells: Optional[Dict[AbstractMessage, List[bytes]]]) -> None:
        self._message_cells = cells

    def add_encoding_function(self, func: Any) -> None:
        self._encoding_functions.append(func)

    def clear_encoding_functions(self) -> None:
        self._encoding_functions.clear()

    def clear_messages(self) -> None:
        self.messages.clear()

    def get_message_cells(self, encoded: bool = False) -> Dict[AbstractMessage, List[bytes]]:
        """
        Extract field byte slices (cells) for each message in self.messages.
        Returns a dict mapping message -> list of bytes per field.
        """
        if self._message_cells is not None:
            return {msg: self._message_cells[msg] for msg in self.messages if msg in self._message_cells}
        result = {}
        for msg in self.messages:
            msg_data = msg.data if hasattr(msg, 'data') else bytes(msg)
            cells = []
            offset = 0
            for f in self.fields:
                flen = len(f)
                if flen > 0:
                    cell = msg_data[offset : offset + flen]
                    offset += flen
                else:
                    cell = b""
                cells.append(cell)
            if offset < len(msg_data) and not self.fields:
                cells.append(msg_data[offset:])
            result[msg] = cells
        return result

    def get_cells(self, encoded: bool = False) -> List[List[bytes]]:
        """
        Extract field byte slices (cells) for each message in self.messages as a list of lists.
        Compatible with legacy Netzob Symbol.getCells().
        """
        return list(self.get_message_cells(encoded=encoded).values())

    def str_data(self) -> str:
        """
        Format symbol fields and message data as a text table.
        Matches the Netzob Symbol.str_data() format.
        """
        if not self.fields:
            return f"Symbol {self.name} (no fields)"

        headers = [f.name if f.name else "Field" for f in self.fields]
        cells_per_msg = self.get_message_cells(encoded=False)
        rows = []
        for msg in self.messages:
            cells = cells_per_msg.get(msg, [])
            row = []
            for cell in cells:
                try:
                    s = cell.decode('ascii')
                    if not s.isprintable():
                        s = cell.hex()
                except (UnicodeDecodeError, AttributeError) as exc:
                    logger.debug("Cell value could not be decoded as ASCII string: %s. Using hex representation.", exc)
                    s = cell.hex()
                row.append(f"'{s}'")
            rows.append(row)

        col_widths = [len(h) for h in headers]
        for row in rows:
            for idx, cell_str in enumerate(row):
                if idx < len(col_widths):
                    col_widths[idx] = max(col_widths[idx], len(cell_str))

        header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
        sep_line = " | ".join("-" * col_widths[i] for i in range(len(headers)))

        row_lines = []
        for row in rows:
            row_line = " | ".join(
                (row[i] if i < len(row) else "").ljust(col_widths[i])
                for i in range(len(headers))
            )
            row_lines.append(row_line)

        return f"{header_line}\n{sep_line}\n" + "\n".join(row_lines) + f"\n{sep_line}"

    def __repr__(self) -> str:
        return f"Symbol(name={self.name!r}, fields={self.fields!r}, len(messages)={len(self.messages)})"

    def __str__(self) -> str:
        return self.str_data()
