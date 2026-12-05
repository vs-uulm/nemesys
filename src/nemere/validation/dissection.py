"""
TSHARK Parser Module {frame|field} Data Structures.

This module provides data structures for representing tshark-dissected packet frames and their constituent fields.
It parses tshark JSON output (-T json -x) to extract hierarchical protocol layer information, raw bytes, offsets,
and field names for network protocol analysis and validation within the nemere framework.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Generator, Iterable, Any, Optional, Union, Sized


@dataclass
class Layer:
    """Represents one layer within a frame's protocol hierarchy"""
    name: str
    interpretation: Optional[str]
    subfields: Optional[List['Layer']]
    supplement: Optional[List[Tuple]]
    parent: Optional[Union['Layer', 'Frame']] = field(init=False, repr=False, compare=False, default=None)


@dataclass
class Field(Layer):
    """Represents individual fields within a frame's protocol hierarchy"""
    raw: str
    offset: int
    length: int
    value3: int
    value4: int
    original_raw: Optional[str] = field(init=False, repr=False, compare=False, default=None)
    data_source_idx: Optional[int] = field(default=None, repr=False, compare=False)


class OffsetMap(Sized):
    def __init__(self, layer: Field, subfields: Optional[List[Layer]] = None):
        self.layer = layer
        self.offsetmap = list(range(layer.offset, layer.offset + layer.length))
        if subfields:
            for subfield in subfields:
                self.remove_offset(subfield)

    def remove_offset(self, subfield: Layer):
        if isinstance(subfield, Field):
            for offset in range(subfield.offset, subfield.offset + subfield.length):
                if offset in self.offsetmap:
                    self.offsetmap.remove(offset)

    def __len__(self):
        return len(self.offsetmap)

    def has_gaps(self):
        return len(self.offsetmap) > 0

    def _find_continuous_sequences(self) -> List[Tuple[int, int]]:
        offsetmap = sorted(set(self.offsetmap))
        if not offsetmap:
            return []

        result = []

        start = offsetmap[0]
        length = 1
        for osmr, osml in zip(offsetmap[1:], offsetmap[:-1]):
            if osmr == osml + 1:
                length += 1
            else:
                result.append((start, length))
                start = osmr
                length = 1
        result.append((start, length))

        return result

    def clear_offset_map(self):
        self.offsetmap = []

    def heal_uncovered_fields(self):
        uncoveredOffsetsAndLengths = self._find_continuous_sequences()
        dummyFields: List[Field] = list()
        for offset, length in uncoveredOffsetsAndLengths:
            superfieldHexOffset = (offset - self.layer.offset) * 2
            rawFromOffset = self.layer.raw[superfieldHexOffset:superfieldHexOffset+length*2]
            dummyFields.append(Field(
                interpretation=None, subfields=None, supplement=None,
                name="unknown", offset=offset, length=length, raw=rawFromOffset, value3=0, value4=0))
            dummyFields[-1].parent = self.layer
        return dummyFields
