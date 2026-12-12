"""
DissectedMessage - Container for parsed network protocol frame data

This module defines the DissectedMessage class, which serves as a structured representation of
network protocol information extracted from raw packet traces. Each instance holds dissected
protocol layer data including field names, values, and type information organized according to
the protocol's logical hierarchy.

The primary role within the nemere package is to encapsulate the results of network trace
dissection operations performed by Tshark and associated parsers. It provides a uniform interface
for accessing parsed fields across different protocol types, abstracting away the underlying JSON
structure returned by packet analysis tools.

Key responsibilities:
    - Stores raw frame bytes alongside extracted protocol layer information
    - Maintains metadata about protocol name, layer position, and protocol stack hierarchy
    - Provides accessors for retrieving field names in sequence or by name lookup
    - Returns type information sequences for schema validation and documentation
    - Supports identification of unknown/unsupported field types

Integration:
    Instances are created by DissectionHandler when processing packet traces. Each message object
    represents a single protocol layer's parsed content from the corresponding frame in the input
    capture file. Multiple dissected messages may be associated with one original network frame,
    representing its multi-layer protocol stack structure.

Usage:
    result = dissectionHandler.createDissectedMessages(frames)
    for msg in result:
        print(msg.protocolname)       # e.g., "SMB"
        print(msg.getValuesByName())  # all field values as dict
        print(msg.getTypeSequence())  # type sequence for schema inspection

"""

from dataclasses import dataclass
from typing import List, Tuple, Union, Any, Dict, Optional
import warnings

from nemere.core.pcapImporter import TOP_LAYER
from nemere.validation import DissectionInvalidError
from nemere.validation.dissection import Layer, Field
from nemere.validation.parsedMessage import ParsedMessage
from nemere.validation.parsingConstants import ParsingConstants
from nemere.validation.tsharkConnector import TsharkOneshot
from nemere.validation.tsharkParser import Frame
from nemere.core.message import RawMessage

parsingConstants = ParsingConstants.get_compatible_constants(TsharkOneshot.check_tshark_compatibility()[0])

@dataclass
class DissectedMessage(ParsedMessage):
    """
    Representation of the tshark dissection of a message parsed to be accessible in python.
    Parsed by nemere.validation.tsharkParser.TsharkParser.

    Typical Workflow:
        1. Load PCAP packets into Netzob message objects
        2. Parse tshark dissection using TsharkParser to get Frame objects
        3. Instantiate DissectedMessage with Frame, Netzob message, and layer number
        4. Access flattened layers, protocol bytes, and field sequences for analysis

    See Also:
        nemere.validation.tsharkParser - Parses tshark JSON into Frame structures
        nemere.validation.dissectionHandler - Manages collections of DissectedMessage objects
        nemere.validation.parsedMessage - Base abstract class defining interface
    """
    frame: Frame
    flattened_layers: List[Field]

    def __init__(self, frame: Frame, message: Union[RawMessage, None], layernumber: int = TOP_LAYER):
        if not (isinstance(frame.layers, list) and all(isinstance(l, (Layer, Field)) for l in frame.layers)) :
            raise TypeError("The layers need to be a list of nemere.validation.dissection.Layer or nemere.validation.dissection.Field. "
                            "Type of provided layer was {} from {}".format(
                frame.layers.__class__.__name__, frame.layers.__class__.__module__))

        # Check if the desired layer exists in the frame
        if layernumber > 0 and len(frame.layers) < layernumber:
            raise DissectionInvalidError(
                f"Frame {frame.number} does not contain requested layer {layernumber}. "
                f"Available layers: {[l.name for l in frame.layers]}",
                offending_frame=frame,
            )

        super().__init__(message, layernumber)
        self.frame = frame
        self.framebytes = self.frame.raw
        self.protocols = self.frame.protocols
        self.protocollayer = self._extract_protocol_layer()
        self.flattened_layers = self._extract_flattened_layers()
        self.protocolname = self._extract_protocol_name()
        self.protocolbytes = self._extract_protocol_bytes()

        # Ensure that the dissected layers actually cover the message (bytes match the layer fields)
        dissectedBytes = "".join(f.raw for f in self.flattened_layers if f.raw is not None)
        if self.protocolbytes != dissectedBytes:
            from .tsharkParser import DissectionBroken
            warnings.warn(DissectionBroken(f"The byte values of the dissected frame {self.frame.number} do not match the raw message "
                                           f"(Dissected vs. raw: {dissectedBytes} vs {self.protocolbytes})."))

    def _extract_flattened_layers(self) -> List[Field]:
        return sorted(
            (
                field for field in self.frame.flatten_layers()
                if field.offset >= self.protocollayer.offset  # omit fields out of scope (lower layers)
                        and (not isinstance(field.parent, Field) or field.parent.offset >= self.protocollayer.offset)  # prevent trailing field from embedded layers (e.g., eth.fcs)
            ),
            key=lambda f: f.offset
        )

    def _extract_protocol_layer(self) -> Field:
        try:
            active_layers = [
                l for l in self.frame.layers
                if l.name not in parsingConstants.IGNORE_IN_PROTOCOL_STACK
                and not (l.name == 'data' and l.offset == 0 and l.name not in self.frame.protocols)
            ]
            abs_lay_num = self._absolute_layer_number
            layer = active_layers[abs_lay_num] if len(active_layers) > abs_lay_num else self.frame.layers[abs_lay_num]
            if not isinstance(layer, Field):
                raise ValueError(f"Layer {layer} has no offset and raw value.")
            return layer
        except (DissectionInvalidError, IndexError):
            # add some details to the exception
            raise DissectionInvalidError(
                f"Requested layer number {self.layernumber} is not present "
                f"in frame {self.frame.number} of the protocol stack of the given trace.",
                offending_frame=self.frame,
            )


    def _extract_protocol_name(self) -> str:
        """
        If this should fail, e.g., on wlan.mgt/awdl,
        see nemere.validation.messageParser.DirectParsedMessage._extractProtocolName
        for a possible explanation and fix.
        """
        try:
            absLayNum = self._absolute_layer_number
            if len(self.protocols) > absLayNum:
                return self.frame.protocols[absLayNum]
            else:
                raise IndexError(f"{absLayNum} missing in {self.protocols}")
        except (DissectionInvalidError, IndexError):
            # add some details to the exception
            raise DissectionInvalidError(
                f"Requested layer number {self.layernumber} is not present "
                f"in frame {self.frame.number} of the protocol stack of the given trace.",
                offending_frame=self.frame,
            )

    def _extract_protocol_bytes(self) -> str:
        protocolHexOffset = self.protocollayer.offset * 2
        protocolHexEnd = None
        for lastLayer in self.frame.layers[-1::-1]:
            if isinstance(lastLayer, Field):
                # handle broken frames, i.e., containing tcp.segment_data or cotp.segment_data
                protocolHexEnd = DissectedMessage._handle_broken_frame(lastLayer)
                if protocolHexEnd is not None:
                    break
            if lastLayer == self.protocollayer:
                break
        if protocolHexEnd is None:
            lastLayer = self.frame.layers[-1]
            if isinstance(lastLayer, Field) and lastLayer.offset is not None and lastLayer.length is not None:
                protocolHexEnd = (lastLayer.offset + lastLayer.length) * 2
            if self.flattened_layers:
                lastField = self.flattened_layers[-1]
                if lastField.offset is not None and lastField.length is not None:
                    flattenedHexEnd = (lastField.offset + lastField.length) * 2
                    if protocolHexEnd is None or flattenedHexEnd > protocolHexEnd:
                        protocolHexEnd = flattenedHexEnd
        return self.framebytes[protocolHexOffset:protocolHexEnd]


    @staticmethod
    def _handle_broken_frame(lastLayer: Field) -> Union[int, None]:
        segment_data_fields = [f for f in Frame.walk_fields(lastLayer) if f.name in ('tcp.segment_data', 'cotp.segment_data', 'tcp.payload')]
        if len(segment_data_fields) > 0:
            return (segment_data_fields[-1].offset + segment_data_fields[-1].length) * 2
        return None

    def get_field_names(self) -> List[str]:
        return [field.name for field in self.flattened_layers]

    def get_field_sequence(self) -> List[Tuple[str, int]]:
        return [(field.name, field.length) for field in self.flattened_layers]

    def get_type_sequence(self) -> Tuple[Tuple[str, int], ...]:
        CONSTANTS_CLASS: ParsingConstants = ParsedMessage.get_compatible_constants()
        typelookup = CONSTANTS_CLASS.TYPELOOKUP
        retVal = []
        for field in self.flattened_layers:
            if field.name not in typelookup:
                wiresharkFilter = ':'.join(
                    [b1 + b2 for b1, b2 in zip(field.raw[::2], field.raw[1::2])])
                raise NotImplementedError(
                    f"Field name {field.name} has unknown type in frame {self.frame.number}. hex value: {field.raw}"
                    f"\nfor Wireshark filter: {field.name}=={wiresharkFilter}")
            retVal.append((typelookup[field.name], field.length))
        return tuple(retVal)

    def get_unknown_types(self) -> List[str]:
        """
        Identify fields in this message that have unknown/unsupported types in the protocol specification.

        This method checks all flattened fields in the message against the protocol's
        registered field types and returns a list of field names that are mapped to
        'UNKNOWN'. Useful for identifying fields that need to be added to the protocol's
        TYPELOOKUP dictionary.

        Returns:
            List[str]: List of field names that have 'UNKNOWN' type mappings in the
                      protocol's TYPELOOKUP. May be empty if all fields are recognized.

        Example:
            msg = DissectedMessage(frame, raw_msg, layer=3)
            unknown = msg.getUnknownTypes()
            if unknown:
                print(f"Need to define types for: {unknown}")
        """
        CONSTANTS_CLASS: ParsingConstants = ParsedMessage.get_compatible_constants()
        typelookup = CONSTANTS_CLASS.TYPELOOKUP
        return [field.name for field in self.flattened_layers if field.name not in typelookup or typelookup[field.name] == 'UNKNOWN']

    def get_values_by_name(self, fieldname: Optional[str] = None) -> Union[List[str], Dict[str, Any]]:
        """from flattened fields"""
        if fieldname is not None:
            return [field.raw for field in self.flattened_layers if field.name == fieldname]
        # return {field.name: field.value for field in self.flattendLayers}
        fieldsByName = dict()
        for field in self.flattened_layers:
            if field.name in fieldsByName:
                if not isinstance(fieldsByName[field.name], list):
                    fieldsByName[field.name] = [fieldsByName[field.name]]
                fieldsByName[field.name].append(field.value)
            else:
                fieldsByName[field.name] = field.value
        return fieldsByName

    def print_unknown_types(self) -> None:
        CONSTANTS_CLASS: ParsingConstants = ParsedMessage.get_compatible_constants()
        typelookup = CONSTANTS_CLASS.TYPELOOKUP
        unknown = set(field.name for field in self.flattened_layers if field.name not in typelookup)
        if len(unknown) > 0:
            print("Unknown types in {}: {}".format(self.protocolname, repr(unknown)))

    def get_unknown_type_fields(self) -> List[Field]:
        CONSTANTS_CLASS: ParsingConstants = ParsedMessage.get_compatible_constants()
        typelookup = CONSTANTS_CLASS.TYPELOOKUP
        return [field for field in self.flattened_layers if field.name not in typelookup]
