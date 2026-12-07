"""
TSHARK Parser Module.

This module parses tshark-dissected packet frames from tshark JSON output (-T json -x)
to extract hierarchical protocol layer information, raw bytes, offsets,
and field names for network protocol analysis and validation within the nemere framework.

Typical Workflow:
    1. Create TsharkConnector instance from tshark module
    2. Write raw packet bytes via connector.writePacket()
    3. Read dissected JSON output via connector.readPacket()
    4. Parse JSON into Frame objects using this module's parser functions

See Also:
    nemere.validation.tsharkConnector - Manages tshark process communication
    nemere.validation.parsedMessage - Base parsed message interface
"""

import copy, json, logging, pprint, warnings, os, tempfile
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Union, Iterable, Sequence, Any, Generator
from tqdm import tqdm
import scapy.all as sy

from nemere.validation import DissectionInvalidError, SOURCE_KEY, LAYERS_KEY, FRAME_KEY, PROTOCOLS_KEY, RAW_KEY, SUB_KEY
from nemere.validation.dissection import Field, Layer, OffsetMap
from nemere.validation.parsingConstants import ParsingConstants
from nemere.validation.tsharkConnector import TsharkOneshot
from nemere.visualization.bcolors import FAIL, ENDC, WARNING
from nemere.visualization.coloreDiff import colore_diff

import logging

parsingConstants = ParsingConstants.get_compatible_constants(TsharkOneshot.check_tshark_compatibility()[0])


class TsharkParser:
    """
    Low-level parser for tshark dissections in JSON format.
    """

    # specimens: SpecimenLoader
    def __init__(self, specimens, interactive=False):
        """
        Create an instance of the TsharkParser using TsharkOneshot with the trace given by specimens.
        Calls tshark and retrieves the dissection in JSON format.
        The actual parsing of the JSON dissection is triggered with the method TsharkParser.parse().
        """
        self.interactive = interactive
        self.specimens = specimens
        self.tshark = TsharkOneshot()

        self._temp_pcap = None
        # if getattr(specimens, 'isDecapsulated', False):
        is_decap = getattr(specimens, 'is_decapsulated', False)
        if isinstance(is_decap, bool) and is_decap:
            temp_pcap = tempfile.NamedTemporaryFile(suffix='.pcap', delete=False)
            self._temp_pcap = temp_pcap.name
            temp_pcap.close()

            # linktype = specimens.getBaseLayerOfPCAP()
            linktype = specimens.get_base_layer_of_pcap() if callable(getattr(specimens, 'get_base_layer_of_pcap', None)) else 1
            if not isinstance(linktype, int):
                linktype = 1
            l2cls = sy.conf.l2types.get(linktype, sy.conf.raw_layer)
            pkts = []
            for rawmsg in specimens.message_pool.values():
                pkt = l2cls(rawmsg.data)
                pkt.time = rawmsg.date
                pkts.append(pkt)
            sy.wrpcap(self._temp_pcap, pkts, linktype=linktype)
            pcap_to_read = self._temp_pcap
        else:
            pcap_to_read = specimens.pcap_file_name

        # self.jsontext = self.tshark.readfile(specimens.pcapFileName)
        self.jsontext = self.tshark.readfile(pcap_to_read)
        if self._temp_pcap and os.path.exists(self._temp_pcap):
            try:
                os.remove(self._temp_pcap)
            except OSError:
                pass
            self._temp_pcap = None

        # noinspection PyTypeChecker
        self.dissectjson: List[List] = json.loads(self.jsontext, object_pairs_hook=list)
        self.frames: List[Frame] = list()
        self.parsing_constants = ParsingConstants.get_compatible_constants(self.tshark.version)


    def parse(self):
        """
        Trigger parsing. The output is a list of `Frame` instances in self.frames
        """
        epochsAndDataHex = {(float(msg.date), msg.data.hex()): msg for msg in self.specimens.message_pool.values()}

        for packetjson in tqdm(self.dissectjson, disable=not self.interactive,
                               desc='Parsing dissections from tshark', total=len(self.dissectjson)):
            frame = TsharkParser.parse_frame(packetjson, self.parsing_constants)
            msgkey = (frame.epoch, frame.raw)
            if not msgkey in epochsAndDataHex:
                raise KeyError("Frame from tshark not found in Netzob's PCAP import.")
            msg = epochsAndDataHex[msgkey]
            self.frames.append(frame)
            if not bytes.fromhex(frame.raw) == msg.data:
                print("\n".join(colore_diff(msg.data.hex(), frame.raw)))
                print(f"Message Pool epoch: {msg.date},\n        JSON epoch: {frame.metadata['frame.time_epoch']}")
                raise DissectionInvalidError(
                    f"The byte values of the dissected frame {frame.number} do not match the raw message.",
                    offending_frame=frame,
                )

    @staticmethod
    def parse_frame(packetjson: List, parsing_constants: Optional[ParsingConstants] = None) -> 'Frame':
        """
        Parse a single frame from the JSON dissection in packetjson.
        :param packetjson: JSON of one packet loaded by the `json` package's
            `loads` method with parameter `object_pairs_hook=list`
        :param parsing_constants: ParsingConstants instance for the current tshark version to perform version-specific interpretation.
        """
        pc = parsing_constants if parsing_constants is not None else parsingConstants
        sourcevalue = TsharkParser._get_element_by_name(packetjson, SOURCE_KEY)
        layersvalue = TsharkParser._get_element_by_name(sourcevalue, LAYERS_KEY)
        if not layersvalue:
            raise DissectionInvalidError('JSON invalid: layers missing.')

        # Extract meta to validate essential fields
        framemeta = TsharkParser._extract_frame_meta(layersvalue, pc)
        if 'frame.time_epoch' not in framemeta or 'frame.len' not in framemeta or 'frame.number' not in framemeta:
            raise DissectionInvalidError('JSON invalid: essential frame metadata (time_epoch/len/number) missing.')

        extracedLayers = TsharkParser._extract_layers(layersvalue)
        parsedFrame = Frame(
            raw=TsharkParser._extract_frame_raw(layersvalue),
            protocol_stack=TsharkParser._extract_protocol_stack(layersvalue),
            metadata=framemeta,
            layers=TsharkParser._parse_layer_structure(extracedLayers, pc),
            json=extracedLayers
        )

        TsharkParser._assign_parents(parsedFrame)
        TsharkParser.fix_broken_raw_values(parsedFrame)

        return parsedFrame

    @staticmethod
    def _get_element_by_name(listoftuples: List[Tuple[Any, Any]], name):
        """
        Search a list of tuples for name as the first element of one or multiple tuples.

        >>> import sys
        >>> sys.path.append('../tests/resources')
        >>> # noinspection PyUnresolvedReferences
        >>> from json_listoftuples_testcases import testjsons
        >>> for jsonstruct in testjsons:
        ...     elements = TsharkParser._get_element_by_name(jsonstruct, "smb.cmd")
        ...     if elements:
        ...         print(elements)
        ['71']
        ['74', 'ff']
        ['73', '75', 'ff']
        >>> for jsonstruct in testjsons:
        ...     elements = TsharkParser._get_element_by_name(TsharkParser._get_element_by_name(jsonstruct, "_source"), "layers")
        ...     if elements:
        ...         print(elements)
        [('frame_raw', ['000000000000000000000000080045000039000040004011b4980a0d72010a0d000113a4003500259e126...

        :param listoftuples: list of tuples in format [(key, value), (key, value), (key, value)]
        :param name: The key to search for.
        :return: list of values
        """
        listoftuples = TsharkParser._unwrap_list_of_single_list(listoftuples)

        # get values
        foundvalues = list()
        try:
            for k, v in listoftuples:
                if name == k:
                    foundvalues.append(v)
        except ValueError:
            prettyVariable = pprint.pformat(listoftuples)
            raise ValueError(f"Could not parse as list of tuples: {prettyVariable}")

        foundvalues = TsharkParser._unwrap_list_of_single_list(foundvalues)

        return foundvalues

    @staticmethod
    def _unwrap_list_of_single_list(listoflist):
        """
        Remove 'list of single list' (as this might appear as a result of tshark's JSON output)
        """
        while isinstance(listoflist, list) and \
                len(listoflist) == 1 and \
                isinstance(listoflist[0], list):
            listoflist = listoflist[0]
        return listoflist

    @staticmethod
    def _extract_frame_raw(layersvalue: List[Tuple[Any,Any]]):
        frameraw = TsharkParser._get_element_by_name(layersvalue, FRAME_KEY + RAW_KEY)
        if len(frameraw) < 1 or not isinstance(frameraw[0], str):
            raise DissectionInvalidError('Invalid frame. Raw value missing.')
        return frameraw[0]

    @staticmethod
    def _extract_frame_meta(layersvalue: List[Tuple[Any,Any]], parsing_constants: Optional[ParsingConstants] = None):
        pc = parsing_constants if parsing_constants is not None else parsingConstants
        framemeta = TsharkParser._get_element_by_name(layersvalue, FRAME_KEY)
        if len(framemeta) < 1:  #  or not isinstance(framemeta[0], str)
            raise DissectionInvalidError('Invalid frame. Frame metadata missing.')
        meta = {v: k for v, k in framemeta}
        if 'frame.time_epoch' in meta:
            meta['frame.time_epoch'] = pc.normalize_time_epoch(meta['frame.time_epoch'])
        return meta

    @staticmethod
    def _extract_protocol_stack(layersvalue: List[Tuple[Any,Any]]):
        framevalue = TsharkParser._get_element_by_name(layersvalue, FRAME_KEY)
        protocolsvalue = TsharkParser._get_element_by_name(framevalue, PROTOCOLS_KEY)
        if len(protocolsvalue) != 1 or not isinstance(protocolsvalue[0], str):
            raise DissectionInvalidError('Invalid frame. Protocol value invalid.')
        return protocolsvalue[0].split(':')

    @staticmethod
    def _extract_layers(layersvalue: List[Tuple[Any,Any]]):
        layersInFrame = [layer for layer in layersvalue
                         if layer[0] not in (FRAME_KEY, FRAME_KEY + RAW_KEY)]
        return layersInFrame

    @staticmethod
    def _is_raw_field_with_greater_offset(name: str, layer: Any, currentLayerRaw: Any) -> bool:
        # start of a new field with the same name, which we notice at the offset in a "raw" entry
        return (name.endswith(RAW_KEY)
            and isinstance(layer, List) and isinstance(currentLayerRaw, List)
            and len(layer) == len(currentLayerRaw) > 1 and int(layer[1]) > int(currentLayerRaw[1]))

    @staticmethod
    def _group_layer_structure(layersInFrame: Optional[List[Tuple[Any,Any]]], parsing_constants: Optional[ParsingConstants] = None) -> Optional[List[List[Tuple[str, Any]]]]:
        if layersInFrame is None:
            return None

        # extract names
        fieldnames = set()
        for name, layer in layersInFrame:  # type: str, any
            fieldnames.add(TsharkParser._field_basename(name))

        groupedFields = list()
        for name, layer in layersInFrame:  # type: str, any
            if len(groupedFields) == 0:
                groupedFields.append([(name, layer), ])
                continue

            isSameBasename = TsharkParser._field_basename(groupedFields[-1][0][0]) == TsharkParser._field_basename(name)
            layerOffset = TsharkParser._first_offset_in_group([(name, layer), ], parsing_constants)
            groupOffset = TsharkParser._first_offset_in_group(groupedFields[-1], parsing_constants)
            offsetsComparable = layerOffset is not None and groupOffset is not None
            layerIsAheadGroupOffset = offsetsComparable and layerOffset > groupOffset

            if isSameBasename and not layerIsAheadGroupOffset:
                groupedFields[-1].append((name, layer))
            else:
                groupedFields.append([(name, layer), ])
        return groupedFields

    @staticmethod
    def _first_offset_in_group(group: List[Tuple[Any,Any]], parsing_constants: Optional[ParsingConstants] = None) -> int | None | Any:
        pc = parsing_constants if parsing_constants is not None else parsingConstants
        for name, layer in group:
            if name.endswith(RAW_KEY) and pc.is_raw_field_value(layer):
                if isinstance(layer[1], int):
                    return layer[1]
                if isinstance(layer[1], str) and layer[1].isdigit():
                    return int(layer[1])
                raise ValueError("Offset value in parsed JSON is invalid.")

    @staticmethod
    def _field_basename(name: str):
        if name.endswith(RAW_KEY):
            return name[:-len(RAW_KEY)]
        elif name.endswith(SUB_KEY):
            return name[:-len(SUB_KEY)]
        else:
            return name

    @staticmethod
    def _parse_layer_structure(layersInFrame: List[Tuple[Any,Any]], parsing_constants: Optional[ParsingConstants] = None) -> Optional[List['Field']]:
        if layersInFrame is None:
            return None

        pc = parsing_constants if parsing_constants is not None else parsingConstants
        fields: List['Field'] = list()
        groupedFields = TsharkParser._group_layer_structure(layersInFrame, pc)
        for groupField in groupedFields:
            currentLayerName = None
            currentLayerRaw = None
            currentLayerInterpreted = None
            currentLayerTree = None
            currentLayerSupplement = list()
            for name, layer in groupField:
                currentLayerName = TsharkParser._field_basename(name)
                if TsharkParser._is_record_field_structure(layer):
                    flattendLayers = [subsublayer for sublayer in layer for subsublayer in sublayer[1]]
                    if currentLayerRaw is not None and currentLayerTree is None:
                        # Layers like 'smb'
                        currentLayerTree = flattendLayers
                    else:
                        # Layers like 'Queries', 'Authoritative nameservers'
                        recordLayers = TsharkParser._parse_layer_structure(flattendLayers, pc)
                        if recordLayers is not None:
                            fields.extend(recordLayers)
                elif name.endswith(SUB_KEY) or TsharkParser._is_top_level_protocol_structure(layer):
                    currentLayerTree = layer
                elif name.endswith(RAW_KEY) and pc.is_raw_field_value(layer):
                    currentLayerRaw = layer
                elif currentLayerName == name:
                    currentLayerInterpreted = layer
                else:
                    # append all superfluous fields to the supplement
                    currentLayerSupplement.append((name, layer,))

            if not currentLayerName:
                raise ValueError(f"JSON broken: Encountered field with no name: {groupedFields}.")
            if not currentLayerRaw:
                # if this is a record structure like smb's 'Requested Dialects', then descend into it and continue
                if isinstance(currentLayerTree, List) and not currentLayerSupplement:
                    sublayer = TsharkParser._parse_layer_structure(currentLayerTree, pc)
                    if sublayer:
                        fields.extend(sublayer)
                    continue

                # The following warning can be filtered by
                # nemere.validation.dissectionHandler.DissectionHandler._dissectTrace
                # through adding the appropriate field name to the PSEUDOFIELDS attribute of the ParsingConstants class
                # for the respective tshark version and protocol
                isZeroLengthField = (currentLayerInterpreted == "" or currentLayerInterpreted is None) and (
                        currentLayerTree is None or len(currentLayerTree) == 0)
                isIgnoreField = (
                    currentLayerName in pc.PSEUDOFIELDS
                    or currentLayerName in pc.INCOMPLETEFIELDS
                    or currentLayerName.startswith('_ws.')
                    or currentLayerName.startswith('expert.')
                )
                if not isZeroLengthField and not isIgnoreField:
                    baseEntries = [entry for entry in layersInFrame
                                   if TsharkParser._field_basename(entry[0]) == currentLayerName]
                    warnings.warn(DissectionBroken(
                        f"JSON broken: Encountered field with no raw value: {currentLayerName}.",
                        baseEntries
                    ))

            TsharkParser._construct_and_append_layer(fields,
                                                  currentLayerName, currentLayerRaw, currentLayerInterpreted,
                                                  currentLayerTree, currentLayerSupplement, pc)

        return sorted(fields, key=lambda f: f.offset) if len(fields) > 0 else None


    @staticmethod
    def _is_top_level_protocol_structure(layer):
        """Check if it looks like a top-level protocol structure."""
        return (isinstance(layer, list) and
                all(isinstance(sublayer, tuple) and isinstance(sublayer[0], str) for sublayer in layer))


    @staticmethod
    def _is_record_field_structure(layer):
        """
        Check if it looks like a record field protocol structure. E.g., DNS Queries.

        >    ('Queries',
        >     [('guerrero-jordan.smith-gonzales.net: type A, class IN',
        >       [('dns.qry.name_raw',
        >    ...
        """
        return (isinstance(layer, list) and
                all(isinstance(sublayer, tuple) and isinstance(sublayer[0], str) and isinstance(sublayer[1], list) and
                all(isinstance(subsublayer, tuple) and isinstance(subsublayer[0], str) for subsublayer in sublayer[1])
                for sublayer in layer))

    @staticmethod
    def _is_ignore_field(layerName: str):
        return (
            layerName.startswith('dns.opt.ext_error.') or layerName.startswith('_ws.')  # '_ws.expert.'
            or layerName.startswith('dcerpc.')  # examples: 'dcerpc.nt.open_frame', 'dcerpc.nt.close_frame',
            or layerName.startswith('tcp.options.sack.dsack')
        )

    @staticmethod
    def _construct_and_append_layer(fields: List['Field'],
                                 layerName, layerRaw, layerInterpreted,
                                 layerTree, layerSupplement,
                                 parsing_constants: Optional[ParsingConstants] = None):
        pc = parsing_constants if parsing_constants is not None else parsingConstants
        if layerRaw is None or TsharkParser._is_ignore_field(layerName):
            warning = TsharkParser._warning_feedback(layerName, layerTree, layerInterpreted, pc)
            if warning:
                warnings.warn(UserWarning(warning))
        else:
            raw_length = int(layerRaw[2])
            if raw_length == 0 and isinstance(layerRaw[0], str) and len(layerRaw[0]) > 0 and layerName in ('cotp.segment_data', 'tcp.segment_data'):
                raw_length = len(layerRaw[0]) // 2

            fields.append(Field(
                name=layerName,
                raw=layerRaw[0], offset=int(layerRaw[1]), length=raw_length,
                value3=layerRaw[3], value4=layerRaw[4],
                data_source_idx=layerRaw[5] if len(layerRaw) >= 6 else None,
                interpretation=layerInterpreted,
                subfields=TsharkParser._parse_layer_structure(layerTree, pc),
                supplement=layerSupplement if len(layerSupplement) > 0 else None
            ))
            # noinspection bad-argument-type
            if fields[-1].subfields is not None and len(fields[-1].subfields) == 0:
                warnings.warn(UserWarning(
                    f"Field with empty but non-None subfields appended: {layerName}, {layerRaw[1]}, {layerRaw[2]}"))

    @staticmethod
    def _warning_feedback(currentLayerName: str, currentLayerTree: dict, currentLayerInterpreted: Any = None,
                          parsing_constants: Optional[ParsingConstants] = None) -> Optional[str]:
        pc = parsing_constants if parsing_constants is not None else parsingConstants
        if TsharkParser._is_ignore_field(currentLayerName):
            return None
        if (currentLayerInterpreted == "" or currentLayerInterpreted is None) and (
                currentLayerTree is None or len(currentLayerTree) == 0):
            return None
        if currentLayerTree is None:
            # Fine for:
            if currentLayerName not in pc.INCOMPLETEFIELDS:
                return f"Ignoring incomplete field {currentLayerName}."
        else:
            # Fine for:
            if currentLayerName not in [
                'Timestamps', 'Maximal Share Access Rights', 'Guest Maximal Share Access Rights', 'smb.fid',
                'smb.nt.notify.watch'
            ]:
                return f"Field {currentLayerName} with tree ignored:\n {pprint.pformat(currentLayerTree)}"

    @staticmethod
    def _assign_parents(frameLayer: Union['Frame', 'Layer'], depth: int = 0, max_depth: int = 100):
        if depth > max_depth:
            raise RecursionError(f"Maximum recursion depth {max_depth} reached in _assignParents.")

        if isinstance(frameLayer, Layer):
            if frameLayer.subfields:
                for subfield in frameLayer.subfields:
                    subfield.parent = frameLayer
                    TsharkParser._assign_parents(subfield, depth + 1, max_depth)
        elif isinstance(frameLayer, Frame):
            if frameLayer.layers:
                for layer in frameLayer.layers:
                    layer.parent = frameLayer
                    TsharkParser._assign_parents(layer, depth + 1, max_depth)

    @staticmethod
    def _super_raw(frameLayer: Union['Frame', 'Layer'], depth: int = 0, max_depth: int = 100) -> Union['Frame', 'Layer']:
        if depth > max_depth:
            raise RecursionError(f"Maximum recursion depth {max_depth} reached in _superRaw.")

        if isinstance(frameLayer, Frame):
            if not frameLayer.raw:
                raise ValueError(f"No raw value present in frame {frameLayer.number}.")
            return frameLayer
        elif isinstance(frameLayer, Layer):
            if isinstance(frameLayer, Field) and frameLayer.raw:
                return frameLayer
            if frameLayer.parent:
                return TsharkParser._super_raw(frameLayer.parent, depth + 1, max_depth)
        raise ValueError(f"No raw value found for layer {frameLayer.name if hasattr(frameLayer, 'name') else frameLayer}.")

    @staticmethod
    def fix_broken_raw_values(frame: 'Frame'):
        """Fixes raw values that were missing or incorrectly calculated during dissection."""
        for field in frame.walk_layers():
            # if isinstance(field, Field) and field.raw is None:
            if isinstance(field, Field) and (field.raw is None or len(field.raw) != field.length * 2):
                # find a parent with a raw value
                if field.parent is None:
                    continue
                superfield = TsharkParser._super_raw(field.parent)
                while isinstance(superfield, Field) and (superfield.raw is None or len(superfield.raw) != superfield.length * 2):
                    if superfield.parent is None:
                        break
                    superfield = TsharkParser._super_raw(superfield.parent)
                soffset = superfield.offset if isinstance(superfield, (Field, Layer)) else 0
                superfieldHexOffset = (field.offset - soffset) * 2
                field.raw = superfield.raw[superfieldHexOffset:superfieldHexOffset+field.length*2]
                field.original_raw = field.raw
                # warnings.warn(f"Fixed raw value of field {field.name} in frame {frame.number} to {field.raw}.")


@dataclass
class Frame:
    """Represents a parsed network packet frame with access to layers, protocols, and raw data"""
    raw: str
    protocol_stack: List[str]
    metadata: Dict
    layers: List['Layer']
    json: List[Tuple[Any,Any]]

    @property
    def length(self):
        framelen = self.metadata['frame.len']
        if not framelen.isdigit():
            raise ValueError("Invalid frame length value in dissector result.")
        return int(self.metadata['frame.len'])

    @property
    def protocols(self):
        """
        Ignore in protocolStack:
        * 'ethertype'
        * 'data' (after icmp)

        :return: "Clean" protocolStack.
        """
        return list(filter(lambda protocol: protocol not in parsingConstants.IGNORE_IN_PROTOCOL_STACK, self.protocol_stack))

    @property
    def number(self) -> int:
        return int(self.metadata['frame.number'])

    @property
    def epoch(self) -> float:
        return parsingConstants.parse_time_epoch(self.metadata['frame.time_epoch'])

    @staticmethod
    def walk_fields(layer: 'Layer') -> Generator['Field',None,None]:
        if isinstance(layer, Field):
            yield layer
        if isinstance(layer.subfields, Iterable):
            for subfield in layer.subfields:
                yield from Frame.walk_fields(subfield)

    def walk_layers(self) -> Generator['Field',None,None]:
        if self.layers:
            for layer in self.layers:
                yield from Frame.walk_fields(layer)

    def get_fields_by_name(self, name: str) -> List['Field']:
        """from walked fields"""
        return [walkedField for walkedField in self.walk_layers() if walkedField.name == name]

    def get_fields_by_offset(self, offset: int) -> List['Field']:
        """
        from walked fields

        Example usage:
        > # smb: input/net-2009-11-13-09_24_smb_maxdiff-100.pcap
        > # 85 131 ['smb.bcc', 'smb.account']
        > # 89 111 ['smb.bcc', 'smb.native_os']
        > # 91 123 ['smb.service', 'smb.native_fs']
        """
        return [walkedField for walkedField in self.walk_layers()
                if walkedField.offset <= offset < walkedField.offset + walkedField.length]

    ### ### ###

    def _is_frame_length_match(self, someField: Any) -> bool:
        return (isinstance(someField, Field)
                and someField.offset + someField.length == self.length)

    @staticmethod
    def _is_offset_and_length_match(fieldA: Any, fieldB: Any) -> bool:
        return (isinstance(fieldA, Field) and isinstance(fieldB, Field)
                and fieldA.offset == fieldB.offset and fieldA.length == fieldB.length)

    @staticmethod
    def _flatten_fields(layer: 'Layer') -> Generator['Field',None,None]:
        if isinstance(layer.subfields, Sequence) and len(layer.subfields) > 0:
            # in case all (assuming ordered) subfields have the offset of field, yield the field
            # noinspection not-iterable
            if (isinstance(layer, Field)
                    and all(
                        isinstance(subfield, Field) and subfield.offset == layer.offset for subfield in layer.subfields
                    )):
                yield layer
                return
            to_yield: List[Generator] = list()
            to_yield.append(Frame._flatten_fields(layer.subfields[0]))
            last_yield = layer.subfields[0]
            for subField in layer.subfields[1:]:
                # a real subsequent field: offset strictly greater than last field's coverage
                if subField.offset > last_yield.offset and subField.offset >= last_yield.offset + last_yield.length:
                    to_yield.append(Frame._flatten_fields(subField))
                    last_yield = subField
                elif subField.offset == last_yield.offset and subField.length > last_yield.length:
                    # replace the last entry by the longer one that just came up
                    replaced_names = ", ".join([f.name for f in to_yield[-1]])
                    logging.getLogger(__name__).debug(
                        f"Replace fields {replaced_names} by subfields of {subField.name} at offset {subField.offset}")
                    to_yield[-1] = Frame._flatten_fields(subField)
                    last_yield = subField
                # else:
                #     print(f"Ignoring field {field.name} with offset {field.offset}")
            if isinstance(layer, Field):
                # check full coverage of layer
                flatFields = list()
                offsetmapGenerator = OffsetMap(layer)
                for subField in to_yield:
                    for subfield in subField:
                        offsetmapGenerator.remove_offset(subfield)
                        flatFields.append(subfield)
                        logging.getLogger(__name__).debug(f"Add to flattened fields: {subfield.name} with offset {subfield.offset}")
                
                # Enhanced gap healing: more aggressive/transparent handling
                if offsetmapGenerator.has_gaps():
                    if layer.name in parsingConstants.KNOWNNONCOVERED:
                        dummyFields = offsetmapGenerator.heal_uncovered_fields()
                        warnings.warn(DissectionHealed(
                            f"Healed gaps in {layer.name} by adding {len(dummyFields)} dummy fields.",
                            layer_name=layer.name,
                            dummy_fields=dummyFields,
                        ))
                        flatFields.extend(dummyFields)
                        flatFields.sort(key=lambda f: f.offset)
                        offsetmapGenerator.clear_offset_map()
                    elif layer.name not in parsingConstants.IGNORENONCOVERED and layer.name not in parsingConstants.FLATTEN_SUBFIELDS_WITH_GAPS:
                        logging.getLogger(__name__).warning(
                            f"Dissection gaps found in {layer.name} at offsets {offsetmapGenerator.offsetmap}. "
                            "Consider adding this layer to KNOWNNONCOVERED if gaps are expected."
                        )
                        # Optionally: we could still choose to return the layer itself if gaps are critical
                
                if not offsetmapGenerator.has_gaps() or layer.name in parsingConstants.FLATTEN_SUBFIELDS_WITH_GAPS:
                    for subField in flatFields:
                        if subField.name in parsingConstants.IGNORE_WHEN_FLATTENING:
                            # completely ignore
                            continue
                        yield subField
                else:
                    if layer.name not in parsingConstants.IGNORENONCOVERED:
                        warnings.warn(DissectionInconclusive(
                            message=f"Field {layer.name} not fully covered by subfields. Returning field itself",
                            offsetmap=offsetmapGenerator.offsetmap))
                    yield layer
            else:
                for subField in to_yield:
                    yield from subField
        else:
            yield layer

    def flatten_layers(self) -> Generator['Field',None,None]:
        """
        :return: a list of the deepest unambiguous protocol/field layers.
            Ensures that only one assignment of an offset to a subfield exists within one super-field.
        """
        logging.getLogger(__name__).debug(f"Flattening layers of frame #{self.number}")
        active_layers = [
            l for l in self.layers
            if l.name not in parsingConstants.IGNORE_WHEN_FLATTENING
            and not (l.name == 'data' and l.offset == 0 and l.name not in self.protocols)
        ]
        for layer, nextlayer in zip(active_layers[:-1], active_layers[1:]):
            # for handling the special cases:
            #   * udp.payload: last of layer's field.offset + .length == next layer .offset + .length
            #   * raw: field.offset + .length == final layer .offset + .length
            #   * nbss
            if self._is_frame_length_match(layer) and (layer.subfields is None or len(layer.subfields) == 0):
                # Warn only if this behavior is unexpected:
                if layer.name not in ["raw"]:
                    warnings.warn(f"Layer {layer.name} matches with frame length and is ignored")
                continue
            if layer.name in parsingConstants.IGNORE_WHEN_FLATTENING:
                # completely ignore
                continue
            layer_to_flatten = layer
            if layer.subfields and Frame._is_offset_and_length_match(layer.subfields[-1], nextlayer):
                # handle payload fields that are a duplicate of the subsequent field (e.g., udp.payload)
                removed = layer.subfields[-1]
                layer_to_flatten = copy.copy(layer)
                layer_to_flatten.subfields = list(layer.subfields[:-1])
                warnings.warn(DissectionHealed(
                    f"Remove payload duplicate {removed.name} from {layer.name}.",
                    layer_name=layer.name,
                ))
            yield from Frame._flatten_fields(layer_to_flatten)
        # handle final field / completely ignore if in IGNORE_WHEN_FLATTENING
        if len(active_layers) > 0:
            upmost: Field = active_layers[-1]
            # yield from Frame._flattenFields(upmost)
            yielded_fields = list(Frame._flatten_fields(upmost))
            yield from yielded_fields

            # handle broken frames, i.e., containing tcp.segment_data or cotp.segment_data
            segment_data = Frame.check_for_broken_frame(upmost)
            if segment_data and segment_data not in yielded_fields:
                # yield the segment_data as its own "protocol layer"
                yield segment_data

    @staticmethod
    def check_for_broken_frame(upmost: Layer) -> Union[Field,bool]:
        # In case of a missing previous TCP segment, Wireshark does not try to parse the application protocol,
        #   but keep the payload only as 'tcp.segment_data'. However, it does not include this field in the
        #   TCP layer's length value, and also the raw bytes are not accounted for in tcp_raw. So it creates a
        #   mismatch of the dissected vs. raw protocol bytes for tcp. We fix this here, specifically.
        #   see also `FrameInspector._layerCoverageSpecialTreatmentPostHook()`
        if upmost.name == 'tcp':
            if upmost.subfields:
                segment_data = next(
                    filter(lambda framelayer: framelayer.name in ('tcp.segment_data', 'tcp.payload'), upmost.subfields),
                    False
                )
                return segment_data
            return False
        elif upmost.name == 'cotp':
            if upmost.subfields:
                segment_data = next(
                    filter(lambda framelayer: framelayer.name in ('cotp.segment_data',), upmost.subfields),
                    False
                )
                return segment_data
            return False
        return False


class DissectionInconclusive(UserWarning):
    def __init__(self, message, offsetmap=None):
        """

        :param message: Warning message
        :param offsetmap: Offsets that are not covered by any field in the parsed layer.
        """
        self.offsetmap = offsetmap
        super().__init__(message)


class DissectionBroken(UserWarning):
    def __init__(self, message, baseEntries=None):
        """

        :param message: Warning message
        :param baseEntries: Fields in this layer with the same field (base) name.
        """
        self.base_entries = baseEntries
        super().__init__(message)


class DissectionHealed(UserWarning):
    def __init__(self, message, layer_name: Optional[str] = None, dummy_fields: Optional[List['Field']] = None):
        """
        Warning emitted when gaps in a layer are healed by adding dummy fields.

        :param message: Warning message
        :param layer_name: Name of the layer that had gaps healed
        :param dummy_fields: List of dummy fields added to heal gaps
        """
        self.layer_name = layer_name
        self.dummy_fields = dummy_fields
        super().__init__(message)


class FrameInspector:
    """
    Class to validate offset and lengths for consistency, search for protocol layers and extract information from
    their dissection, and retrieving overall information about the raw content of the fields in the frame.
    """

    def __init__(self, frame: Frame):
        self.frame = frame

        if not self.validate_stack():
            print(f"{FAIL}Stack invalid{ENDC} for frame {self.frame.number} (parsed from tshark metadata vs. existing layers in tshark dissection):")
            print(f"{self.frame.protocols} vs. {[layer.name for layer in self.frame.layers if layer.name not in parsingConstants.IGNORE_IN_PROTOCOL_STACK]}")
        try:
            if not self._validate_layers_coverage():
                print(f"{FAIL}Invalid layer offsets and length{ENDC} for frame {self.frame.number}")
        except ValueError as e:
            print(FAIL + str(e) + ENDC + f" in frame {frame.number}")

        for layer in self.frame.layers:
            warningPropagation: List[SyntaxWarning] = list()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                FrameInspector._validate_layer_scope(layer)
                for warn in w:  # type: warnings.WarningMessage
                    if isinstance(warn.message, SyntaxWarning):
                        warningPropagation.append(warn.message)
            for warn in warningPropagation:
                warnings.warn(f"{warn} in frame {self.frame.number}")
        try:
            # All of this is just warning handling for `self._validateFlattenedFrame()`
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                if not self._validate_flattened_frame():
                    print(f"{FAIL}Invalid flattened field sequence{ENDC} for frame {self.frame.number}")
                if len(w) > 0:
                    for warning in filter(lambda onewarn: issubclass(onewarn.category, DissectionInconclusive), w):
                        print(f"{WARNING}Warning:{ENDC} {warning.message} for frame {self.frame.number}", end="")
                        if warning.message.offsetmap:
                            print(" with uncovered offsets:", warning.message.offsetmap)
                        else:
                            print(".")
        except ValueError as e:
            # print("\n\n")
            print(FAIL + str(e) + ENDC + f" in frame {frame.number}")
            # print("Please investigate 'self' (FrameInspector).\n")
            # IPython.embed()
        # Validate that the "raw/hex values" match the length attribute
        # (flatten_layers() warnings were already handled in _validate_flattened_frame() above)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DissectionHealed)
            warnings.simplefilter("ignore", DissectionInconclusive)
            if not self.validate_raw_values():
                print(f"{FAIL}Mismatching raw values{ENDC} for frame {self.frame.number} (dissection, original):")
                print(*colore_diff("".join(self.assembled_raw_values()), self.frame.raw), sep="\n")

        # print(f"{OKGREEN}Frame {frame.frame.number} inspection finished{ENDC}")

    def validate_stack(self) -> bool:
        return self.frame.protocols == [
            layer.name for layer in self.frame.layers
            if layer.name not in parsingConstants.IGNORE_IN_PROTOCOL_STACK
            and not (layer.name == 'data' and layer.offset == 0 and layer.name not in self.frame.protocols)
        ]

    def protocol_map(self, target_offset: int) -> List[Field]:
        # Collect all layers where the offset falls within the layer's range
        matching_layers = [
            layer for layer in self.frame.layers
            if isinstance(layer, Field) and layer.offset <= target_offset < layer.offset + layer.length
        ]
        return matching_layers

    @staticmethod
    def _check_layer(matching_layers: List[Field], layerField: Union[Layer, Field], offset: int):
        # Check only Field instances and ignore any other types
        if isinstance(layerField, Field):
            # Check if target offset is within the layer's range
            if layerField.offset <= offset < layerField.offset + layerField.length:
                matching_layers.append(layerField)

        # If the layer has subfields, recurse into them
        if layerField.subfields:
            for sublayer in layerField.subfields:
                FrameInspector._check_layer(matching_layers, sublayer, offset)

    def field_map(self, target_offset: int) -> List[Field]:
        matching_layers = []

        # Start checking each top-level layer
        for layer in self.frame.layers:
            FrameInspector._check_layer(matching_layers, layer, target_offset)

        return matching_layers

    def frame_map(self) -> List[Tuple[int, List[Field]]]:
        return [(offset, self.field_map(offset)) for offset in range(self.frame.length)]

    def _layer_coverage_special_treatment_post_hook(self, last_offset) -> int:

        # Ethernet Frame Check Sequence (eth.fcs) at the end of the frame
        ethLayers = filter(lambda framelayer: framelayer.name == "eth", self.frame.layers)
        for eth in ethLayers:  # type: Layer
            ethFields = filter(lambda sublayer: sublayer.name == "eth.fcs", eth.subfields)
            for fcsField in ethFields:  # type: Field
                if fcsField.offset == last_offset:
                    # in all likelihood this matches only once:
                    last_offset += fcsField.length

        # TCP / COTP with undissected payload, see also Frame.flattenLayers()
        active_layers = [
            l for l in self.frame.layers
            if l.name not in parsingConstants.IGNORE_WHEN_FLATTENING
            and not (l.name == 'data' and l.offset == 0 and l.name not in self.frame.protocols)
        ]
        upmost: Layer = active_layers[-1] if len(active_layers) > 0 else self.frame.layers[-1]
        segment_data = Frame.check_for_broken_frame(upmost)
        # there exists no layer above tcp in the dissection
        if segment_data:
            if isinstance(segment_data, Field) and segment_data.offset == last_offset:
                last_offset += segment_data.length

        return last_offset

    def _validate_layers_coverage(self) -> bool:
        """
        :return: True if all *root* layer offsets and lengths are consistent,
            i.e., has no gaps and matches the length.
            fields may overlap, however.
        """

        # Initialize variables to track current offset position
        current_offset = 0
        lastLayerName = "frame start"
        for layer in self.frame.layers:
            if (
                not isinstance(layer, Field)
                or layer.name in parsingConstants.IGNORE_WHEN_FLATTENING
                or (layer.name == 'data' and layer.offset == 0 and layer.name not in self.frame.protocols)
            ):
                continue
            if layer.offset > current_offset:
                # Get the frame and its number
                parent = layer.parent
                while isinstance(parent, Layer):
                    parent = parent.parent
                framenumber = parent.number if isinstance(parent, Frame) else 'unknown'

                raise ValueError(
                    f"Layer '{layer.name}' in frame #{framenumber} has an inconsistent offset {layer.offset}. "
                    f"Expected at most: {current_offset} after {lastLayerName}.")
            current_offset = max(current_offset, layer.offset + layer.length)
            lastLayerName = layer.name

        current_offset = self._layer_coverage_special_treatment_post_hook(current_offset)

        # Final check: the sum of lengths should equal total length
        if current_offset != self.frame.length:
            raise ValueError(
                f"Total length of layers ({current_offset}) does not match frame {self.frame.number} length ({self.frame.length}).")

        return True

    @staticmethod
    def _first_node_field(layer: Layer, reverse = False) -> Optional[Field]:
        """
        :return: The first (or last) field of the layer that potentially has subfields
        """
        # print(layer.name)
        # breadth first
        if isinstance(layer, Field):
            return layer
        subfields = layer.subfields if not reverse else list(reversed(layer.subfields))
        # in case it is not already a field
        for subfield in subfields:
            if isinstance(subfield, Field):
                return subfield
        # in case no subfields are fields
        for subfield in subfields:
            nextlayer = FrameInspector._first_node_field(subfield, reverse)
            if nextlayer is not None:
                return nextlayer
        return None

    @staticmethod
    def _validate_layer_scope(layer: Layer) -> bool:
        """
        :return: True if the subfields of the layer are completely covered by the layer's offset and length.
            The check is not exhaustive and might accept malformed layers if its inner layers are valid.
        """
        if not isinstance(layer, Field):
            warnings.warn(f"{layer.name} is not a field")
            return True
        if layer.subfields is None or len(layer.subfields) == 0:
            warnings.warn(f"{layer.name} has no subfields")
            return True

        firstNodeFields = [FrameInspector._first_node_field(subfield) for subfield in layer.subfields]
        firstNodeFields = [field for field in firstNodeFields if field is not None]
        if len(firstNodeFields) == 0:
            warnings.warn(f"{layer.name} has no subfields")
            return True
        for nodeField in firstNodeFields:
            if not isinstance(nodeField, Field):
                fieldName = nodeField.name if isinstance(nodeField, Layer) else nodeField
                warnings.warn(SyntaxWarning(f"Subfield {fieldName} is not a node"))
                continue
            if nodeField.offset < layer.offset:
                warnings.warn(SyntaxWarning(f"Start of subfield {nodeField.name} is before layer {layer.name} start"))
                return False

        lastNodeFields = [FrameInspector._first_node_field(subfield, True) for subfield in layer.subfields]
        lastNodeFields = [field for field in lastNodeFields if field is not None]
        layerEnd = layer.offset + layer.length
        fieldEnd = 0
        for nodeField in lastNodeFields:
            if not isinstance(nodeField, Field):
                fieldName = nodeField.name if isinstance(nodeField, Layer) else nodeField
                warnings.warn(SyntaxWarning(f"Subfield {fieldName} is not a node"))
                continue
            # Allow segment_data fields (e.g. cotp.segment_data, tcp.segment_data) to extend beyond layer boundary
            if nodeField.name in ('cotp.segment_data', 'tcp.segment_data'):
                continue
            fieldEnd = nodeField.offset + nodeField.length
            if layerEnd < fieldEnd:
                warnings.warn(SyntaxWarning(f"End of subfield {nodeField.name} is after layer {layer.name} end"))
                return False

        warnings.warn(f"Finished with offset {fieldEnd} of layer with end offset {layerEnd}.")
        return True

    def _validate_flattened_frame(self) -> bool:
        """
        :return: True if all flattened layer/field offsets and lengths are consistent,
            i.e., has no gaps and matches the length
        """
        flattenedLayers = list(self.frame.flatten_layers())
        for layer in flattenedLayers:
            if not isinstance(layer, Field):
                raise ValueError(f"{layer.name} is not a Field")

        current_offset = 0
        lastLayerName = "frame start"
        for layer in sorted(flattenedLayers, key=lambda f: f.offset):
            if layer.offset != current_offset:
                raise ValueError(
                    f"Layer '{layer.name}' has an inconsistent offset {layer.offset}. "
                    f"Expected: {current_offset} after {lastLayerName}.")
            current_offset += layer.length
            lastLayerName = layer.name

        # Final check: the sum of lengths should equal total length
        if current_offset != self.frame.length:
            raise ValueError(
                f"Total length of layers ({current_offset}) does not match frame length ({self.frame.length}).")

        return True

    def validate_raw_values(self):
        return "".join(self.assembled_raw_values()) == self.frame.raw

    def assembled_raw_values(self) -> List[str]:
        """
        Example usage:
        > for insp in inspectors:
        >    if not insp.validateRawValues():
        >        print(*coloreDiff("".join(insp.flattenedRawValues()), insp.frame.raw), sep="\n")
        """
        return [flatField.raw for flatField in self.assemble_fields_by_raw_values()]

    def flattened_field_list(self) -> List[Tuple[str, int, int]]:
        return [(flatField.name, flatField.offset, flatField.length) for flatField in
                sorted(self.frame.flatten_layers(), key=lambda f: f.offset)]

    def full_field_list(self) -> List[Tuple[str, int, int]]:
        return [(fullField.name, fullField.offset, fullField.length) for fullField in
                sorted(self.frame.walk_layers(), key=lambda f: f.offset)]

    def layer_offsets(self) -> List[Tuple[str, int, int]]:
        return [(layer.name, layer.offset, layer.length) for layer in self.frame.layers if isinstance(layer, Field)]

    def assemble_fields_by_raw_values(self) -> List[Field]:
        flatFields = [flatField for flatField in sorted(self.frame.flatten_layers(), key=lambda f: f.offset)]
        for flatField in flatFields:
            if flatField.raw is None:
                raise ValueError(f"Field '{flatField.name}' has no raw value.")

        return flatFields

    def inspect_uncovered_offsets(self) -> Generator[Tuple[int, int, str, str], None, None]:
        """
        Inspect fields that are not fully covered by subfields.

        Example usage:
        > notfullycovered = [entry for insp in dissectionHandler.inspectors for entry in insp.inspectUncoveredOffsets()]
        > print(tabulate(notfullycovered, headers=["Frame number", "gap offset", "field before", "after gap"]))

        :returns generator of tuple (
                * frame number,
                * uncovered offset,
                * field name before uncovered,
                * field name after uncovered offset
            )
        """
        with warnings.catch_warnings(record=True) as allWarns:
            warnings.simplefilter("always")
            # run method to trigger warnings
            _ = list(self.frame.flatten_layers())
            diWarns = filter(lambda w: isinstance(w.message, DissectionInconclusive), allWarns)
            msgoffs = {offset: [
                self.field_map(offset - 1)[-1] if self.field_map(offset - 1) else None,
                self.field_map(offset + 1)[-1] if self.field_map(offset + 1) else None
                     ] for wrng in diWarns for offset in wrng.message.offsetmap}
            for offset, prefld in msgoffs.items():
                names = [preField.name if preField else None for preField in prefld]
                yield self.frame.number, offset, *names,
