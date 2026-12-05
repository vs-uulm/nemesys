"""
Legacy Message Parser Module {protocolSchemas|messageInterpretation} Implementation.
DEPRECATED! For reference only! Used in scripts/check_parse-compare.py

This module contains parser implementations for network protocol messages within the nemere validation framework.
It provides concrete implementations of the ParsedMessage interface to interpret tshark-dissected frames according to
specific protocol schemas (message types defined in parsingConstants).

Core Responsibilities:
    - Parse PCAP files using tshark via streaming or oneshot modes
    - Convert raw dissection JSON into validated ParsedMessage objects
    - Support comparison between legacy parsers and hierarchical parsers for compatibility testing
    - Handle dissection errors with specialized exception types (Insufficient, TemporaryFailure, Incomplete)

Key Features:
    - DirectParsedMessage: Legacy parser implementation using pyshark-like parsing pattern
    - parseMultiple(): Process multiple packets through a persistent tshark connection
    - parseOneshot(): Single-file or batch parsing without stateful connections
    - Protocol-specific hooks for post-processing field values

Integration Points:
    Works with SpecimenLoader to load PCAP files and feeds DissectionHandler for validation pipelines.
    Supports message type identification via MessageTypeIdentifiers and provides consistent interfaces
    regardless of the underlying dissection process used (streaming vs file-based).

Usage in Validation Workflow:
    1. Create SpecimenLoader from PCAP filename
    2. Call parseMultiple() or parseOneshot() to generate validated message objects
    3. Compare results against expected schemas using getTypeSequence/getFieldSequence methods

See Also:
    nemere.validation.DissectedMessage - Current implementation with flattened layer support
    nemere.validation.ParsedMessage - Abstract base interface all parsers implement
    nemere.validation.DissectionHandler - High-level orchestrator using parser outputs
"""
import os
import json, logging
import string
import warnings
from typing import List, Tuple, Dict, Set, Union, Any, Optional
from pprint import pprint
import IPython

from nemere.core.message import RawMessage, AbstractMessage

from nemere.validation import DissectionInvalidError, SOURCE_KEY, LAYERS_KEY, FRAME_KEY, PROTOCOLS_KEY, RAW_KEY
from nemere.validation.tsharkConnector import TsharkConnector, TsharkOneshot
from nemere.core import LINKTYPES
import nemere.validation.parsedMessage


logging.getLogger(__name__).setLevel(logging.DEBUG)


class DissectionInsufficient(DissectionInvalidError):
    """
    The dissection worked, but the dissector worked insufficiently for the message.
    """
    pass


class DissectionTemporaryFailure(DissectionInvalidError):
    """
    Dissection was invalid this time, but this is only temporary. Typically, a second try should be successful.
    """
    pass


class DissectionIncomplete(DissectionInvalidError):
    """
    The parsing of the dissection was not complete.
    This typically happens if the parser does not know parts of the dissector which behave non-standard.
    """
    def __init__(self, message, rest: Optional[str] = None,
                 invalidParsedMessage: Optional['DirectParsedMessage'] = None):
        super().__init__(message)
        self.rest = rest
        self.invalid_parsed_message = invalidParsedMessage


class DirectParsedMessage(nemere.validation.parsedMessage.ParsedMessage):
    """
    NOTE: This is a deprecated legacy parser. Use nemere.validation.dissectedMessage.DissectedMessage instead!

    Transition from DirectParsedMessage to ParsedMessage Architecture

    The refactoring moved the package from a monolithic parser implementation toward a modular, extensible design:

    Architecture Before (DirectParsedMessage):
        - Single concrete implementation bundled all parsing logic
        - Mixed concerns: interface definition AND tshark dissection details in one class
        - Harder to add new protocol handlers without duplicating shared behavior

    Architecture After (ParsedMessage ABC + DissectedMessage):
        1. ParsedMessage (Abstract Base Class)
           - Defines the pure interface contract for all message representations
           - Implements common utilities like getCompatibleConstants(), closetshark()
           - Provides base attributes: _tshark, _constants, message, protocolname, etc.

        2. DissectedMessage (Concrete Implementation)
           - Implements interface using tsharkParser.Frame/Field data structures
           - Uses flattened layers for efficient field access
           - Handles hierarchical dissection results with proper offset management

        3. DirectParsedMessage (Legacy Compatibility)
           - Retained only for baseline comparison during validation (check_parse-compare.py)
           - Acts as reference implementation, not production target

    The static methods are not thread-safe! Do only use them in a single thread implementation!
    """

    def __init__(self, message: Union[RawMessage, None], layernumber:int=2,
                 failOnUndissectable:bool=True,
                 linktype:int= LINKTYPES['ETHERNET']):
        """
        Construct a new DirectParsedMessage for ``message``.

        :param message: The raw message to be parsed.
        :param layernumber: Message layer to be considered by the dissection.
            The default is 2, -1 is the upmost layer.
        :param failOnUndissectable: If the protocol in layernumber has no known dissector (one field: 'data'), fail.
        """
        warnings.warn("This method uses a legacy implementation of ground truth parsing from tshark.\n"
                      "Consider whether this is really what you want.\n"
                      "Test the new parser with scripts/check_parse-json.py")

        super().__init__(message, layernumber)
        self._fieldsflat = None
        self._dissectfull = None
        self.__failOnUndissectable = failOnUndissectable
        if message:
            self._parse(linktype)


    @staticmethod
    def _get_element_by_name(listoftuples: List[Tuple[Any, Any]], name: str) -> List[Union[str, List]]:
        """
        Search a list of tuples for name as the first element of one or multiple tuples.

        >>> import sys
        >>> sys.path.extend(['tests/resources', '../tests/resources'])
        >>> # noinspection PyUnresolvedReferences
        >>> from json_listoftuples_testcases import testjsons
        >>> from nemere.validation.legacy.messageParser import DirectParsedMessage
        >>> for tjson in testjsons:
        ...     elements = DirectParsedMessage._get_element_by_name(tjson, "smb.cmd")
        ...     if elements:
        ...         print(elements)
        ['71']
        ['74', 'ff']
        ['73', '75', 'ff']
        >>> for tjson in testjsons:
        ...     elements = DirectParsedMessage._get_element_by_name(DirectParsedMessage._get_element_by_name(tjson, "_source"), "layers")
        ...     if elements:
        ...         print(elements)
        [('frame_raw', ['000000000000000000000000080045000039000040004011b4980a0d72010a0d000113a4003500259e126...

        :param listoftuples: list of tuples in format [(key, value), (key, value), (key, value)]
        :param name: The key to search for.
        :return: list of values
        """
        # with open("reports/JSONlistoftuples.txt", "a") as jsonfile:
        #     jsonfile.write(repr(listoftuples) + "\n")
        foundvalues = list()

        # remove 'list of single list' (as this might appear as a result of tshark's json output)
        while isinstance(listoftuples, list) and \
                len(listoftuples) == 1 and \
                isinstance(listoftuples[0], list):
            listoftuples = listoftuples[0]

        # get values
        try:
            for k, v in listoftuples:
                if name == k:
                    foundvalues.append(v)
        except ValueError:
            raise ValueError("could not parse as list of tuples: {}".format(listoftuples))

        # remove 'list of single list' (as this might appear as a result of tshark's json output)
        while isinstance(foundvalues, list) and \
                len(foundvalues) == 1 and \
                isinstance(foundvalues[0], list):
            foundvalues = foundvalues[0]

        return foundvalues


    ###  #############################################
    ###  Parsing stuff
    ###  #############################################


    def _parse(self, linktype = LINKTYPES['ETHERNET']):
        """
        Dissect write self.message.data to the tshark process and parse the result.
        """
        DirectParsedMessage._parse_multiple([self.message], target=self, layer=self.layernumber,
                                           linktype=linktype)
        return None


    @staticmethod
    def parse_multiple(messages: List[RawMessage], layer=-1, failOnUndissectable=True,
                      linktype=LINKTYPES['ETHERNET']) -> Dict[RawMessage, 'DirectParsedMessage']:
        """
        Bulk create ParsedMessages in one tshark run for better performance.

        :param failOnUndissectable:
        :param messages: A list of messages to be dissected.
        :param layer: Protocol layer to parse, default is -1 for the topmost
        :param linktype: base protocol layer of the PCAP file. One of ParsingConstants.LINKTYPES
        :return: A dict of the input ``messages`` mapped to their ``DirectParsedMessage`` s
        """
        return DirectParsedMessage._parse_multiple(messages, layer=layer,
                                                  failOnUndissectable=failOnUndissectable, linktype=linktype)


    @staticmethod
    def _parse_multiple(messages: List[RawMessage], target = None, layer=-1,
                       failOnUndissectable=True, linktype = LINKTYPES['ETHERNET'],
                       maxRecursion: int=3) \
            -> Dict[RawMessage, 'DirectParsedMessage']:
        """
        Bulk create ParsedMessages in one tshark run for better performance.

        >>> # noinspection PyUnresolvedReferences
        >>> from nemere.core.pcapImporter import PCAPImporter
        >>> from nemere.validation.legacy.messageParser import DirectParsedMessage
        >>>
        >>> pkt = PCAPImporter.read_file("data/deduped-orig/dns_ictf2010_deduped-100.pcap", importLayer=1)
        >>> pms = DirectParsedMessage.parse_multiple(pkt)
        Wait for tshark output (max 20s)...

        :param messages: List of raw messages to parse
        :param target: The object to call _parseJSON() on for each message,
            Prevalently makes sense for parsing a one-message list (see :func:`_parse()`).
            ``None`` results in creating a new DirectParsedMessage for each item in ``messages``.
        :type target: DirectParsedMessage
        :param failOnUndissectable: Flag, whether an exception is to be raised if a packet cannot be fully
            dissected or if just a warning is printed instead.
        :param maxRecursion: The maximum depth of recusive retries. If should be decreased by each recursing call.
            If it reaches 0 the recursion is terminated with an RuntimeError.
        :return: A dict mapping the input messages to the created DirectParsedMessage-objects.
        """
        if len(messages) == 0:
            return {}

        # another linktype needs a different tshark initialization
        if not DirectParsedMessage._tshark:
            DirectParsedMessage._tshark = TsharkConnector(linktype)
        elif DirectParsedMessage._tshark.linktype != linktype:
            DirectParsedMessage._tshark.terminate(2)
            DirectParsedMessage._tshark = TsharkConnector(linktype)


        prsdmsgs = {}
        n = 1000  # parse in chunks of 1000s
        for iteration, msgChunk in enumerate([messages[i:i + n] for i in range(0, len(messages), n)]):
            if len(msgChunk) == 1000 or iteration > 0:  # give a bit of a status if long running
                print("Working on chunk {:d} of {:d} messages each".format(iteration, n))
            # else:
            #     print("Working on message", msgChunk[0])

            # retry writing and parsing to tshark on JSON failure
            retryCounter = 3
            tjson = None
            while retryCounter > 0:
                for m in msgChunk:
                    if not isinstance(m, RawMessage):
                        raise TypeError(
                            "The messages need to be of type nemere.core.message.RawMessage. "
                            "Type of provided message was {} from {}".format(
                                m.__class__.__name__, m.__class__.__module__))
                    DirectParsedMessage._tshark.write_packet(m.data)
                if not DirectParsedMessage._tshark.is_running():
                    raise RuntimeError("tshark could not be called.")
                tjson = None
                try:
                    tjson = DirectParsedMessage._tshark.read_packet()
                except (ValueError, TimeoutError) as e:
                    print("Need to respawn tshark ({})".format(e))
                    DirectParsedMessage._tshark.terminate(2)
                    prsdmsgs.update(DirectParsedMessage._parse_multiple(msgChunk, target, layer,
                                                                       failOnUndissectable, linktype))
                    print("Stopped for raised exception:", e)

                # Parse JSON:
                try:
                    if tjson is None:
                        print("Empty dissection received.")
                        raise json.JSONDecodeError("Empty dissection received.", "", 0)
                    # iterate each main JSON node alongside the corresponding message from the chunk written to tshark
                    # noinspection PyTypeChecker
                    dissectjson = json.loads(tjson, object_pairs_hook = list)
                    for paketjson, m in zip(dissectjson, msgChunk):
                        if target:
                            pm = target  # for one single target
                        else:
                            # Prevent individual tshark call for parsing by creating a
                            #   DirectParsedMessage with message set to None...
                            pm = DirectParsedMessage(None, layernumber=layer,
                                                     failOnUndissectable=failOnUndissectable)
                            # ... and set the message afterwards
                            pm.message = m
                        try:
                            pm._parse_json(paketjson)
                            prsdmsgs[m] = pm
                        except DissectionTemporaryFailure as e:
                            # Retry tshark, e.g., in case of the "No IP layer" exception
                            print("Need to respawn tshark ({})".format(e))
                            DirectParsedMessage._tshark.terminate(2)
                            # Prevent an infinite recursion of DirectParsedMessage._parseMultiple
                            if maxRecursion > 0:
                                prsdmsgs.update(DirectParsedMessage._parse_multiple(
                                    msgChunk[msgChunk.index(m):], target, target.layernumber,
                                    maxRecursion=maxRecursion-1))
                            else:
                                raise RuntimeError("DirectParsedMessage._parseMultiple exceeded its recursion limit.")
                            break   # continue with next chunk. The rest of the current chunk
                                    # was taken care of by the above slice in the recursion parameter
                        except DissectionInsufficient as e:
                            pm._fieldsflat = tuple()
                            print(e, "\nCurrent message: {}\nContinuing with next message.".format(m))
                            continue


                    # parsing worked for this chunk so go on with the next.
                    break  # the while
                except json.JSONDecodeError:
                    retryCounter += 1
                    print("Parsing failed for multiple messages for JSON. Retrying.")
            if retryCounter == 0:
                print("Parsing failed for multiple messages for JSON:\n" + tjson if tjson else "[none]")
                # There is no typical reason known, when this happens, so handle it manually.
                if "PYTEST_CURRENT_TEST" not in os.environ:
                    IPython.embed()

        return prsdmsgs  # type: Dict[AbstractMessage, DirectParsedMessage]

    @classmethod
    def parse_oneshot(cls, specimens, failOnUndissectable=True):
        cls._tshark = TsharkOneshot()
        jsontext = cls._tshark.readfile(specimens.pcap_file_name)
        # noinspection PyTypeChecker
        dissectjson = json.loads(jsontext, object_pairs_hook=list)
        prsdmsgs = {}

        for paketjson, msg in zip(dissectjson, specimens.message_pool.values()):
            # Prevent individual tshark call for parsing by creating a
            #   DirectParsedMessage with message set to None...
            pm = DirectParsedMessage(None, layernumber=specimens.layer,
                                     failOnUndissectable=failOnUndissectable)
            # ... and set the message afterward
            pm.message = msg
            pm._parse_json([paketjson])

            # # Different check options:
            # # pm.protocolbytes from the JSON
            # # pm.framebytes from the JSON
            # # f"msg data and dissector mismatch:\n{l4msg.data.hex()}\n{''.join(pm.getFieldValues())}"
            # try:
            #     assert pm.framebytes == msg.data.hex(), \
            #         f"msg data and dissector mismatch:\n{msg.data.hex()}\n{pm.framebytes}"
            # except:
            #     print(f"msg data and dissector mismatch:\n{msg.data.hex()}\n{pm.framebytes}")
            #     IPython.embed()
            prsdmsgs[msg] = pm

        return prsdmsgs  # type: Dict[AbstractMessage, DirectParsedMessage]


    def _parse_json(self, dissectjson: List[Tuple[str, Any]]):
        """
        Read the structure of dissectjson and from this populate:

        * self.protocols
        * self.protocolname
        * self.protocolbytes
        * self._dissectfull
        * self._fieldsflat

        Afterward do some postprocessing (see :func:`_reassemblePostProcessing()`)

        >>> import sys
        >>> from nemere.validation import DissectionInvalidError
        >>> sys.path.extend(['tests/resources', '../tests/resources'])
        >>> # noinspection PyUnresolvedReferences
        >>> from json_listoftuples_testcases import testjsons
        >>> from nemere.validation.legacy.messageParser import DirectParsedMessage
        >>> for tjson in testjsons[6:11]:
        ...     pm = DirectParsedMessage(None, layernumber=-1)
        ...     try:
        ...         pm._parse_json(tjson)
        ...         fields = pm.get_field_names()
        ...         if fields:
        ...             print(fields)
        ...     except DissectionInvalidError as diserr:
        ...         print(diserr)
        JSON invalid.
        ['dns.id', 'dns.flags', 'dns.count.queries', 'dns.count.answers', 'dns.count.auth_rr', 'dns.count.add_rr', 'dns.qry.name', 'dns.qry.type', 'dns.qry.class']
        ['ntp.flags', 'ntp.stratum', 'ntp.ppoll', 'ntp.precision', 'ntp.rootdelay', 'ntp.rootdispersion', 'ntp.refid', 'ntp.reftime', 'ntp.org', 'ntp.rec', 'ntp.xmt']
        ['dhcp.type', 'dhcp.hw.type', 'dhcp.hw.len', 'dhcp.hops', 'dhcp.id', 'dhcp.secs', 'dhcp.flags', 'dhcp.ip.client', 'dhcp.ip.your', 'dhcp.ip.server', 'dhcp.ip.relay', 'dhcp.hw.mac_addr', 'dhcp.hw.addr_padding', 'dhcp.server', 'dhcp.file', 'dhcp.cookie', 'dhcp.option.type', 'dhcp.option.length', 'dhcp.option.dhcp', 'dhcp.option.type', 'dhcp.option.length', 'dhcp.option.vendor.value', 'dhcp.option.type']
        JSON invalid.

        :param dissectjson: The output of json.loads(), with ``object_pairs_hook = list``
        """
        CONSTANTS_CLASS = DirectParsedMessage.get_compatible_constants()
        layersvalue = DirectParsedMessage._get_element_by_name(DirectParsedMessage._get_element_by_name(
            dissectjson, SOURCE_KEY), LAYERS_KEY)
        if layersvalue:
            frameraw = DirectParsedMessage._get_element_by_name(layersvalue, FRAME_KEY + RAW_KEY)
            if len(frameraw) >= 1 and isinstance(frameraw[0], str):
                self.framebytes = frameraw[0]

            protocolsvalue = DirectParsedMessage._get_element_by_name(DirectParsedMessage._get_element_by_name(
                layersvalue, FRAME_KEY), PROTOCOLS_KEY)
            if len(protocolsvalue) == 1 and isinstance(protocolsvalue[0], str):
                self.protocols = protocolsvalue[0].split(':')
                # we need to handle this differently than the new implementation
                ignore_in_stack = CONSTANTS_CLASS.IGNORE_IN_PROTOCOL_STACK + ['vlan']
                self.protocols = list(filter(lambda protocol: protocol not in ignore_in_stack, self.protocols))
                absLayNum = self._absolute_layer_number
                self._extract_protocol_name(absLayNum, layersvalue)

                if [k for k, _ in layersvalue].count(self.protocolname) > 1:
                    raise DissectionInvalidError(f"Multiple layers of name {self.protocolname} in message.")
                self._dissectfull = DirectParsedMessage._get_element_by_name(layersvalue, self.protocolname)
                if isinstance(self._dissectfull, list) and len(self._dissectfull) > 0 and isinstance(self._dissectfull[0], list):
                    raise DissectionInvalidError(f"Multiple layers of name {self.protocolname} in message.")

                # add missing layers in protocols list
                pKeys = [a for a, b in layersvalue]
                for lnProtocol in self.protocols[absLayNum::-1]:
                    if lnProtocol in pKeys:
                        lastKnownLayer = pKeys.index(lnProtocol)
                        missingLayers = [a for a, b in layersvalue[lastKnownLayer+1:]
                                        if a not in self.protocols # and not a == 'frame'
                                        and not a.endswith(RAW_KEY)]
                        if missingLayers:
                            print(missingLayers)
                            self.protocols += missingLayers
                        break

                # Only 'frame_raw' is guaranteed to contain all the bytes.
                protocolbytes = DirectParsedMessage._get_element_by_name(layersvalue,
                                                                           self.protocolname + RAW_KEY)  # tshark 2.2.6
                if protocolbytes:   # tshark 2.6.3
                    protocoloffset = protocolbytes[1]
                    self.protocolbytes = self.framebytes[protocoloffset*2:]

                # what to do with layers after (embedded in) the target protocol
                if absLayNum < len(self.protocols):
                    for embedded in self.protocols[absLayNum+1 : ]:
                        if [k for k, _ in layersvalue].count(embedded) > 1:
                            raise DissectionInvalidError(f"Multiple layers of name {embedded} in message.")
                        dissectsub = DirectParsedMessage._get_element_by_name(layersvalue, embedded)
                        if isinstance(dissectsub, list) and len(dissectsub) > 0 and isinstance(dissectsub[0], list):
                            raise DissectionInvalidError(f"Multiple layers of name {embedded} in message.")
                        if isinstance(dissectsub, list):
                            self._dissectfull = self._dissectfull + dissectsub
                        # else:
                        #     print("Bogus protocol layer ignored: {}".format(embedded))

                # happens for some malformed packets with too few content e.g. irc with only "\r\n" payload
                if not self._dissectfull:
                    print ("Undifferentiated protocol content for protocol ", self.protocolname,
                           "\nDissector JSON is: ", self._dissectfull)
                    if "PYTEST_CURRENT_TEST" not in os.environ:
                        IPython.embed()
                    raise DissectionInsufficient("Undifferentiated protocol content for protocol ", self.protocolname,
                           "\nDissector JSON is: ", self._dissectfull)
                if 'tcp.analysis' in [k for k, v in self._dissectfull]:
                    # print("Packet contents for Wireshark filter: {}".format(
                    #     ':'.join([b1 + b2 for b1, b2 in
                    #               zip(self.protocolbytes[::2], self.protocolbytes[1::2])])))
                    raise DissectionTemporaryFailure("Damn tshark expert information.")
                if 'data.data' in [k for k, v in self._dissectfull]:
                    if self.__failOnUndissectable or \
                            {k for k, v in self._dissectfull} != {'data.data_raw', 'data.data', 'data.len'}:
                        print(dissectjson)
                        raise DissectionInsufficient(
                            "Incomplete dissection. Probably wrong base encapsulation detected?")

                # field keys, filter for those ending with '_raw' into fieldnames
                self._fieldsflat = DirectParsedMessage.walk_sub_tree(self._dissectfull)
                try:
                    DirectParsedMessage._reassemble_post_processing(self)
                except DissectionIncomplete as e:
                    print("Known message dissection is", ", ".join(ds[0] for ds in self._dissectfull))
                    print("Too long unknown message trail found. Rest is:", e.rest,
                          "\nfor Wireshark filter: {}".format(':'.join([b1 + b2 for b1, b2 in
                                                                        zip(self.protocolbytes[::2],
                                                                            self.protocolbytes[1::2])])))
                    # it will raise an exception at the following test,
                except ValueError as e:
                    print(e)

                # validate dissection
                if not "".join(self.get_field_values()) == self.protocolbytes:
                    from tabulate import tabulate
                    from nemere.visualization.coloreDiff import colore_diff
                    print("\n Known message dissection is") #, ", ".join(ds[0] for ds in dissectsub))
                    print(tabulate(zip(self.get_field_names(), self.get_field_values())))
                    fieldvaluesColored, protobytesColored = colore_diff("".join(self.get_field_values()), self.protocolbytes)
                    print(
                        '\nDissection is incomplete. (Compare self.getFieldValues() and self.protocolbytes):'
                        '\nDissector result: {}\nOriginal  packet: {}\n'.format(
                            fieldvaluesColored, protobytesColored)
                    )
                    print('self is of type DirectParsedMessage\n'
                          'self._fieldsflat or self._dissectfull are interesting sometimes\n')
                    if False and "PYTEST_CURRENT_TEST" not in os.environ:
                        IPython.embed()

                    raise DissectionIncomplete('Dissection is incomplete:\nDissector result: {}\n'
                                               'Original  packet: {}'.format("".join(self.get_field_values()),
                                                                             self.protocolbytes),
                                               invalidParsedMessage=self)

                return  # everything worked out

        # if any of the requirements to the structure is not met (see if-conditions above).
        raise DissectionInvalidError('JSON invalid.')

    def _extract_protocol_name(self, absLayNum: int, layersvalue):
        if self.layernumber == 1 and absLayNum == 0:
            self.protocolname = FRAME_KEY
        if len(self.protocols) > absLayNum:
            # protocolname is e.g. 'ntp'
            self.protocolname = self.protocols[absLayNum]
        else:
            # there is a bug in the wlan.mgt/awdl dissector: "sometimes" it doesn't list any layer
            # above wlan in the protocols value of frame (see `self.protocols`), so we check for
            # existing layers in the keys of `layersvalue` that have no "_raw" suffix (see
            # `RAW_KEY`)
            rawProtocols = [lv[0] for lv in layersvalue
                            if not lv[0].endswith(RAW_KEY) and lv[0] != FRAME_KEY]
            # make sure everything up to the last protocol listed in self.protocols is also contained
            # in rawProtocols then replace the self.protocols list with the manually determined one.
            if rawProtocols[:len(self.protocols)] == self.protocols:
                self.protocols = rawProtocols
                self.protocolname = self.protocols[absLayNum]
            else:
                raise IndexError(f"{absLayNum} missing in {self.protocols}")

    def _reassemble_post_processing(self):
        """
        Compare the protocol bytes to the original raw message and insert any bytes
        not accounted for in the fields list as delimiters.

        :raises: ValueError: Delimiters larger than 3 bytes are uncommon and raise an ValueError since most probably a
            field was not parsed correctly. This needs manual postprosessing of the dissector output.
            Therefore, see :func:`_prehooks` and :func:`_posthooks`.
        """
        # fix ari field sequence - find better location for that
        for ix, fk in enumerate([fk for fk, fv in self._fieldsflat]):
            if fk == 'ari.length' and ix > 0 and self._fieldsflat[ix-1][0] == 'ari.message_name':
                arilen = self._fieldsflat[ix]
                self._fieldsflat[ix] = self._fieldsflat[ix-1]
                self._fieldsflat[ix-1] = arilen

        rest = str(self.protocolbytes)
        toInsert = list()
        # iterate all fields and search their value at the next position in the raw message
        for index, raw in enumerate(self.get_field_values()):
            if not isinstance(raw, str):
                # print("\n_fieldsflat")
                # pprint(self._fieldsflat)
                print("\nThe offending value:")
                pprint(raw)
                raise RuntimeError(
                    "_fieldsflat should only contain strings at the second tuple position, "
                    "something else was there.")

            offset = rest.find(raw)
            if offset > 0:  # remember position and value of delimiters
                if offset > 4:  # a two byte delimiter is probably still reasonable
                    print("Packet:", self.protocolbytes)
                    print("Field sequence:")
                    pprint(self.get_field_sequence())
                    print()


                    # self.printUnknownTypes()
                    # pprint(self._dissectfull)
                    print()
                    raise ValueError("Unparsed field found between field {} ({:s}) and {} ({:s}). Value: {:s}".format(
                        self.get_field_names()[index - 1], self.get_field_values()[index - 1],
                        self.get_field_names()[index], self.get_field_values()[index],
                        rest[:offset]) + "\nfor Wireshark filter: {}".format(':'.join([b1 + b2 for b1, b2 in
                                                                                   zip(self.protocolbytes[::2],
                                                                                       self.protocolbytes[1::2])]))
                                     )
                toInsert.append((index, ('delimiter', rest[:offset])))
            nextpos = rest.find(raw) + len(raw)
            rest = rest[nextpos:]
        # insert delimiters into the field list
        for foffset, (index, delim) in enumerate(toInsert):
            self._fieldsflat.insert(index + foffset, delim)
        # if there is any trailing data
        if len(rest) > 0:  # might also be padding (needs evaluation)
            if rest.startswith('20'):  # always consider a space at the start of the rest as delimiter
                self._fieldsflat.append(('delimiter', '20'))
                rest = rest[2:]

            if len(rest) <= 4:  # 2 bytes in hex notation
                self._fieldsflat.append(('delimiter', rest))
            # the dissector failed for this packet
            elif len(self._fieldsflat) == 0:
                self._fieldsflat.append(('data.data', rest))
            # for strange smb trails (perhaps some kind of undissected checksum):
            elif self._fieldsflat[-1][0] in ['smb2.ioctl.shadow_copy.count',
                                             'smb2.ioctl.enumerate_snapshots.array_size', 'smb.trans_name']:
                # trailer that is unknown to the dissector
                self._fieldsflat.append(('data.data', rest))
            elif set(rest) == {'0'}:  # an all-zero string at the end...
                self._fieldsflat.append(('pad', rest))  # ... is most probably padding if not in dissector
            else:  # a two byte delimiter is probably still reasonable
                raise DissectionIncomplete("Unparsed trailing field found. Value: {:s}".format(rest), rest=rest)

        # make some final adjustments if necessary  # move to ParsingConstants325
        needsMerging = {  # merge all adjacent fields named like <key> to one field named <value>
            "dhcp.option.request_list_item": "dhcp.option.request_list"
        }
        needsSplitting = {  # split all fields named <key> into chunks of length <value>[0] bytes named <value>[1]
            "awdl_pd.mfbuf.chunk_data": (4, "awdl_pd.mfbuf.sample_component")
        }
        for mergeFrom, mergeTo in needsMerging.items():
            # prevent needless list copying
            if not mergeFrom in self.get_field_names():
                continue
            newFieldsflat = list()
            for field in self._fieldsflat:
                if field[0] == mergeFrom and newFieldsflat[-1][0] in [mergeFrom, mergeTo]:
                    newFieldsflat[-1] = (mergeTo, newFieldsflat[-1][1] + field[1])
                else:
                    newFieldsflat.append(field)
            self._fieldsflat = newFieldsflat
        for splitFrom, splitTo in needsSplitting.items():
            # prevent needless list copying
            if not splitFrom in self.get_field_names():
                continue
            newFieldsflat = list()
            for field in self._fieldsflat:
                if field[0] == splitFrom:
                    n = splitTo[0]*2  # chunk length (cave HEX string! Thus 2 times)
                    chunks = [(splitTo[1], field[1][i:i + n]) for i in range(0, len(field[1]), n)]
                    newFieldsflat.extend(chunks)
                else:
                    newFieldsflat.append(field)
            self._fieldsflat = newFieldsflat

    @staticmethod
    def _node_value(node) -> Tuple[int, Union[str, List]]:
        """
        Discern between old and new tshark leaf node format and return value as hex-string
        The return tuple indicates the type of the node:
            * 0: not a leaf node (contains and returns a list not like the tshark 2.6.3 leaf format)
            * 1: old style leaf node (str)
            * 2: new style leaf node (list, but returns the value string)

        :param node:
        :return: Tuple[int, Any]
        """
        # tshark 2.2.6
        if isinstance(node, str):
            return 1, node
        # tshark 2.6.3 (perhaps earlier) and above (5 elements up to 4.5.x, 6 elements from 4.6.0+)
        elif DirectParsedMessage.get_compatible_constants().is_raw_field_value(node) \
                and isinstance(node[0], str) \
                and isinstance(node[1], int) and isinstance(node[2], int) \
                and isinstance(node[3], int) and isinstance(node[4], int):
            return 2, node[0]
        else:
            return 0, node


    @staticmethod
    def walk_sub_tree(root: List[Tuple[str, Any]], allSubFields=False) -> List[Tuple[str, str]]:
        # noinspection PyUnresolvedReferences
        """
        Walk the tree structure of the tshark-json, starting from ``root`` and generate a flat representation
        of the field sequence as it is in the message.

        >>> import sys
        >>> sys.path.extend(['tests/resources', '../tests/resources'])
        >>> from json_listoftuples_testcases import testjsons
        >>> from nemere.validation.legacy.messageParser import DirectParsedMessage
        >>> DirectParsedMessage.walk_sub_tree(DirectParsedMessage._get_element_by_name(DirectParsedMessage._get_element_by_name(
        ...     DirectParsedMessage._get_element_by_name(testjsons[8], '_source'), 'layers'), 'udp'), allSubFields=False)
        [('udp.srcport', '007b'), ('udp.dstport', '007b'), ('udp.length', '0038'), ('udp.checksum', 'be14')]

        :param root: A tree structure in "list of (fieldkey, subnode)" tuples.
        :param allSubFields: if True, descend into all sub nodes which are not leaves,
            and append them to the field sequence.
            If False (default), ignore all branch nodes which are not listed in :func:`_includeSubFields`..
        :return: Flat list of subfields
        """
        CONSTANTS_CLASS = DirectParsedMessage.get_compatible_constants()

        subfields = []
        for fieldkey, subnode in root:
            nodetype, nodevalue = DirectParsedMessage._node_value(subnode)

            # apply pre-hook if any for this field name
            if fieldkey in CONSTANTS_CLASS.prehooks:
                ranPreHook = CONSTANTS_CLASS.prehooks[fieldkey](nodevalue, subfields)
                if ranPreHook is not None:
                    subfields.extend(ranPreHook)

            # append leaf data
            if fieldkey.endswith(RAW_KEY) and nodetype > 0:
                if fieldkey not in CONSTANTS_CLASS.IGNORE_FIELDS:
                    # we cannot reliably fix faulty dissector outputs
                    if len(nodevalue) % 2 != 0 and all(char in string.hexdigits for char in nodevalue):
                        # like this: nodevalue = '0' + nodevalue
                        # so rather fail:
                        raise DissectionInvalidError(
                            f"The field {fieldkey} dissection received from tshark "
                            f"contains {nodevalue} instead of a valid hex string.\nSubnode: {subnode}."
                        )
                    subfields.extend([(fieldkey[:-len(RAW_KEY)],
                                      nodevalue),])

            # branch node, ignore textual descriptions
            elif nodetype == 0:
                fkMatchesRe = any(sfre.match(fieldkey) is not None for sfre in CONSTANTS_CLASS.INCLUDE_SUBFIELDS_RE) \
                    if not allSubFields else False  # the if part is only to prevent unnecessary matching if not required anyway
                if allSubFields and fieldkey not in CONSTANTS_CLASS.IGNORE_FIELDS \
                        or fkMatchesRe or fieldkey in CONSTANTS_CLASS.INCLUDE_SUBFIELDS:
                    subfields.extend(
                        DirectParsedMessage.walk_sub_tree(nodevalue, fieldkey in CONSTANTS_CLASS.RECORD_STRUCTURE))
                # to get a notice on errors, but not if
                #   a space is contained in the key (indicates a human-readable pseudo-field) or
                #   its in EXCLUDE_SUB_FIELDS
                elif ' ' not in fieldkey and fieldkey not in CONSTANTS_CLASS.EXCLUDE_SUB_FIELDS:
                    print("Ignored sub field:", fieldkey)
                    if fieldkey == '_ws.expert':
                        expertMessage = DirectParsedMessage._get_element_by_name(nodevalue, '_ws.expert.message')
                        if expertMessage:
                            print(expertMessage)
                        else:
                            print('Malformed packet with unknown error.')

            # apply post-hook, if any, for this field name
            if fieldkey in CONSTANTS_CLASS.posthooks:
                try:
                    ranPostHook = CONSTANTS_CLASS.posthooks[fieldkey](nodevalue, subfields)
                except NotImplementedError as e:
                    raise NotImplementedError( "{} Field name: {}".format(e, fieldkey) )
                if ranPostHook is not None:
                    subfields.extend(ranPostHook)
        return subfields

        # for structures like irc:
        # ========================
        # "irc": {
        # "irc.response_raw": "3a6972632d7365727665722e6c6f63616c20504f4e47206972632d7365727665722e6c6f63616c203a4c4147323235363235",
        # "irc.response": ":irc-server.local PONG irc-server.local :LAG225625",
        # "irc.response_tree": {    <---
        #   "irc.response.prefix_raw": "6972632d7365727665722e6c6f63616c",
        #   ...
        #   "Command parameters": {
        #     "irc.response.command_parameter_raw": "6972632d7365727665722e6c6f63616c",
        #     "irc.response.command_parameter": "irc-server.local"
        #   },
        #   "irc.response.trailer_raw": "4c4147323235363235",
        #   "irc.response.trailer": "LAG225625"
        # }

        # Record structure:
        # =================
        # "dns": {
        #     "dns.response_to": "1",
        #     ...
        #     "dns.count.add_rr_raw": "0000",
        #     "dns.count.add_rr": "0",
        #     "Queries": {          <---
        #         "a0.twimg.com: type A, class IN": {
        #             "dns.qry.name_raw": "026130057477696d6703636f6d00",
        #             ...


    ###  #############################################
    ###  Output handling stuff
    ###  #############################################

    def print_unknown_types(self):
        """
        Utility method to find which new protocols field types need to be added.
        Prints to the console.

        Example:
        >>> # noinspection PyUnresolvedReferences
        >>> from nemere.core.pcapImporter import PCAPImporter
        >>> from nemere.validation.legacy.messageParser import DirectParsedMessage
        >>>
        >>> dhcp = PCAPImporter.read_file("data/deduped-orig/dhcp_SMIA2011101X_deduped-100.pcap",
        ...                              importLayer=1)
        >>> pms = DirectParsedMessage.parse_multiple(dhcp)
        Wait for tshark output (max 20s)...
        >>> for parsed in pms.values(): parsed.print_unknown_types()
        """
        CONSTANTS_CLASS = DirectParsedMessage.get_compatible_constants()
        headerprinted = False
        for fieldname, fieldvalue in self._fieldsflat:
            if not fieldname in CONSTANTS_CLASS.TYPELOOKUP:
                if not headerprinted:  # print if any output before first line
                    print("Known types: " + repr(set(CONSTANTS_CLASS.TYPELOOKUP.values())))
                    headerprinted = True
                print("TYPELOOKUP['{:s}'] = '???'  # has value: {:s}".format(fieldname, fieldvalue))

    def get_unknown_type_fields(self) -> List[Tuple[str, str]]:
        """
        Utility method to retrieve fields that have an unknown type in the constants TYPELOOKUP.
        """
        CONSTANTS_CLASS = DirectParsedMessage.get_compatible_constants()
        typelookup = CONSTANTS_CLASS.TYPELOOKUP
        return [field for field in self._fieldsflat if field[0] not in typelookup]

    def get_field_names(self) -> List[str]:
        """
        :return: The list of field names of this DirectParsedMessage.
        """
        return [fk for fk, fv in self._fieldsflat]

    def get_field_values(self) -> List[str]:
        """
        :return: The list of field values (hexstrings) of this DirectParsedMessage.
        """
        return [fv for fk, fv in self._fieldsflat]

    def get_field_sequence(self) -> List[Tuple[str, int]]:
        """
        :return: The list of field names and their field lengths of this DirectParsedMessage.
        """
        return [(fk, len(fv)//2) for fk, fv in self._fieldsflat]

    def get_type_sequence(self) -> Tuple[Tuple[str, int], ...]:
        """
        :return: The list of field types and their field lengths of this DirectParsedMessage.
        """
        CONSTANTS_CLASS = DirectParsedMessage.get_compatible_constants()
        retVal = []
        for fk, fv in self._fieldsflat:
            if fk not in CONSTANTS_CLASS.TYPELOOKUP:
                if fk == 'data.data':
                    print(self._dissectfull)
                raise NotImplementedError(
                    "Field name {} has unknown type. hex value: {}".format(fk, fv) +
                    "\nfor Wireshark filter: {}".format(':'.join([b1+b2 for b1, b2 in zip(fv[::2], fv[1::2])])))
            retVal.append((CONSTANTS_CLASS.TYPELOOKUP[fk], len(fv)//2))
        return tuple(retVal)

    def get_values_of_types(self) -> Dict[str, Set[str]]:
        """
        :return: A mapping of all field types and their unique values (hexstrings) in this DirectParsedMessage.
        """
        CONSTANTS_CLASS = DirectParsedMessage.get_compatible_constants()
        retVal = {}
        for fk, fv in self._fieldsflat:
            if fk not in CONSTANTS_CLASS.TYPELOOKUP:
                raise NotImplementedError(
                    "Field name {} has unknown type. The value is {}".format(fk, fv))
            ftype = CONSTANTS_CLASS.TYPELOOKUP[fk]
            if ftype not in retVal:
                retVal[ftype] = set()
            retVal[ftype].add(fv)

        return retVal

    def get_values_by_name(self, fieldname):
        """
        Retrieve values of a given field name in this message.

        :param fieldname: The field name to look for in the dissection.
        :return: list of values for all fields with the given fieldname, empty list if none found.
        """
        return DirectParsedMessage._get_element_by_name(self._fieldsflat, fieldname)
