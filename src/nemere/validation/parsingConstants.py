"""
Parsing Constants Module {messageTypes|fieldDefinitions} Registry.

This module defines the schema and constant mappings for network protocol message validation within the nemere framework.
It maintains type definitions, compatible tshark versions, and field lookup tables used during message dissection and
validation processes throughout the package.

Core Responsibilities:
    - Define MESSAGE_TYPE_IDS that identify specific protocol message formats (AWDL_PD, etc.)
    - Provide TYPELOOKUP mappings for field name to value type conversions (int, bytes, enum, flags)
    - Store COMPATIBLE_TO versions indicating which tshark/pyshark versions support each schema
    - Configure IGNORE_FIELDS and EXCLUDE_SUB_FIELDS to filter irrelevant data from dissections
    - Register hooks (prehooks/posthooks) for processing fields that require special handling

Usage in Validation Pipeline:
    The ParsingConstants instances are retrieved via ParsedMessage.getCompatibleConstants() method,
    which automatically selects the appropriate schema based on the running tshark version. These constants
    guide how dissected frame data should be interpreted and validated against known protocol structures.

See Also:
    nemere.validation.tsharkParser - tshark Parser Module automatically using the constants
            compatible with the used tshark version.
"""

import inspect, re
from itertools import chain
from typing import Sequence, Type, Dict, Any, Union, List, Callable, Generator, Tuple
from dataclasses import replace

from packaging.version import Version

from nemere.validation import protocols, DissectionInvalidError
from nemere.validation.dissection import Field, OffsetMap


class MessageTypeIdentifiers(object):
    """
    Fields or combinations of field that identify a message type for a specific protocol
    """

    def __init__(self, compatibleProtocols: Sequence[Type['ParsingConstants']]):
        self._collect_superclasses()
        for p in compatibleProtocols:
            self.importProtocol(p.MESSAGE_TYPE_IDS)

    FOR_PROTCOL: Dict[str, Union[List[str], Dict[str, Union[str, Callable]]]] = dict()
    """        
    A message type discriminator may be a list of field name strings (from the tshark dissector) or a dict:
    
    ```
        {
            'field': 'fieldname',
            'filter': lambda v: v != 'ff',
            'select': lambda w: w
        }
    ```
    
    field: is the field name string to apply the rule to,
    filter: is a function with one parameter containing the value of a single message's field
        and it needs to return a Boolean: True if the field is a discriminator, False if it should be ignored
    select: is a function with one parameter containing the value of a single message's field
        and it needs to return a transformation of the value, e.g. a single bit of it, that should be used as
        message type discriminating value.
    """
    NAMED_TYPES = dict()

    def _collect_superclasses(self):
        supers = type(self).mro()
        for mti in supers:
            if issubclass(mti, MessageTypeIdentifiers):
                self.importProtocol(mti)

    def __resolveTypeName(self, fieldname: str, fieldvalue: str):
        return self.NAMED_TYPES[fieldname][fieldvalue] \
            if fieldname in self.NAMED_TYPES \
               and fieldvalue in self.NAMED_TYPES[fieldname] \
            else "{}={}".format(fieldname, fieldvalue)

    # Would be circular import: `from nemere.validation.parsedMessage import ParsedMessage`
    def typeOfMessage(self, message):
        """
        Retrieve the type of the given message from the FOR_PROTCOL dict.
        :type message: nemere.validation.parsedMessage.ParsedMessage
        """
        if message.protocolname in self.FOR_PROTCOL:
            idFields = self.FOR_PROTCOL[message.protocolname]
            resolvedTypeName = []
            for ifield in idFields:
                if isinstance(ifield, dict):  # complex type identifiers with filter and selector
                    ifv = message.getValuesByName(ifield['field'])
                    if not ifv:
                        continue  # to next field
                    for idvalue in ifv:
                        if ifield['filter'](idvalue):
                            selectedid = ifield['select'](idvalue)
                            resolvedTypeName.append(
                                self.__resolveTypeName(ifield['field'], selectedid))
                else:  # simple identifier
                    selectedid = message.getValuesByName(ifield)
                    for ifv in selectedid:
                        # noinspection PyTypeChecker
                        resolvedTypeName.append(self.__resolveTypeName(ifield, ifv))
            if len(resolvedTypeName) > 0:
                return ":".join(resolvedTypeName)

        # message identifier not known (outer if-statement)
        # or filter never matched (if-statement inside dict handling branch)
        raise Exception("No message type identifier known for protocol {}".format(message.protocolname))

    @staticmethod
    def updateRecursive(d: Dict[Any, Union[Dict, List, Any]], u: Dict[Any, Union[Dict, List, Any]]):
        """
        Update dict d with values from dict u. If u's value is a dict,
        recursively update the corresponding dict in d's value.
        """
        for k, v in u.items():
            if isinstance(v, Dict):
                d[k] = MessageTypeIdentifiers.updateRecursive(d.get(k, {}), v)
            elif isinstance(v, List):  # a list value is not overwritten but extended with the values in u's list
                listFromD = d.get(k, [])
                listFromD.extend(v)
                d[k] = MessageTypeIdentifiers._unique(listFromD)
            else:
                d[k] = v
        return d

    @staticmethod
    def _unique(discriminatorList: List[Union[str, Dict[str, Union[str, Callable]]]]):
        """removes duplicates from discriminatorList while keeping its order.
        If a complex filter for the same field is defined a second time, the second one is used
        at the position of the first appearance of a filter for this field."""
        newList = []
        for discriminator in discriminatorList:
            if isinstance(discriminator, str) and discriminator not in newList:
                newList.append(discriminator)
            elif isinstance(discriminator, Dict):
                replaced = False
                for index, newEntry in enumerate(newList):
                    if isinstance(newEntry, Dict) and newEntry['field'] == discriminator['field']:
                        newList[index] = discriminator
                        replaced = True
                        break
                if not replaced:
                    newList.append(discriminator)
        return newList

    def importProtocol(self, mtid: Type['MessageTypeIdentifiers']):
        MessageTypeIdentifiers.updateRecursive(self.FOR_PROTCOL, mtid.FOR_PROTCOL)
        MessageTypeIdentifiers.updateRecursive(self.NAMED_TYPES, mtid.NAMED_TYPES)


class MessageTypeIdentifiers226(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'bootp' : ['bootp.option.dhcp'],
        'nbns'  : ['nbns.flags'],
        # 'ntp'   : ['ntp.flags', 'ntp.stratum']
        'ntp'   :  [ {
            'field': 'ntp.flags',
            'filter': lambda v: True,
            'select': lambda w: int.from_bytes(bytes.fromhex(w), "big") & 0xc7  # mask out the version
            # select for only leap indicator - gt_liandmodev1:
            # int.from_bytes(bytes.fromhex(w), "big") >>6  # The first two bits is the leap indicator we use
        } ]
    }

    NAMED_TYPES = {  # assumes hex bytes are lower-case
        'bootp.option.dhcp' : {
            '01': 'Discover',
            '02': 'Offer',
            '03': 'Request',
            '04': 'Decline',
            '05': 'ACK',
            '07': 'Release',
            '08': 'Inform',
        },
        'nbns.flags': {
            '0110': 'Name query',
            '2810': 'Registration',
            '2910': 'Registration (recursion)',
            '3010': 'Release',
            '8500': 'Response',
        },
        # 'ntp.flags': {
        #     '13': 'v2 client',
        #     '19': 'v3 symmetric active',
        #     '1b': 'v3 client',
        #     '1c': 'v3 server',
        #     '23': 'v4 client',
        #     '24': 'v4 server',
        #     '25': 'v4 broadcast',
        #     'd9': 'v3 symmetric active (unsynchronized, MAC)',
        #     'db': 'v3 client (unsynchronized)',
        #     'dc': 'v3 server (unsynchronized)',
        #     'e3': 'v4 client (unsynchronized, MAC)',
        #     'e4': 'v4 server (unsynchronized)',
        #     'e5': 'v4 broadcast (unsynchronized)',
        # },
        # 'ntp.stratum': {
        #     '00': '',
        #     '03': '',
        #     '04': '',
        #     '05': '',
        #     '06': '',
        # }
        # 'ntp.flags': {  # only leap indicator - gt_liandmodev1
        #     0: 'synchronized',
        #     3: 'unsynchronized',
        # },
        'ntp.flags': {  # leap indicator and mode
            3: 'client synchronized',
            1: 'client synchronized',  # 'symmetric active synchronized'
            4: 'server synchronized',
            5: 'broadcast synchronized',
            193: 'client unsynchronized',  # 'symmetric active unsynchronized'
            195: 'client unsynchronized',
            196: 'server unsynchronized',
            197: 'broadcast unsynchronized'
        },
    }  # type: Dict[str, Dict[str, str]]


class MessageTypeIdentifiers325(MessageTypeIdentifiers226):
    """
    Adaptation for tshark version > 3
    """
    FOR_PROTCOL = dict()
    FOR_PROTCOL['dhcp'] = ['dhcp.option.dhcp']

    NAMED_TYPES = dict()  # type: Dict[str, Dict[str, str]]
    NAMED_TYPES.update({
        'dhcp.option.dhcp': MessageTypeIdentifiers226.NAMED_TYPES['bootp.option.dhcp'],
    })


class ParsingConstants(object):
    """
    Class to hold constants necessary for the interpretation of the tshark dissectors.
    Basic class with no specific protocol knowledge. Subclasses of this class extend the protocol knowledge according
    to the tshark version they are compatible with.

    TODO Determine at which exact tshark version the JSON output format is changed in each case.

    Individual protocols should be defined in nemere.validation.protocols as module similar to the
    example `wlan.py` there.

    **Caution:** The dynamic importing of the protocols from the subpackage takes rather long, so instances of this
        class should be cached and reused, not newly constructed too often.

    Automatically get the correct ParsingConstants subclass for your tshark version by calling
    either `ParsedMessage.getCompatibleConstants()`
    or `ParsingConstants.getCompatibleConstants(tsharkVersion)`
    """
    def __init__(self):
        compatibleProtocols = list(type(self).protocols(type(self).COMPATIBLE_TO))

        # Define copies of the class variables to use in the object instance.
        # Initializate with values from the subclasses.
        self.TYPELOOKUP = type(self)._collect_attribute("TYPELOOKUP")  # type: Dict[str, str]
        for p in compatibleProtocols:
            self.TYPELOOKUP.update(p.TYPELOOKUP)
        self.MESSAGE_TYPE_IDS = type(self).MESSAGE_TYPE_IDS(compatibleProtocols)  # type: MessageTypeIdentifiers


        # # # # # # # # # # # # # # # # # # # # # #
        # Legacy attributes: Only used by deprecated parser DirectParsedMessage
        # # # # # # # # # # # # # # # # # # # # # #
        self.IGNORE_FIELDS = type(self)._collect_attribute("IGNORE_FIELDS") \
                            + list(chain.from_iterable(p.IGNORE_FIELDS for p in compatibleProtocols))
        """
        names of field nodes in the json which should be ignored.
        
        DEPRECATED: Only used by legacy parser DirectParsedMessage
        """
        self.EXCLUDE_SUB_FIELDS = type(self)._collect_attribute("EXCLUDE_SUB_FIELDS") \
                            + list(chain.from_iterable(p.EXCLUDE_SUB_FIELDS for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        self.INCLUDE_SUBFIELDS = type(self)._collect_attribute("INCLUDE_SUBFIELDS") \
                            + list(chain.from_iterable(p.INCLUDE_SUBFIELDS for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        self.INCLUDE_SUBFIELDS_RE = type(self)._collect_attribute("INCLUDE_SUBFIELDS_RE") \
                            + list(chain.from_iterable(p.INCLUDE_SUBFIELDS_RE for p in compatibleProtocols))
        """
        DEPRECATED: Only used by legacy parser DirectParsedMessage
        
        :type List[re.Pattern]
        """
        self.RECORD_STRUCTURE = type(self)._collect_attribute("RECORD_STRUCTURE") \
                            + list(chain.from_iterable(p.RECORD_STRUCTURE for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        self.prehooks: Dict[str, Callable] = type(self)._collect_attribute("prehooks")
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        for p in compatibleProtocols:
            self.prehooks.update(p.prehooks)
        self.posthooks: Dict[str, Callable] = type(self)._collect_attribute("posthooks")
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        for p in compatibleProtocols:
            self.posthooks.update(p.posthooks)
        # # # # # # # # # # # # # # # # # # # # # #

        # # # # # # # # # # # # # # # # # # # # # #
        self.hooks: Dict[str, Callable] = type(self)._collect_attribute("hooks")
        """Used in nemere.validation.dissectionHandler.DissectionHandler.createDissectedMessages"""
        for p in compatibleProtocols:
            self.hooks.update(p.hooks)

        self.PSEUDOFIELDS = (type(self)._collect_attribute("PSEUDOFIELDS")
                    + list(chain.from_iterable(p.PSEUDOFIELDS for p in compatibleProtocols)))
        self.IGNORE_WHEN_FLATTENING = (type(self)._collect_attribute("IGNORE_WHEN_FLATTENING")
                    + list(chain.from_iterable(p.IGNORE_WHEN_FLATTENING for p in compatibleProtocols)))
        self.IGNORE_IN_PROTOCOL_STACK = (type(self)._collect_attribute("IGNORE_IN_PROTOCOL_STACK")
                    + list(chain.from_iterable(p.IGNORE_IN_PROTOCOL_STACK for p in compatibleProtocols)))
        self.INCOMPLETEFIELDS = (type(self)._collect_attribute("INCOMPLETEFIELDS")
                    + list(chain.from_iterable(p.INCOMPLETEFIELDS for p in compatibleProtocols)))
        self.KNOWNNONCOVERED = (type(self)._collect_attribute("KNOWNNONCOVERED")
                    + list(chain.from_iterable(p.KNOWNNONCOVERED for p in compatibleProtocols)))
        self.IGNORENONCOVERED = (type(self)._collect_attribute("IGNORENONCOVERED")
                    + list(chain.from_iterable(p.IGNORENONCOVERED for p in compatibleProtocols)))
        # # # # # # # # # # # # # # # # # # # # # #

    """
    Class to hold constants necessary for the interpretation of the tshark dissectors.
    """
    COMPATIBLE_TO: Version = Version("0")

    TYPELOOKUP = {
        'delimiter': 'chars',
        'data.data': 'unknown',
        'unknown'  : 'unknown',
    }
    """
    mapping of field names to general value types.
    see also Wireshark dissector reference: https://www.wireshark.org/docs/dfref/
    :type: Dict[str, str]
    """

    # # # # # # # # # # # # # # # # # # # # # #
    IGNORE_FIELDS = list()
    EXCLUDE_SUB_FIELDS = list()
    """ a convenience list for debugging: names of fields that need not give a warning if ignored. """

    INCLUDE_SUBFIELDS = list()
    """names of field nodes in the json which should be descended into."""

    INCLUDE_SUBFIELDS_RE = list()
    """regexes of field nodes in the json which should be descended into."""

    RECORD_STRUCTURE = list()
    """
    names of field nodes in the json that have a 
    record structure (list[list[tuples], not list[tuples[str, tuple]]).
    """

    # HOOKS register. See :func:`walkSubTree()`.
    prehooks = dict()
    posthooks = dict()
    hooks = dict()
    # # # # # # # # # # # # # # # # # # # # # #

    # # # # # # # # # # # # # # # # # # # # # #
    # used in module nemere.validation.tsharkParser
    # # # # # # # # # # # # # # # # # # # # # #
    PSEUDOFIELDS = list()
    """
    Filter the warning from nemere.validation.tsharkParser.TsharkParser._parseLayerStructure
        "JSON broken: Encountered field with no raw value"
        in nemere.validation.dissectionHandler.DissectionHandler._dissectTrace
    """

    IGNORE_WHEN_FLATTENING = list()
    """filter layers in nemere.validation.tsharkParser.Frame.flattenLayers"""

    IGNORE_IN_PROTOCOL_STACK = list()
    """filter layers in nemere.validation.tsharkParser.Frame.protocols"""

    INCOMPLETEFIELDS = list()
    """
    suppress warnings in nemere.validation.tsharkParser.TsharkParser._constructAndAppendLayer
       "Ignoring incomplete field"
    """

    KNOWNNONCOVERED = list()
    """
    Return dummy filler fields for not fully covered by subfields 
       in nemere.validation.tsharkParser.FrameInspector._flattenFields.
    """

    IGNORENONCOVERED = list()
    """
    Suppress warnings about not fully covered by subfields in nemere.validation.tsharkParser.FrameInspector._flattenFields 
       "Returning field itself."
    """
    # # # # # # # # # # # # # # # # # # # # # #

    MESSAGE_TYPE_IDS = MessageTypeIdentifiers  # type: Type[MessageTypeIdentifiers]

    @classmethod
    def getAllSubclasses(cls) -> List[Type['ParsingConstants']]:
        """
        >>> ParsingConstants.getAllSubclasses()
        [<class 'nemere.validation.parsingConstants.ParsingConstants226'>, ...
        """
        all_subclasses = []
        for subclass in cls.__subclasses__():
            # omit the protocol-specific classes.
            # They will be added by nemere.validation.parsingConstants.ParsingConstants.protocols
            # in nemere.validation.parsingConstants.ParsingConstants.__init__
            if ".protocols." not in subclass.__module__:
                all_subclasses.append(subclass)
                all_subclasses.extend(subclass.getAllSubclasses())
        return all_subclasses

    @classmethod
    def _collect_attribute(cls, attribute: str) -> Union[List,Dict]:
        """
        >>> ParsingConstants325._collect_attribute("IGNORE_FIELDS")
        ['dhcp.option.type_raw',
         'dhcp.option.value_raw',
         ...
        >>> ParsingConstants325._collect_attribute("EXCLUDE_SUB_FIELDS")
        ['dhcp.flags_tree', 'dhcp.fqdn.flags_tree', 'dhcp.secs_tree', ...
        >>> ParsingConstants325._collect_attribute("INCLUDE_SUBFIELDS")
        ['dhcp.option.type_tree', 'bootp.option.type_tree', 'Queries', 'Answers', 'Additional records', ...
        >>> ParsingConstants325._collect_attribute("INCLUDE_SUBFIELDS_RE")
        []
        >>> ParsingConstants325._collect_attribute("RECORD_STRUCTURE")
        ['Queries', 'Answers', 'Additional records', 'Unlocks', 'Locks']
        >>> ParsingConstants325._collect_attribute("TYPELOOKUP")
        {'dhcp.type': 'flags', 'dhcp.hw.type': 'flags', 'dhcp.hw.len': 'int', 'dhcp.hops': 'int', 'dhcp.id': 'id', ...
        >>> ParsingConstants325._collect_attribute("prehooks")
        {'dhcp.option.type_raw': <function ParsingConstants325._hookFirstByte at ...>, 'bootp.option.type_raw': <function ParsingConstants226._hookFirstByte at ...>, ...
        >>> ParsingConstants325._collect_attribute("posthooks")
        {'nbns.session_data_packet_size': <function ParsingConstants._hookAppendFourZeros at ...>}
        >>> ParsingConstants325._collect_attribute("hooks")
        {'dhcp.option.type': <function ParsingConstants325._hookDhcpOptionType at ...>}
        """
        if not hasattr(cls, attribute):
            raise ValueError("Unknown attribute '%s'" % attribute)
        supers = cls.mro()

        if isinstance(getattr(cls, attribute), dict):
            retList = dict()
        else:
            retList = list()
        for pc in supers:
            if issubclass(pc, ParsingConstants):
                pcattr = getattr(pc, attribute)
                if isinstance(pcattr, dict):
                    retList.update(pcattr)
                else:
                    retList += pcattr
        return retList

    @staticmethod
    def protocols(compatibleTo: Version) -> Generator[Type['ParsingConstants'], None, None]:
        from os.path import dirname
        import pkgutil
        from importlib import import_module

        pkgpath = dirname(protocols.__file__)
        modules = [name for _, name, _ in pkgutil.iter_modules([pkgpath], ".protocols.")]

        importedProtocols = list()
        for protomod in modules:
            importedProtocols.append(
                import_module(protomod, package='.'.join(__name__.split('.')[:-1]))   # nemere.validation.__name__
            )

        for improt in importedProtocols:
            for name, obj in inspect.getmembers(improt):
                if inspect.isclass(obj) and issubclass(obj, ParsingConstants) and obj != ParsingConstants and \
                        obj.COMPATIBLE_TO == compatibleTo:
                    yield obj

    # @staticmethod
    # def _createFieldForHook(currentField: Field) -> List[Field]:
    #     newfield = Field(name=currentField, interpretation=None, subfields=None, supplement=None,
    #                      offset=currentField.offset, length=len(currentField)//2, value3=-1, value4=-1,
    #                      raw=currentField)
    #     newfield.parent = currentField.parent
    #     # TODO complete method if needed

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendThreeZeros(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return three zero bytes. See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('delimiter', '000000'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendFourZeros(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return three zero bytes. See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('delimiter', '00000000'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookRaiseNotImpl(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to fail in case a dissector lacks required field information.

        See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        raise NotImplementedError("Not supported due to unparsed field in the tshark dissector.")

    @staticmethod
    def _hookRemoveField(field: Field) -> List[Field]:
        """
        Hook to always return an empty list
        """
        return []

    @staticmethod
    def getCompatibleConstants(tsharkVersion: Version) -> 'ParsingConstants':
        """
        Retrieve the ParsingConstants compatible to specific versions of tshark.

        :return: Appropriate ParsingConstants instance
        :return ParsingConstants: ParsingConstants
        """
        subParsingConstants = sorted(
            ((sub.COMPATIBLE_TO,sub) for sub in ParsingConstants.getAllSubclasses()),
            key=lambda s: s[0]
        )
        constants = None
        for compatibleTo, PC in subParsingConstants:
            if tsharkVersion <= compatibleTo:
                constants = PC()
        # default to the latest version
        if not isinstance(constants, ParsingConstants):
            constants = subParsingConstants[-1][1]()
        return constants


class ParsingConstants226(ParsingConstants):
    """
    Class to hold constants necessary for the interpretation of the tshark dissectors.
    Version for tshark 2.2.6 and compatible.

    TODO Determine up to which exact tshark version this JSON output format is used.
    """
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers226

    # Names of field nodes in the json which should be ignored.
    # This means the full name including the '_raw' suffix, if desired.
    IGNORE_FIELDS = [
        'bootp.option.type_raw', 'bootp.option.value_raw', 'bootp.option.end_raw',

        'irc.response_raw', 'irc.request_raw', 'irc.response.num_command_raw', 'irc.ctcp_raw',
        'smtp.command_line_raw', 'smtp.response_raw', 'smb.max_raw',
        'lanman.server_raw', 'dcerpc.cn_ctx_item_raw', 'dcerpc.cn_bind_abstract_syntax_raw', 'dcerpc.cn_bind_trans_raw',
        'nbdgm.first_raw', 'nbdgm.node_type_raw',
        'smb.security_blob_raw', 'gss-api_raw', 'spnego_raw', 'spnego.negTokenInit_element_raw',
        'spnego.mechTypes_raw', 'ntlmssp_raw', 'ntlmssp.version_raw', 'ntlmssp.challenge.target_name_raw',
        'ntlmssp.challenge.target_info_raw', 'browser.windows_version_raw'
    ]

    EXCLUDE_SUB_FIELDS = [
        'ntp.flags_tree',
        'bootp.flags_tree', 'bootp.fqdn.flags_tree', 'bootp.secs_tree',
        'smb.flags_tree', 'smb.flags2_tree', 'smb.sm_tree', 'smb.server_cap_tree',
        'nbns.flags_tree', 'nbns.nb_flags_tree',
        'smb.setup.action_tree', 'smb.connect.flags_tree', 'smb.tid_tree', 'smb.connect.support_tree',
        'smb.access_mask_tree', 'smb.transaction.flags_tree', 'browser.server_type_tree', 'smb.dfs.flags_tree',

        'smb.file_attribute_tree', 'smb.search.attribute_tree', 'smb.find_first2.flags_tree', 'smb.create_flags_tree',
        'smb.file_attribute_tree', 'smb.share_access_tree', 'smb.create_options_tree', 'smb.security.flags_tree',
        'smb.fid_tree', 'smb.ipc_state_tree', 'smb.dialect_tree',
        'smb.fs_attr_tree', 'smb.nt.notify.completion_filter_tree',

        'smb2.ioctl.function_tree', 'smb.nt.ioctl.completion_filter_tree', 'smb2.ioctl.function_tree',
        'smb.nt.ioctl.completion_filter_tree', 'smb.lock.type_tree', 'smb.nt_qsd_tree'
    ]

    # names of field nodes in the json which should be descended into.
    INCLUDE_SUBFIELDS = [
        'bootp.option.type_tree',

        'Queries', 'Answers', 'Additional records', 'Authoritative nameservers',

        'irc.request_tree', 'irc.response_tree', 'Command parameters', 'irc',

        'smtp.command_line_tree', 'smtp.response_tree',
    ]

    # names of field nodes in the json that have a record structure (list[list[tuples], not list[tuples[str, tuple]]).
    RECORD_STRUCTURE = [
        'Queries', 'Answers',  # in nbns
        'Additional records',  # in nbns
        'Unlocks', 'Locks'     # in smb
    ]

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    # see also Wireshark dissector reference: https://www.wireshark.org/docs/dfref/
    TYPELOOKUP = {'delimiter': 'chars',
                  'data.data': 'unknown'}
    """:type: Dict[str, str]"""

    # ntp
    TYPELOOKUP['ntp.flags'] = 'flags'  # bit field
    TYPELOOKUP['ntp.stratum'] = 'flags'  # or 'int'  # 1 byte integer: byte
    TYPELOOKUP['ntp.ppoll'] = 'int'
    TYPELOOKUP['ntp.precision'] = 'int'  # signed 1 byte integer: sbyte  -  decimal representation of "float" value, behaves like int
    TYPELOOKUP['ntp.rootdelay'] = 'int'  # 4 byte integer: int  -  decimal representation of "float" value, behaves like int
    TYPELOOKUP['ntp.rootdispersion'] = 'int'
    TYPELOOKUP['ntp.refid'] = 'ipv4'  # 'id'  # some id, effectively often an ipv4 is used
    TYPELOOKUP['ntp.reftime'] = 'timestamp'  #
    TYPELOOKUP['ntp.org'] = 'timestamp'
    TYPELOOKUP['ntp.rec'] = 'timestamp'
    TYPELOOKUP['ntp.xmt'] = 'timestamp'
    TYPELOOKUP['ntp.keyid'] = 'id'
    TYPELOOKUP['ntp.mac'] = 'checksum' # message authentication code crc
    TYPELOOKUP['ntp.priv.auth_seq'] = 'int'  # has value: 97
    TYPELOOKUP['ntp.priv.impl'] = 'int'  # has value: 00
    TYPELOOKUP['ntp.priv.reqcode'] = 'int'  # has value: 00
    TYPELOOKUP['ntp.ctrl.flags2'] = 'flags'  # has value: 82
    TYPELOOKUP['ntp.ctrl.sequence'] = 'int'  # has value: 0001
    TYPELOOKUP['ntp.ctrl.status'] = 'flags'  # has value: 0615
    TYPELOOKUP['ntp.ctrl.associd'] = 'id'  # has value: 0000
    TYPELOOKUP['ntp.ctrl.offset'] = 'int'  # has value: 0000
    TYPELOOKUP['ntp.ctrl.count'] = 'int'  # has value: 0178
    TYPELOOKUP['ntp.ctrl.data'] = 'chars'  # has value: 7665...0d0a

    # dhcp
    TYPELOOKUP['bootp.type'] = 'flags'  # or enum
    TYPELOOKUP['bootp.hw.type'] = 'flags'  # or enum
    TYPELOOKUP['bootp.hw.len'] = 'int'
    TYPELOOKUP['bootp.hops'] = 'int'
    TYPELOOKUP['bootp.id'] = 'id'
    TYPELOOKUP['bootp.secs'] = 'int_le'
    TYPELOOKUP['bootp.flags'] = 'flags'
    TYPELOOKUP['bootp.ip.client'] = 'ipv4'
    TYPELOOKUP['bootp.ip.your'] = 'ipv4'
    TYPELOOKUP['bootp.ip.server'] = 'ipv4'
    TYPELOOKUP['bootp.ip.relay'] = 'ipv4'
    TYPELOOKUP['bootp.hw.mac_addr'] = 'macaddr'
    TYPELOOKUP['bootp.hw.addr_padding'] = 'bytes'
    TYPELOOKUP['bootp.server'] = 'chars'
    TYPELOOKUP['bootp.file'] = 'chars'
    TYPELOOKUP['bootp.cookie'] = 'id'  # changed from 'bytes'
    TYPELOOKUP['bootp.option.padding'] = 'pad'
    TYPELOOKUP['bootp.option.type'] = 'enum'  # special prehook since the dissector returns the whole option!
                                              # bootp.option.type_tree is walked from there!
    TYPELOOKUP['bootp.option.length'] = 'int'  # has value: 01
    TYPELOOKUP['bootp.option.dhcp'] = 'enum'  # has value: 03
    TYPELOOKUP['bootp.option.hostname'] = 'chars'  # has value: 4f66666963653131
    TYPELOOKUP['bootp.fqdn.flags'] = 'flags'  # uint; has value: 00
    TYPELOOKUP['bootp.fqdn.rcode1'] = 'enum'  # uint; has value: 00
    TYPELOOKUP['bootp.fqdn.rcode2'] = 'enum'  # uint; has value: 00
    TYPELOOKUP['bootp.fqdn.name'] = 'chars'  # has value: 4f666669636531312e626c7565322e6578
    TYPELOOKUP['bootp.option.vendor_class_id'] = 'chars'  # has value: 4d53465420352e30
    TYPELOOKUP['bootp.option.vendor.value'] = 'bytes'  # has value: 5e00
    TYPELOOKUP['bootp.option.request_list_item'] = 'enum'  # uint; has value: 01
    TYPELOOKUP['bootp.option.broadcast_address'] = 'ipv4'  # has value: ac1203ff
    TYPELOOKUP['bootp.option.dhcp_server_id'] = 'ipv4'  # has value: ac120301
    TYPELOOKUP['bootp.option.ip_address_lease_time'] = 'int'  # uint; has value: 00000e10
    TYPELOOKUP['bootp.option.renewal_time_value'] = 'int'  # uint; has value: 00000696
    TYPELOOKUP['bootp.option.rebinding_time_value'] = 'int'  # uint; has value: 00000bdc
    TYPELOOKUP['bootp.option.subnet_mask'] = 'ipv4'  # has value: ffffff00
    TYPELOOKUP['bootp.option.broadcast_address'] = 'ipv4'  # has value: ac1203ff
    TYPELOOKUP['bootp.option.router'] = 'ipv4'  # has value: ac120301
    TYPELOOKUP['bootp.option.domain_name_server'] = 'ipv4'  # has value: ac120301
    TYPELOOKUP['bootp.option.domain_name'] = 'chars'  # has value: 626c7565332e6578
    TYPELOOKUP['bootp.option.requested_ip_address'] = 'ipv4'  # has value: 0a6e30d8
    TYPELOOKUP['bootp.option.dhcp_max_message_size'] = 'int'  # uint; has value: 04ec
    TYPELOOKUP['bootp.client_id.uuid'] = 'id'  # has value: 00000000000000000000000000000000
    TYPELOOKUP['bootp.option.ntp_server'] = 'ipv4'  # has value: c0a800c8
    # these may be behaving like flags
    TYPELOOKUP['bootp.option.client_system_architecture'] = 'enum'  # has value: 0000
    TYPELOOKUP['bootp.client_network_id_major'] = 'int'  # version number; has value: 02
    TYPELOOKUP['bootp.client_network_id_minor'] = 'int'  # version number; has value: 01
    TYPELOOKUP['bootp.option.dhcp_auto_configuration'] = 'enum'  # has value: 01
    TYPELOOKUP['bootp.option.message'] = 'chars'

    # eth
    TYPELOOKUP['eth.addr'] = 'macaddr'
    TYPELOOKUP['eth.dst'] = 'macaddr'
    TYPELOOKUP['eth.src'] = 'macaddr'
    TYPELOOKUP['eth.type'] = 'int' # unsigned integer, 2 bytes

    # udp
    TYPELOOKUP['udp.srcport'] = 'addr'  # has value: 0035
    TYPELOOKUP['udp.dstport'] = 'addr'  # has value: 0e35
    TYPELOOKUP['udp.length'] = 'int'  # has value: 019d
    TYPELOOKUP['udp.checksum'] = 'checksum'  # has value: 82f6

    # irc
    TYPELOOKUP['irc.request.prefix'] = 'chars'
    TYPELOOKUP['irc.request.command'] = 'chars'
    TYPELOOKUP['irc.request.trailer'] = 'chars'
    TYPELOOKUP['irc.response.prefix'] = 'chars'  # has value: 677265676f697265312147726567407365636c61622e63732e756373622e656475
    TYPELOOKUP['irc.response.command'] = 'chars'  # has value: 51554954
    TYPELOOKUP['irc.response.trailer'] = 'chars'  # has value: 50696e672074696d656f75743a20363030207365636f6e6473
    TYPELOOKUP['irc.response.num_command'] = 'chars'  # has value: 333532
    TYPELOOKUP['irc.response.command_parameter'] = 'chars'
    TYPELOOKUP['irc.request.command_parameter'] = 'chars'

    # smtp
    TYPELOOKUP['smtp.req.command'] = 'chars'  # has value: 52435054
    TYPELOOKUP['smtp.req.parameter'] = 'chars'  # has value: 546f3a3c6c75632e726f62657461696c6c65407a696c732e65783e
    TYPELOOKUP['smtp.response.code'] = 'chars'  # has value: 323230
    TYPELOOKUP['smtp.rsp.parameter'] = 'chars'

    # nbns
    TYPELOOKUP['nbns.id'] = 'id'
    TYPELOOKUP['nbns.flags'] = 'flags'  # has value: 0110
    TYPELOOKUP['nbns.count.queries'] = 'int'  # has value: 0001
    TYPELOOKUP['nbns.count.answers'] = 'int'  # has value: 0000
    TYPELOOKUP['nbns.count.auth_rr'] = 'int'  # has value: 0000
    TYPELOOKUP['nbns.count.add_rr'] = 'int'  # has value: 0000
    TYPELOOKUP['nbns.name'] = 'chars'  # has value: 204648464145424545434f4543454d464645464445434f4546464943414341414100
    TYPELOOKUP['nbns.type'] = 'flags'  # or enum  # has value: 0020
    TYPELOOKUP['nbns.class'] = 'flags'  # or enum  # has value: 0001
    TYPELOOKUP['nbns.ttl'] = 'int'  # has value: 000493e0
    TYPELOOKUP['nbns.data_length'] = 'int'  # has value: 0006
    TYPELOOKUP['nbns.nb_flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['nbns.addr'] = 'ipv4'  # has value: ac140205

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendColon(value, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Hook to return a colon as delimiter. See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :return: tuple to add as new field
        """
        return [('delimiter', '3a'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendSpace(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return a space as delimiter. See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('delimiter', '20'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendColonSpace(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return a colon and a space as 2-char delimiter. See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('delimiter', '203a'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookIRCemptyTrailer(value: str, siblings) -> Union[List[Tuple[str, str]], None]:
        """
        The silly IRC-dissector outputs no "_raw" value if a field is empty.
        So we need to add the delimiter at least.

        :param value: value of the leaf node we are working on
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        if len(value) == 0:
            return [('delimiter', '203a'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendCRLF(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return a carriage returne and line feed delimiter. See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('delimiter', '0d0a'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookFirstByte(value: list, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Hook to return the first byte of the given value for bootp.option.type

        :param value: hex value of the field we are working on
        :param siblings: subfields that we know of by now
        :return: tuple of field name and value to add as new field
        """
        return [('bootp.option.type', value[:2]),]

    # HOOKS register. See :func:`walkSubTree()`.
    # noinspection PyUnresolvedReferences
    prehooks = {
        'bootp.option.type_raw': _hookFirstByte.__func__,

        'irc.response.prefix_raw': _hookAppendColon.__func__,
        'irc.response.trailer_raw': _hookAppendColonSpace.__func__,
        'irc.response.trailer': _hookIRCemptyTrailer.__func__,
        'irc.request.prefix_raw': _hookAppendColon.__func__,
        'irc.request.trailer_raw': _hookAppendColonSpace.__func__,
        'irc.request.trailer': _hookIRCemptyTrailer.__func__,
    }
    ## Basic handling of missing single delimiter characters is generalized by comparing the original message to the
    ## concatenated dissector result. See :func:`_reassemblePostProcessing()
    ##  within :func:`_reassemblePostProcessing()`
    # noinspection PyUnresolvedReferences
    posthooks = {
        'nbns.session_data_packet_size' : ParsingConstants._hookAppendFourZeros,
    }

    hooks = {}


class ParsingConstants263(ParsingConstants226):
    """
    Compatibility for tshark 2.6.3 to 2.6.5

    TODO Determine starting from which exact tshark version this JSON output format is used.

    "_raw" field node values list
    # h - hex bytes
    # p - position
    # l - length
    # b - bitmask
    # t - type
    see line 262ff: https://github.com/wireshark/wireshark/blob/3a514caaf1e3b36eb284c3a566d489aba6df5392/tools/json2pcap/json2pcap.py
    """
    COMPATIBLE_TO = Version('2.6.5')

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = []
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []


class ParsingConstants325(ParsingConstants263):
    """
    Compatibility for tshark 3.2.5

    TODO Determine starting from which exact tshark version this JSON output format is used.
    """
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers325

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [
        'dhcp.option.type_raw', 'dhcp.option.value_raw', 'dhcp.option.end_raw',
    ]

    # a convenience list for debugging: names of fields that need not give a warning if ignored.
    EXCLUDE_SUB_FIELDS = [
        'dhcp.flags_tree', 'dhcp.fqdn.flags_tree', 'dhcp.secs_tree',
    ]

    INCLUDE_SUBFIELDS = [
        'dhcp.option.type_tree',
    ]

    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    TYPELOOKUP = dict()
    # dhcp
    TYPELOOKUP['dhcp.type'] = 'flags'  # or enum
    TYPELOOKUP['dhcp.hw.type'] = 'flags'  # or enum
    TYPELOOKUP['dhcp.hw.len'] = 'int'
    TYPELOOKUP['dhcp.hops'] = 'int'
    TYPELOOKUP['dhcp.id'] = 'id'
    TYPELOOKUP['dhcp.secs'] = 'int_le'
    TYPELOOKUP['dhcp.flags'] = 'flags'
    TYPELOOKUP['dhcp.ip.client'] = 'ipv4'
    TYPELOOKUP['dhcp.ip.your'] = 'ipv4'
    TYPELOOKUP['dhcp.ip.server'] = 'ipv4'
    TYPELOOKUP['dhcp.ip.relay'] = 'ipv4'
    TYPELOOKUP['dhcp.hw.mac_addr'] = 'macaddr'
    TYPELOOKUP['dhcp.hw.addr_padding'] = 'bytes'
    TYPELOOKUP['dhcp.server'] = 'chars'
    TYPELOOKUP['dhcp.file'] = 'chars'
    TYPELOOKUP['dhcp.cookie'] = 'id'  # changed from 'bytes'
    TYPELOOKUP['dhcp.option.padding'] = 'pad'
    TYPELOOKUP['dhcp.option.type'] = 'enum'  # special prehook since the dissector returns the whole option!
                                              # bootp.option.type_tree is walked from there!
    TYPELOOKUP['dhcp.option.end'] = 'enum'  # has value: ff
    TYPELOOKUP['dhcp.option.length'] = 'int'  # has value: 01
    TYPELOOKUP['dhcp.option.dhcp'] = 'enum'  # has value: 03
    TYPELOOKUP['dhcp.option.hostname'] = 'chars'  # has value: 4f66666963653131
    TYPELOOKUP['dhcp.fqdn.flags'] = 'flags'  # uint; has value: 00
    TYPELOOKUP['dhcp.fqdn.rcode1'] = 'enum'  # uint; has value: 00
    TYPELOOKUP['dhcp.fqdn.rcode2'] = 'enum'  # uint; has value: 00
    TYPELOOKUP['dhcp.fqdn.name'] = 'chars'  # has value: 4f666669636531312e626c7565322e6578
    TYPELOOKUP['dhcp.option.vendor_class_id'] = 'chars'  # has value: 4d53465420352e30
    TYPELOOKUP['dhcp.option.vendor.value'] = 'bytes'  # has value: 5e00
    TYPELOOKUP['dhcp.option.request_list_item'] = 'enum'  # uint; has value: 01
    TYPELOOKUP['dhcp.option.request_list'] = 'bytes'  # has value: 010f03062c2e2f1f2179f92b
    TYPELOOKUP['dhcp.option.broadcast_address'] = 'ipv4'  # has value: ac1203ff
    TYPELOOKUP['dhcp.option.dhcp_server_id'] = 'ipv4'  # has value: ac120301
    TYPELOOKUP['dhcp.option.ip_address_lease_time'] = 'int'  # uint; has value: 00000e10
    TYPELOOKUP['dhcp.option.renewal_time_value'] = 'int'  # uint; has value: 00000696
    TYPELOOKUP['dhcp.option.rebinding_time_value'] = 'int'  # uint; has value: 00000bdc
    TYPELOOKUP['dhcp.option.subnet_mask'] = 'ipv4'  # has value: ffffff00
    TYPELOOKUP['dhcp.option.broadcast_address'] = 'ipv4'  # has value: ac1203ff
    TYPELOOKUP['dhcp.option.router'] = 'ipv4'  # has value: ac120301
    TYPELOOKUP['dhcp.option.domain_name_server'] = 'ipv4'  # has value: ac120301
    TYPELOOKUP['dhcp.option.domain_name'] = 'chars'  # has value: 626c7565332e6578
    TYPELOOKUP['dhcp.option.requested_ip_address'] = 'ipv4'  # has value: 0a6e30d8
    TYPELOOKUP['dhcp.option.dhcp_max_message_size'] = 'int'  # uint; has value: 04ec
    TYPELOOKUP['dhcp.client_id.uuid'] = 'id'  # has value: 00000000000000000000000000000000
    TYPELOOKUP['dhcp.option.ntp_server'] = 'ipv4'  # has value: c0a800c8
    # these may be behaving like flags
    TYPELOOKUP['dhcp.option.client_system_architecture'] = 'enum'  # has value: 0000
    TYPELOOKUP['dhcp.client_network_id_major'] = 'int'  # version number; has value: 02
    TYPELOOKUP['dhcp.client_network_id_minor'] = 'int'  # version number; has value: 01
    TYPELOOKUP['dhcp.option.dhcp_auto_configuration'] = 'enum'  # has value: 01
    TYPELOOKUP['dhcp.option.message'] = 'chars'

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookFirstByte(value: list, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Hook to return the first byte of the given value for bootp.option.type

        :param value: hex value of the field we are working on
        :param siblings: subfields that we know of by now
        :return: tuple of field name and value to add as new field
        """
        return [('dhcp.option.type', value[:2]),]

    @staticmethod
    def _hookDhcpOptionType(field: Field) -> List[Field]:
        """
        Hook to return the first byte of the given value for bootp.option.type
        """
        # replace 'dhcp.option.type' by its subfield 'dhcp.option.end' if this is its only one
        if len(field.subfields) == 1 and field.subfields[0].name == 'dhcp.option.end' and field.raw == 'ff':
            # noinspection PyTypeChecker
            return field.subfields

        filteredSubfields = [
            subfield for subfield in field.subfields
            if not subfield.name == 'dhcp.option.value'
        ]
        newfields = [ replace(field), *filteredSubfields]
        newfields[0].subfields = None
        newfields[0].length = 1
        newfields[0].originalRaw = newfields[0].raw
        newfields[0].raw = newfields[0].raw[:2]

        # fix missing bytes before 'dhcp.client_id.uuid'
        #  find gaps in the coverage and add a dummy field with values from the parent
        offsetmap = OffsetMap(field, newfields)
        if offsetmap.hasGaps():
            newfields.extend(offsetmap.healUncoveredFields())
            newfields.sort(key=lambda newfield: newfield.offset)

        if not field.raw == "".join(newfield.raw for newfield in newfields):
            DissectionInvalidError(
                f"The byte values of the corrected field {field.name} do not match the dissected field.")

        return newfields

    # noinspection PyUnresolvedReferences
    prehooks  = {'dhcp.option.type_raw': _hookFirstByte.__func__}
    # noinspection PyUnresolvedReferences
    # posthooks = {}

    hooks = {
        'dhcp.option.type': _hookDhcpOptionType.__func__,
    }

class ParsingConstants422(ParsingConstants325):
    """
    Compatibility for tshark 4.2.2

    TODO Determine starting from which exact tshark version this JSON output format is used.
    """
    COMPATIBLE_TO = Version('4.2.2')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers325

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = ['Timestamps',]
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = [
        'eth.fcs.status',

        'udp.checksum.status', 'udp.stream', 'udp.time_relative', 'udp.time_delta', 'udp.possible_traceroute',

        'tcp.stream', 'tcp.completeness', 'tcp.len', 'tcp.nxtseq', 'tcp.checksum.status', 'Timestamps',
        'tcp.time_relative', 'tcp.time_delta', 'tcp.seq', 'tcp.ack', 'tcp.completeness.syn', 'tcp.completeness.ack',
        'tcp.completeness.syn-ack', 'tcp.completeness.rst', 'tcp.completeness.fin', 'tcp.completeness.data',
        'tcp.completeness.str', 'tcp.segment.count', 'tcp.reassembled.length',

        'dhcp.secs_le',
    ]
    IGNORE_WHEN_FLATTENING = [ 'data' ]
    IGNORE_IN_PROTOCOL_STACK = ['ethertype', 'data']
    INCOMPLETEFIELDS = [
        '_ws.expert.message', '_ws.expert.severity', '_ws.expert.group',

        'eth.fcs.status',

        'udp.checksum.status', 'udp.stream', 'udp.time_relative', 'udp.time_delta', 'udp.possible_traceroute',

        'tcp.stream', 'tcp.completeness', 'tcp.len', 'tcp.nxtseq', 'tcp.checksum.status', 'tcp.time_relative',
        'tcp.time_delta', 'tcp.seq', 'tcp.ack', 'tcp.completeness.syn', 'tcp.completeness.ack',
        'tcp.completeness.syn-ack', 'tcp.completeness.rst', 'tcp.completeness.fin', 'tcp.completeness.data',
        'tcp.completeness.str', 'tcp.segment.count', 'tcp.reassembled.length', 'tcp.segment.count',
        'tcp.reassembled.length',

        'dhcp.secs_le',
    ]
    KNOWNNONCOVERED = ['nbns']
    IGNORENONCOVERED = ['dhcp.option.type']

    TYPELOOKUP = dict()
