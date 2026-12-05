"""
Parsing Constants Module Registry.

This module defines the schema and constant mappings for network protocol message validation within the nemere framework.
It maintains type definitions, compatible tshark versions, and field lookup tables used during message dissection and
validation processes throughout the package.

Core Responsibilities:
    - Define MESSAGE_TYPE_IDS that identify specific protocol message formats
    - Provide TYPELOOKUP mappings for field name to value type conversions (int, bytes, enum, flags)
    - Store COMPATIBLE_TO versions indicating which tshark/pyshark versions support each schema
    - Configure IGNORE_FIELDS and EXCLUDE_SUB_FIELDS to filter irrelevant data from dissections (legacy)
    - Register hooks for processing fields that require special handling during dissection

Usage in Validation Pipeline:
    The ParsingConstants instances are retrieved via ParsedMessage.getCompatibleConstants() method,
    which automatically selects the appropriate schema based on the running tshark version. Protocol-specific
    constants are automatically discovered and loaded from nemere.validation.protocols.* modules.

See Also:
    nemere.validation.tsharkParser - tshark Parser Module automatically using the constants
            compatible with the used tshark version.
"""

import inspect
import re
import warnings
from datetime import datetime
from itertools import chain
from typing import Sequence, Type, Dict, Any, Union, List, Callable, Generator, Tuple, Optional
from packaging.version import Version

from nemere.validation import protocols
from nemere.validation.dissection import Field


def deprecated_legacy(func_or_attr_name: str):
    """Decorator or notice for marking attributes and functions only used by legacy parsers."""
    pass


class MessageTypeIdentifiers(object):
    """
    Fields or combinations of field that identify a message type for a specific protocol.
    """

    def __init__(self, compatibleProtocols: Sequence[Type['ParsingConstants']]):
        self._collect_superclasses()
        for p in compatibleProtocols:
            self.import_protocol(p.MESSAGE_TYPE_IDS)

    FOR_PROTCOL: Dict[str, List[Union[str, Dict[str, Union[str, Callable]]]]] = dict()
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
    NAMED_TYPES: Dict[str, Dict[Union[str, int, bool], str]] = dict()

    def _collect_superclasses(self):
        supers = type(self).mro()
        for mti in reversed(supers):
            if issubclass(mti, MessageTypeIdentifiers):
                self.import_protocol(mti)

    def __resolve_type_name(self, fieldname: str, fieldvalue: str):
        return self.NAMED_TYPES[fieldname][fieldvalue] \
            if fieldname in self.NAMED_TYPES \
               and fieldvalue in self.NAMED_TYPES[fieldname] \
            else "{}={}".format(fieldname, fieldvalue)

    # Would be circular import: `from nemere.validation.parsedMessage import ParsedMessage`
    def type_of_message(self, message):
        """
        Retrieve the type of the given message from the FOR_PROTCOL dict.
        :type message: nemere.validation.parsedMessage.ParsedMessage
        """
        if message.protocolname in self.FOR_PROTCOL:
            idFields = self.FOR_PROTCOL[message.protocolname]
            resolvedTypeName = []
            for ifield in idFields:
                if isinstance(ifield, dict):  # complex type identifiers with filter and selector
                    ifv = message.get_values_by_name(ifield['field'])
                    if not ifv:
                        continue  # to next field
                    for idvalue in ifv:
                        if ifield['filter'](idvalue):
                            selectedid = ifield['select'](idvalue)
                            resolvedTypeName.append(
                                self.__resolve_type_name(ifield['field'], selectedid))
                else:  # simple identifier
                    selectedid = message.get_values_by_name(ifield)
                    for ifv in selectedid:
                        # noinspection PyTypeChecker
                        resolvedTypeName.append(self.__resolve_type_name(ifield, ifv))
            if len(resolvedTypeName) > 0:
                return ":".join(resolvedTypeName)

        # message identifier not known (outer if-statement)
        # or filter never matched (if-statement inside dict handling branch)
        raise Exception("No message type identifier known for protocol {}".format(message.protocolname))

    @staticmethod
    def update_recursive(d: Dict[Any, Union[Dict, List, Any]], u: Dict[Any, Union[Dict, List, Any]]):
        """
        Update dict d with values from dict u. If u's value is a dict,
        recursively update the corresponding dict in d's value.
        """
        for k, v in u.items():
            if isinstance(v, Dict):
                d[k] = MessageTypeIdentifiers.update_recursive(d.get(k, {}), v)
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

    def import_protocol(self, mtid: Type['MessageTypeIdentifiers']):
        MessageTypeIdentifiers.update_recursive(self.FOR_PROTCOL, mtid.FOR_PROTCOL)
        MessageTypeIdentifiers.update_recursive(self.NAMED_TYPES, mtid.NAMED_TYPES)


class MessageTypeIdentifiers226(MessageTypeIdentifiers):
    """Legacy subclass for tshark 2.2.6 compatibility."""
    pass


class MessageTypeIdentifiers325(MessageTypeIdentifiers226):
    """Legacy subclass for tshark 3.2.5 compatibility."""
    pass


class ParsingConstants(object):
    """
    Class to hold constants necessary for the interpretation of the tshark dissectors.
    Basic class with no specific protocol knowledge. Subclasses of this class extend the protocol knowledge according
    to the tshark version they are compatible with.

    Individual protocols are defined in nemere.validation.protocols as modules.

    **Caution:** The dynamic importing of the protocols from the subpackage takes rather long, so instances of this
    class should be cached and reused, not newly constructed too often.

    Automatically get the correct ParsingConstants subclass for your tshark version by calling
    either `ParsedMessage.getCompatibleConstants()`
    or `ParsingConstants.getCompatibleConstants(tsharkVersion)`
    """

    def __init__(self):
        compatibleProtocols = list(type(self).protocols(type(self).COMPATIBLE_TO))

        # Define copies of the class variables to use in the object instance.
        self.TYPELOOKUP = type(self)._collect_attribute("TYPELOOKUP")  # type: Dict[str, str]
        for p in compatibleProtocols:
            self.TYPELOOKUP.update(p._collect_attribute("TYPELOOKUP"))
        self.MESSAGE_TYPE_IDS = type(self).MESSAGE_TYPE_IDS(compatibleProtocols)  # type: MessageTypeIdentifiers

        # # # # # # # # # # # # # # # # # # # # # #
        # Legacy attributes: Only used by deprecated parser DirectParsedMessage
        # # # # # # # # # # # # # # # # # # # # # #
        self.IGNORE_FIELDS = type(self)._collect_attribute("IGNORE_FIELDS") \
                            + list(chain.from_iterable(p._collect_attribute("IGNORE_FIELDS") for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""

        self.EXCLUDE_SUB_FIELDS = type(self)._collect_attribute("EXCLUDE_SUB_FIELDS") \
                            + list(chain.from_iterable(p._collect_attribute("EXCLUDE_SUB_FIELDS") for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""

        self.INCLUDE_SUBFIELDS = type(self)._collect_attribute("INCLUDE_SUBFIELDS") \
                            + list(chain.from_iterable(p._collect_attribute("INCLUDE_SUBFIELDS") for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""

        self.INCLUDE_SUBFIELDS_RE = type(self)._collect_attribute("INCLUDE_SUBFIELDS_RE") \
                            + list(chain.from_iterable(p._collect_attribute("INCLUDE_SUBFIELDS_RE") for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""

        self.RECORD_STRUCTURE = type(self)._collect_attribute("RECORD_STRUCTURE") \
                            + list(chain.from_iterable(p._collect_attribute("RECORD_STRUCTURE") for p in compatibleProtocols))
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""

        self.prehooks: Dict[str, Callable] = type(self)._collect_attribute("prehooks")
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        for p in compatibleProtocols:
            self.prehooks.update(p._collect_attribute("prehooks"))

        self.posthooks: Dict[str, Callable] = type(self)._collect_attribute("posthooks")
        """DEPRECATED: Only used by legacy parser DirectParsedMessage"""
        for p in compatibleProtocols:
            self.posthooks.update(p._collect_attribute("posthooks"))
        # # # # # # # # # # # # # # # # # # # # # #

        # Dissection attributes used in modern validation pipeline
        self.hooks: Dict[str, Callable] = type(self)._collect_attribute("hooks")
        """Used in nemere.validation.dissectionHandler.DissectionHandler.createDissectedMessages"""
        for p in compatibleProtocols:
            self.hooks.update(p._collect_attribute("hooks"))

        self.PSEUDOFIELDS = (type(self)._collect_attribute("PSEUDOFIELDS")
                    + list(chain.from_iterable(p._collect_attribute("PSEUDOFIELDS") for p in compatibleProtocols)))

        self.IGNORE_WHEN_FLATTENING = (type(self)._collect_attribute("IGNORE_WHEN_FLATTENING")
                    + list(chain.from_iterable(p._collect_attribute("IGNORE_WHEN_FLATTENING") for p in compatibleProtocols)))
        self.IGNORE_IN_PROTOCOL_STACK = (type(self)._collect_attribute("IGNORE_IN_PROTOCOL_STACK")
                    + list(chain.from_iterable(p._collect_attribute("IGNORE_IN_PROTOCOL_STACK") for p in compatibleProtocols)))
        self.INCOMPLETEFIELDS = (type(self)._collect_attribute("INCOMPLETEFIELDS")
                    + list(chain.from_iterable(p._collect_attribute("INCOMPLETEFIELDS") for p in compatibleProtocols)))
        self.KNOWNNONCOVERED = (type(self)._collect_attribute("KNOWNNONCOVERED")
                    + list(chain.from_iterable(p._collect_attribute("KNOWNNONCOVERED") for p in compatibleProtocols)))
        self.IGNORENONCOVERED = (type(self)._collect_attribute("IGNORENONCOVERED")
                    + list(chain.from_iterable(p._collect_attribute("IGNORENONCOVERED") for p in compatibleProtocols)))
        self.FLATTEN_SUBFIELDS_WITH_GAPS = (type(self)._collect_attribute("FLATTEN_SUBFIELDS_WITH_GAPS")
                    + list(chain.from_iterable(p._collect_attribute("FLATTEN_SUBFIELDS_WITH_GAPS") for p in compatibleProtocols)))

    COMPATIBLE_TO: Version = Version("0")
    COMPATIBLE_FROM: Optional[Version] = None
    """
    Optional minimum tshark version at which a breaking format/schema change in this
    ParsingConstants subclass takes effect. When set, ``get_compatible_constants``
    will never select this subclass for tshark versions strictly older than
    ``COMPATIBLE_FROM``.
    """

    RAW_FIELD_LENGTH: int = 5
    """Expected length of `*_raw` JSON arrays emitted by `tshark -T json -x`."""

    RAW_FIELD_SUPPORTED_LENGTHS: Tuple[int, ...] = (5,)
    """Accepted lengths of `*_raw` JSON arrays (keeps compatibility with older fixtures)."""

    TIME_EPOCH_ISO8601: bool = False
    """Whether tshark emits `frame.time_epoch` as an ISO-8601 UTC timestamp (True since tshark 4.6.0)."""

    _ISO8601_TIMESTAMP_RE = re.compile(
        r'^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?$'
    )

    @classmethod
    def is_raw_field_value(cls, value: Any) -> bool:
        """Check whether a parsed JSON value matches the tshark `*_raw` array structure."""
        return isinstance(value, list) and len(value) in cls.RAW_FIELD_SUPPORTED_LENGTHS

    @classmethod
    def normalize_time_epoch(cls, raw_epoch: Any) -> Any:
        """
        Normalize `frame.time_epoch` metadata values to a numeric Unix epoch string.

        Up to tshark 4.5.x, `frame.time_epoch` is emitted as a numeric epoch string
        (e.g. ``'1579076045.870289000'``). Starting in tshark 4.6.0, `-T json` emits
        all `FT_ABSOLUTE_TIME` fields as ISO-8601 UTC strings
        (e.g. ``'2020-01-15T08:14:05.870289000Z'``). This converts ISO-8601 timestamps
        to numeric epoch strings while preserving sub-second nanosecond digits verbatim.
        """
        if not isinstance(raw_epoch, str):
            return raw_epoch
        match = cls._ISO8601_TIMESTAMP_RE.match(raw_epoch.strip())
        if not match:
            return raw_epoch
        base_dt_str, frac_str, tz_str = match.groups()
        if not tz_str or tz_str == 'Z':
            tz_suffix = '+00:00'
        elif len(tz_str) == 5 and tz_str[0] in ('+', '-'):
            tz_suffix = f"{tz_str[:3]}:{tz_str[3:]}"
        else:
            tz_suffix = tz_str
        dt = datetime.fromisoformat(f"{base_dt_str}{tz_suffix}")
        whole_seconds = int(dt.timestamp())
        if frac_str is not None:
            return f"{whole_seconds}.{frac_str}"
        return str(whole_seconds)

    @classmethod
    def parse_time_epoch(cls, raw_epoch: Any) -> float:
        """Parse a `frame.time_epoch` value (numeric or ISO-8601 string) to float epoch seconds."""
        return float(cls.normalize_time_epoch(raw_epoch))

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
    # Legacy class attributes (Deprecated: only used by legacy messageParser)
    # # # # # # # # # # # # # # # # # # # # # #
    IGNORE_FIELDS: List[str] = list()
    """.. deprecated:: Only used by legacy parser DirectParsedMessage."""

    EXCLUDE_SUB_FIELDS: List[str] = list()
    """
    .. deprecated:: Only used by legacy parser DirectParsedMessage.
    
    A convenience list for debugging: names of fields that need not give a warning if ignored.
    """

    INCLUDE_SUBFIELDS: List[str] = list()
    """
    .. deprecated:: Only used by legacy parser DirectParsedMessage.
    
    names of field nodes in the json which should be descended into.
    """

    INCLUDE_SUBFIELDS_RE: List[re.Pattern] = list()
    """
    .. deprecated:: Only used by legacy parser DirectParsedMessage.
    
    regexes of field nodes in the json which should be descended into.
    """

    RECORD_STRUCTURE: List[str] = list()
    """
    .. deprecated:: Only used by legacy parser DirectParsedMessage.
    
    names of field nodes in the json that have a 
    record structure (list[list[tuples], not list[tuples[str, tuple]]).
    """

    prehooks: Dict[str, Callable] = dict()
    """.. deprecated:: Only used by legacy parser DirectParsedMessage."""

    posthooks: Dict[str, Callable] = dict()
    """.. deprecated:: Only used by legacy parser DirectParsedMessage."""

    # Dissection attributes
    hooks: Dict[str, Callable] = dict()

    PSEUDOFIELDS: List[str] = list()
    """
    Filter the warning from nemere.validation.tsharkParser.TsharkParser._parseLayerStructure
        "JSON broken: Encountered field with no raw value"
        in nemere.validation.dissectionHandler.DissectionHandler._dissectTrace
    """

    IGNORE_WHEN_FLATTENING: List[str] = list()
    """filter layers in nemere.validation.tsharkParser.Frame.flattenLayers"""

    IGNORE_IN_PROTOCOL_STACK: List[str] = list()
    """filter layers in nemere.validation.tsharkParser.Frame.protocols"""

    INCOMPLETEFIELDS: List[str] = list()
    """
    suppress warnings in nemere.validation.tsharkParser.TsharkParser._constructAndAppendLayer
       "Ignoring incomplete field"
    """

    KNOWNNONCOVERED: List[str] = list()
    """
    Return dummy filler fields for not fully covered by subfields 
       in nemere.validation.tsharkParser.FrameInspector._flattenFields.
    """

    IGNORENONCOVERED: List[str] = list()
    """
    Suppress warnings about not fully covered by subfields in nemere.validation.tsharkParser.FrameInspector._flattenFields 
       "Returning field itself."
    """

    FLATTEN_SUBFIELDS_WITH_GAPS: List[str] = list()
    """
    Yield subfields even if the field is not fully covered by subfields (e.g. session layer header like 'nbss').
    """

    MESSAGE_TYPE_IDS = MessageTypeIdentifiers

    @classmethod
    def get_all_subclasses(cls) -> List[Type['ParsingConstants']]:
        """
        >>> ParsingConstants.get_all_subclasses()
        [<class 'nemere.validation.parsingConstants.ParsingConstants226'>, ...
        """
        all_subclasses = []
        for subclass in cls.__subclasses__():
            if ".protocols." not in subclass.__module__:
                all_subclasses.append(subclass)
                all_subclasses.extend(subclass.get_all_subclasses())
        return all_subclasses

    @classmethod
    def _collect_attribute(cls, attribute: str) -> Union[List, Dict]:
        """
        Collect values of an attribute across the class inheritance MRO.

        Traverses the Method Resolution Order (MRO) of `cls` to aggregate class-level
        attributes defined in superclasses and subclasses. If the attribute is a dictionary,
        the entries are merged with child classes overriding parents. If the attribute is a
        list, items are concatenated across superclasses and subclasses.

        :param attribute: The attribute name to collect across the class hierarchy.
        :return: A merged list or dictionary of the requested attribute.
        :raises ValueError: If the attribute does not exist on `cls`.
        """
        if not hasattr(cls, attribute):
            raise ValueError("Unknown attribute '%s'" % attribute)
        supers = cls.mro()

        if isinstance(getattr(cls, attribute), dict):
            retList = dict()
        else:
            retList = list()
        for pc in reversed(supers):
            if issubclass(pc, ParsingConstants) and hasattr(pc, attribute):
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
                import_module(protomod, package='.'.join(__name__.split('.')[:-1]))
            )

        for improt in importedProtocols:
            protoClasses = []
            for name, obj in inspect.getmembers(improt):
                if inspect.isclass(obj) and issubclass(obj, ParsingConstants) and obj != ParsingConstants:
                    protoClasses.append(obj)
            compatibleClasses = [cls for cls in protoClasses if cls.COMPATIBLE_TO <= compatibleTo]
            if compatibleClasses:
                yield max(compatibleClasses, key=lambda c: c.COMPATIBLE_TO)

    # # # # # # # # # # # # # # # # # # # # # #
    # Legacy hook functions (Deprecated: only used by legacy messageParser)
    # # # # # # # # # # # # # # # # # # # # # #

    @staticmethod
    def _hook_append_three_zeros(value, siblings) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookAppendThreeZeros is deprecated.", DeprecationWarning, stacklevel=2)
        return [('delimiter', '000000')]

    @staticmethod
    def _hook_append_four_zeros(value, siblings) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookAppendFourZeros is deprecated.", DeprecationWarning, stacklevel=2)
        return [('delimiter', '00000000')]

    @staticmethod
    def _hook_raise_not_impl(value, siblings) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookRaiseNotImpl is deprecated.", DeprecationWarning, stacklevel=2)
        raise NotImplementedError("Not supported due to unparsed field in the tshark dissector.")

    @staticmethod
    def _hook_remove_field(field: Field) -> List[Field]:
        """
        Hook to remove a field during dissection.
        """
        return []

    @staticmethod
    def _hook_append_colon(value, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookAppendColon is deprecated.", DeprecationWarning, stacklevel=2)
        return [('delimiter', '3a')]

    @staticmethod
    def _hook_append_space(value, siblings) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookAppendSpace is deprecated.", DeprecationWarning, stacklevel=2)
        return [('delimiter', '20')]

    @staticmethod
    def _hook_append_colon_space(value, siblings) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookAppendColonSpace is deprecated.", DeprecationWarning, stacklevel=2)
        return [('delimiter', '203a')]

    @staticmethod
    def _hook_irc_empty_trailer(value: str, siblings) -> Union[List[Tuple[str, str]], None]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookIRCemptyTrailer is deprecated.", DeprecationWarning, stacklevel=2)
        if len(value) == 0:
            return [('delimiter', '203a')]
        return None

    @staticmethod
    def _hook_append_crlf(value, siblings) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookAppendCRLF is deprecated.", DeprecationWarning, stacklevel=2)
        return [('delimiter', '0d0a')]

    @staticmethod
    def _hook_first_byte(value: list, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        .. deprecated:: Legacy hook for walkSubTree in DirectParsedMessage.
        """
        warnings.warn("Legacy hook _hookFirstByte is deprecated.", DeprecationWarning, stacklevel=2)
        return [('bootp.option.type', value[:2])]

    @staticmethod
    def get_compatible_constants(tsharkVersion: Version) -> 'ParsingConstants':
        """
        Retrieve the ParsingConstants compatible to specific versions of tshark.

        Subclasses with ``COMPATIBLE_FROM`` set are only eligible when
        ``tsharkVersion >= COMPATIBLE_FROM``, preventing breaking changes introduced
        in a newer release from being selected for older versions. Among eligible
        subclasses, the first whose ``COMPATIBLE_TO >= tsharkVersion`` is chosen,
        falling back to the latest eligible subclass.

        :return: Appropriate ParsingConstants instance
        """
        subParsingConstants = sorted(
            ((sub.COMPATIBLE_TO, sub) for sub in ParsingConstants.get_all_subclasses()),
            key=lambda s: s[0]
        )
        eligible = [
            (compatibleTo, PC)
            for compatibleTo, PC in subParsingConstants
            if PC.COMPATIBLE_FROM is None or tsharkVersion >= PC.COMPATIBLE_FROM
        ]
        if not eligible:
            eligible = subParsingConstants

        constants = None
        for compatibleTo, PC in eligible:
            if tsharkVersion <= compatibleTo:
                constants = PC()
                break
        # default to the latest eligible version
        if not isinstance(constants, ParsingConstants):
            constants = eligible[-1][1]()
        return constants


class ParsingConstants226(ParsingConstants):
    """
    Class to hold constants necessary for the interpretation of the tshark dissectors.
    Version for tshark 2.2.6 and compatible.
    """
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers226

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
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP = {}
    prehooks = {}
    posthooks = {}
    hooks = {}


class ParsingConstants263(ParsingConstants226):
    """
    Compatibility for tshark 2.6.3 to 2.6.5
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
    FLATTEN_SUBFIELDS_WITH_GAPS = []


class ParsingConstants325(ParsingConstants263):
    """
    Compatibility for tshark 3.2.5
    """
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers325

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
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP = {}
    prehooks = {}
    posthooks = {}
    hooks = {}


class ParsingConstants422(ParsingConstants325):
    """
    Compatibility for tshark 4.2.2
    """
    COMPATIBLE_TO = Version('4.2.2')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers325

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = ['Timestamps']
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = ['data']
    INCOMPLETEFIELDS = [
        '_ws.expert.message', '_ws.expert.severity', '_ws.expert.group',
    ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP = {}


class ParsingConstants440(ParsingConstants422):
    """
    Compatibility for tshark >= 4.4.0 (up to 4.5.x).
    Wireshark 4.4.0 introduced new pseudo-fields (e.g. `ip.stream`, `udp.stream.pnum`)
    while retaining the 5-element `*_raw` JSON array and numeric `frame.time_epoch`.
    """
    COMPATIBLE_FROM = Version('4.4.0')
    COMPATIBLE_TO = Version('4.4.0')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers325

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
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP = {}


class ParsingConstants460(ParsingConstants440):
    """
    Compatibility for tshark >= 4.6.0 (verified on 4.6.4).
    Wireshark 4.6.0 introduced two breaking changes in `-T json -x` output:
      1. `*_raw` arrays grew from 5 to 6 elements (appending the data source index `src_idx`).
      2. Absolute time fields (including `frame.time_epoch`) are emitted in ISO-8601 UTC format.
    """
    COMPATIBLE_FROM = Version('4.6.0')
    COMPATIBLE_TO = Version('4.6.0')
    MESSAGE_TYPE_IDS = MessageTypeIdentifiers325

    RAW_FIELD_LENGTH = 6
    RAW_FIELD_SUPPORTED_LENGTHS = (5, 6)
    TIME_EPOCH_ISO8601 = True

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
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP = {}
