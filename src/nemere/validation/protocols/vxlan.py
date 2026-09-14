from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_VXLAN(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'vxlan': [ {
            'field': 'vxlan.vni',
            'filter': lambda x: True,
            'select': lambda x: "00"
        } ]  # return a constant 'select' value to denote a protocol with only one single message type
    }
    NAMED_TYPES = {}


class VXLAN(ParsingConstants):
    """Virtual eXtensible Local Area Network - vxlan"""
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_VXLAN

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = []

    EXCLUDE_SUB_FIELDS = ['vxlan.flags_tree']
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = {
        'vxlan.flags': 'flags',
        'vxlan.gbp': 'flags',
        'vxlan.vni': 'id',
        'vxlan.reserved8': 'pad',
        'vxlan.reserved24': 'pad',
    }

    prehooks = dict()
    posthooks = dict()


class VXLAN362(VXLAN):
    COMPATIBLE_TO = Version('3.6.2')


class VXLAN422(VXLAN362):
    """
    Compatibility for tshark 4.2.2
    """
    COMPATIBLE_TO = Version('4.2.2')
