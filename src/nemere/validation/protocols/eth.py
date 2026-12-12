from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_Eth(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'eth': [ {
            'field': 'eth.dst',
            'filter': lambda x: True,
            'select': lambda x: "00"
        } ]  # return a constant 'select' value to denote a protocol with only one single message type
    }
    NAMED_TYPES = {}

class Eth(ParsingConstants):
    """Ethernet - eth"""
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_Eth

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [  ]

    EXCLUDE_SUB_FIELDS = [ 'eth.dst_tree', 'eth.src_tree', ]
    INCLUDE_SUBFIELDS = [  ]
    RECORD_STRUCTURE = [  ]

    PSEUDOFIELDS = [  ]
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = [  ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()

    prehooks = dict()
    posthooks = dict()


class Eth362(Eth):
    COMPATIBLE_TO = Version('3.6.2')


class Eth422(Eth362):
    """
    Compatibility for tshark 4.2.2

    TODO Determine starting from which exact tshark version this JSON output format is used.
    """
    COMPATIBLE_TO = Version('4.2.2')

    PSEUDOFIELDS = [
        'eth.fcs.status',
    ]

    IGNORE_IN_PROTOCOL_STACK = [
        'ethertype',
    ]

    INCOMPLETEFIELDS = [
        'eth.fcs.status',
    ]

    TYPELOOKUP: Dict[str, str] = dict()
    # Known types: {'int', 'macaddr', 'crypto', 'int_le', 'flags', 'pad', 'timestamp_le', '???', 'ipv6', 'timestamp', 'chars', 'ipv4', 'enum', 'id', 'checksum', 'addr', 'bytes', 'unknown', 'len'}
    TYPELOOKUP['eth.addr'] = 'macaddr'
    TYPELOOKUP['eth.dst'] = 'macaddr'
    TYPELOOKUP['eth.src'] = 'macaddr'
    TYPELOOKUP['eth.type'] = 'int' # unsigned integer, 2 bytes
    TYPELOOKUP['eth.fcs'] = 'checksum'
    TYPELOOKUP['eth.padding'] = 'pad'
    TYPELOOKUP['eth.trailer'] = 'pad'

    TYPELOOKUP['vlan.priority'] = 'int'  # has value: 005a
    TYPELOOKUP['vlan.etype'] = 'enum'  # has value: 0800
    TYPELOOKUP['vlan.trailer'] = 'pad'


class Eth440(Eth422):
    """Compatibility for tshark >= 4.4.0 (`eth.stream` introduced in Wireshark 4.4.0)."""
    COMPATIBLE_TO = Version('4.4.0')

    PSEUDOFIELDS = [
        'eth.stream',
    ]
    INCOMPLETEFIELDS = [
        'eth.stream',
    ]
