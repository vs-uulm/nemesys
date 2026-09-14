from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_SLL(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'sll': [ {
            'field': 'sll.pkttype',
            'filter': lambda x: True,
            'select': lambda x: "00"
        } ]  # return a constant 'select' value to denote a protocol with only one single message type
    }
    NAMED_TYPES = {}


class SLL(ParsingConstants):
    """Linux Cooked Capture - sll"""
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_SLL

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = []

    EXCLUDE_SUB_FIELDS = ['sll.src_tree']
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = ['sll']
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()

    prehooks = dict()
    posthooks = dict()


class SLL362(SLL):
    COMPATIBLE_TO = Version('3.6.2')


class SLL422(SLL362):
    """
    Compatibility for tshark 4.2.2
    """
    COMPATIBLE_TO = Version('4.2.2')

    TYPELOOKUP: Dict[str, str] = {
        'sll.pkttype': 'enum',
        'sll.hatype': 'enum',
        'sll.halen': 'len',
        'sll.src.eth': 'macaddr',
        'sll.src.other': 'bytes',
        'sll.addr': 'bytes',
        'sll.protocol': 'enum',
        'sll.etype': 'enum',
        'sll.unused': 'pad',
    }
