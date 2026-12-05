from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_IPv6(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'ipv6': ['ipv6.version']
    }
    NAMED_TYPES = {}

class IPv6(ParsingConstants):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_IPv6

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [
    ]

    EXCLUDE_SUB_FIELDS = [  ]
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = [  ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = {
        'ipv6.version': 'enum',
        'ipv6.tclass': 'flags',
        'ipv6.flow': 'bytes',
        'ipv6.plen': 'int',
        'ipv6.nxt': 'enum',
        'ipv6.hlim': 'int',
        'ipv6.src': 'ip6addr',
        'ipv6.dst': 'ip6addr',
    }

    prehooks = dict()
    posthooks = dict()


class IPv6362(IPv6):
    COMPATIBLE_TO = Version('3.6.2')

    PSEUDOFIELDS = [ 'ipv6.opt.unknown_data.expert', 'ipv6.hopopts.not_first',
                     'ipv6.opt.header_mismatch', 'ipv6.opt.invalid_len', ]
    INCOMPLETEFIELDS = [ 'ipv6.opt.unknown_data.expert', 'ipv6.hopopts.not_first',
                     'ipv6.opt.header_mismatch', 'ipv6.opt.invalid_len', ]


class IPv6422(IPv6362):
    COMPATIBLE_TO = Version('4.2.2')

    # PSEUDOFIELDS = [  ]
    # INCOMPLETEFIELDS = [  ]


class IPv6440(IPv6422):
    """Compatibility for tshark >= 4.4.0 (`ipv6.stream` introduced in Wireshark 4.4.0)."""
    COMPATIBLE_TO = Version('4.4.0')

    PSEUDOFIELDS = [ 'ipv6.stream', ]
    INCOMPLETEFIELDS = [ 'ipv6.stream', ]
