from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_IP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'ipv6': ['ipv6.version']
    }
    NAMED_TYPES = {}

class IP(ParsingConstants):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_IP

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
    TYPELOOKUP: Dict[str, str] = dict()

    prehooks = dict()
    posthooks = dict()


class IP362(IP):
    COMPATIBLE_TO = Version('3.6.2')

    PSEUDOFIELDS = [ 'ipv6.opt.unknown_data.expert', 'ipv6.hopopts.not_first',
                     'ipv6.opt.header_mismatch', 'ipv6.opt.invalid_len', ]
    INCOMPLETEFIELDS = [ 'ipv6.opt.unknown_data.expert', 'ipv6.hopopts.not_first',
                     'ipv6.opt.header_mismatch', 'ipv6.opt.invalid_len', ]


class IP422(IP362):
    COMPATIBLE_TO = Version('4.2.2')

    # PSEUDOFIELDS = [  ]
    # INCOMPLETEFIELDS = [  ]
