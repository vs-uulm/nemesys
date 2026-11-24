"""
NBNS (NetBIOS Name Service) Protocol Parsing Constants.
"""

from typing import Dict, List, Tuple
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_NBNS(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'nbns': ['nbns.flags'],
    }

    NAMED_TYPES = {
        'nbns.flags': {
            '0110': 'Name query',
            '2810': 'Registration',
            '2910': 'Registration (recursion)',
            '3010': 'Release',
            '8500': 'Response',
        },
    }


def _hook_append_four_zeros(value, siblings) -> List[Tuple[str, str]]:
    """Hook to return 4 zero bytes delimiter."""
    return [('delimiter', '00000000')]


class NBNS(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_NBNS

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = [
        'nbns.flags_tree', 'nbns.nb_flags_tree',
    ]
    INCLUDE_SUBFIELDS = [
        'Queries', 'Answers', 'Additional records',
    ]
    RECORD_STRUCTURE = [
        'Queries', 'Answers', 'Additional records',
    ]

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP: Dict[str, str] = {
        'nbns.id': 'id',
        'nbns.flags': 'flags',
        'nbns.count.queries': 'int',
        'nbns.count.answers': 'int',
        'nbns.count.auth_rr': 'int',
        'nbns.count.add_rr': 'int',
        'nbns.name': 'chars',
        'nbns.type': 'flags',
        'nbns.class': 'flags',
        'nbns.ttl': 'int',
        'nbns.data_length': 'int',
        'nbns.nb_flags': 'flags',
        'nbns.addr': 'ipv4',
    }

    prehooks = {}
    posthooks = {
        'nbns.session_data_packet_size': _hook_append_four_zeros,
    }
    hooks = {}


class NBNS325(NBNS):
    COMPATIBLE_TO = Version('3.2.5')


class NBNS422(NBNS325):
    COMPATIBLE_TO = Version('4.2.2')

    KNOWNNONCOVERED = ['nbns']
