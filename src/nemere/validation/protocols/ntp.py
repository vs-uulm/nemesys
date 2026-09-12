"""
NTP Protocol Parsing Constants.
"""

from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_NTP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'ntp': [{
            'field': 'ntp.flags',
            'filter': lambda v: True,
            'select': lambda w: int.from_bytes(bytes.fromhex(w), "big") & 0xc7  # mask out the version
        }]
    }

    NAMED_TYPES = {
        'ntp.flags': {
            3: 'client synchronized',
            1: 'client synchronized',
            4: 'server synchronized',
            5: 'broadcast synchronized',
            193: 'client unsynchronized',
            195: 'client unsynchronized',
            196: 'server unsynchronized',
            197: 'broadcast unsynchronized',
        },
    }


class NTP(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_NTP

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = [
        'ntp.flags_tree',
    ]
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP: Dict[str, str] = {
        'ntp.flags': 'flags',
        'ntp.stratum': 'flags',
        'ntp.ppoll': 'int',
        'ntp.precision': 'int',
        'ntp.rootdelay': 'int',
        'ntp.rootdispersion': 'int',
        'ntp.refid': 'ipv4',
        'ntp.reftime': 'timestamp',
        'ntp.org': 'timestamp',
        'ntp.rec': 'timestamp',
        'ntp.xmt': 'timestamp',
        'ntp.keyid': 'id',
        'ntp.mac': 'checksum',
        'ntp.priv.auth_seq': 'int',
        'ntp.priv.impl': 'int',
        'ntp.priv.reqcode': 'int',
        'ntp.ctrl.flags2': 'flags',
        'ntp.ctrl.sequence': 'int',
        'ntp.ctrl.status': 'flags',
        'ntp.ctrl.associd': 'id',
        'ntp.ctrl.offset': 'int',
        'ntp.ctrl.count': 'int',
        'ntp.ctrl.data': 'chars',
    }


class NTP325(NTP):
    COMPATIBLE_TO = Version('3.2.5')


class NTP422(NTP325):
    COMPATIBLE_TO = Version('4.2.2')
