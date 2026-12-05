from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_UDP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'udp': [ {
            'field': 'udp.srcport',
            'filter': lambda x: True,
            'select': lambda x: "00"
        } ]  # return a constant 'select' value to denote a protocol with only one single message type
    }
    NAMED_TYPES = {}

class UDP(ParsingConstants):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_UDP

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [ 'udp.port_raw', ]

    EXCLUDE_SUB_FIELDS = [ ]
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = [ 'udp.checksum.status', 'udp.stream', 'udp.time_relative', 'udp.time_delta', 'udp.possible_traceroute', ]
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = [ 'udp.checksum.status', 'udp.stream', 'udp.time_relative', 'udp.time_delta', 'udp.possible_traceroute', ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()

    TYPELOOKUP['udp.srcport'] = 'addr'  # has value: 0035
    TYPELOOKUP['udp.dstport'] = 'addr'  # has value: 0e35
    TYPELOOKUP['udp.length'] = 'int'  # has value: 019d
    TYPELOOKUP['udp.checksum'] = 'checksum'  # has value: 82f6
    TYPELOOKUP['udp.payload'] = 'bytes'

    prehooks = dict()
    posthooks = dict()


class UDP362(UDP):
    COMPATIBLE_TO = Version('3.6.2')


class UDP422(UDP362):
    COMPATIBLE_TO = Version('4.2.2')

    IGNORE_WHEN_FLATTENING = [ 'udp.payload' ]


class UDP440(UDP422):
    """Compatibility for tshark >= 4.4.0 (`udp.stream.pnum` introduced in Wireshark 4.4.0)."""
    COMPATIBLE_TO = Version('4.4.0')

    PSEUDOFIELDS = [ 'udp.stream.pnum', ]
    INCOMPLETEFIELDS = [ 'udp.stream.pnum', ]
