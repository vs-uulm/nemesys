from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_TCP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'tcp': [ {
            'field': 'tcp.srcport',
            'filter': lambda x: True,
            'select': lambda x: "00"
        } ]  # return a constant 'select' value to denote a protocol with only one single message type
    }
    NAMED_TYPES = {}

class TCP(ParsingConstants):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_TCP

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [  ]

    EXCLUDE_SUB_FIELDS = [  ]
    INCLUDE_SUBFIELDS = [  ]
    RECORD_STRUCTURE = [  ]

    PSEUDOFIELDS = [
        'tcp.seq', 'tcp.ack',
        'tcp.stream', 'tcp.completeness', 'tcp.len', 'tcp.nxtseq', 'tcp.checksum.status', 'Timestamps',
        'tcp.time_relative', 'tcp.time_delta', 'tcp.completeness.syn', 'tcp.completeness.ack',
        'tcp.completeness.syn-ack', 'tcp.completeness.rst', 'tcp.completeness.fin', 'tcp.completeness.data',
        'tcp.completeness.str', 'tcp.segment.count', 'tcp.reassembled.length',
    ]
    IGNORE_WHEN_FLATTENING = [
        'tcp.payload',
        'tcp.segments',
    ]
    IGNORE_IN_PROTOCOL_STACK = [
        'tcp.segments',
    ]
    INCOMPLETEFIELDS = [
        'tcp.seq', 'tcp.ack',
        'tcp.stream', 'tcp.completeness', 'tcp.len', 'tcp.nxtseq', 'tcp.checksum.status', 'tcp.time_relative',
        'tcp.time_delta', 'tcp.completeness.syn', 'tcp.completeness.ack',
        'tcp.completeness.syn-ack', 'tcp.completeness.rst', 'tcp.completeness.fin', 'tcp.completeness.data',
        'tcp.completeness.str', 'tcp.segment.count', 'tcp.reassembled.length',
    ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()

    prehooks = dict()
    posthooks = dict()


class TCP362(TCP):
    COMPATIBLE_TO = Version('3.6.2')


class TCP422(TCP362):
    """
    Compatibility for tshark 4.2.2

    TODO Determine starting from which exact tshark version this JSON output format is used.
    """
    COMPATIBLE_TO = Version('4.2.2')

    IGNORE_WHEN_FLATTENING = [ 'tcp.payload', 'tcp.segments' ]
    IGNORE_IN_PROTOCOL_STACK = [ 'tcp.segments' ]

    PSEUDOFIELDS = [
        'tcp.seq', 'tcp.ack',
        'tcp.stream', 'tcp.completeness', 'tcp.len', 'tcp.nxtseq', 'tcp.checksum.status', 'Timestamps',
        'tcp.time_relative', 'tcp.time_delta', 'tcp.completeness.syn', 'tcp.completeness.ack',
        'tcp.completeness.syn-ack', 'tcp.completeness.rst', 'tcp.completeness.fin', 'tcp.completeness.data',
        'tcp.completeness.str', 'tcp.segment.count', 'tcp.reassembled.length',
    ]

    INCOMPLETEFIELDS = [
        'tcp.seq', 'tcp.ack',
        'tcp.stream', 'tcp.completeness', 'tcp.len', 'tcp.nxtseq', 'tcp.checksum.status', 'tcp.time_relative',
        'tcp.time_delta', 'tcp.completeness.syn', 'tcp.completeness.ack',
        'tcp.completeness.syn-ack', 'tcp.completeness.rst', 'tcp.completeness.fin', 'tcp.completeness.data',
        'tcp.completeness.str', 'tcp.segment.count', 'tcp.reassembled.length',
    ]

    TYPELOOKUP: Dict[str, str] = dict()
    # Known types: {'int', 'macaddr', 'crypto', 'int_le', 'flags', 'pad', 'timestamp_le', '???', 'ipv6', 'timestamp', 'chars', 'ipv4', 'enum', 'id', 'checksum', 'addr', 'bytes', 'unknown', 'len'}
    TYPELOOKUP['tcp.srcport'] = 'addr'  # has value: 04ce
    TYPELOOKUP['tcp.dstport'] = 'addr'  # has value: 008b
    TYPELOOKUP['tcp.seq'] = 'int'  # has value: dd955822
    TYPELOOKUP['tcp.ack'] = 'int'  # has value: 81b2c885
    TYPELOOKUP['tcp.flags.str'] = 'flags'  # has value: 5018
    TYPELOOKUP['tcp.window_size_value'] = 'int'  # has value: 1e03
    TYPELOOKUP['tcp.checksum'] = 'checksum'  # has value: d7df
    TYPELOOKUP['tcp.urgent_pointer'] = 'int'  # has value: 0000
    TYPELOOKUP['tcp.options.nop'] = 'pad'  # has value: 01
    TYPELOOKUP['tcp.option_kind'] = 'enum'  # has value: 08
    TYPELOOKUP['tcp.option_len'] = 'len'  # has value: 0a
    TYPELOOKUP['tcp.options.timestamp.tsval'] = 'timestamp'  # has value: 00c0b0ff
    TYPELOOKUP['tcp.options.timestamp.tsecr'] = 'timestamp'  # has value: 06b3e6f0
    TYPELOOKUP['tcp.segment_data'] = 'unknown'


class TCP440(TCP422):
    """Compatibility for tshark >= 4.4.0 (`tcp.stream.pnum` introduced in Wireshark 4.4.0)."""
    COMPATIBLE_TO = Version('4.4.0')

    PSEUDOFIELDS = [ 'tcp.stream.pnum', ]
    INCOMPLETEFIELDS = [ 'tcp.stream.pnum', ]
