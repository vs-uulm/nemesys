from typing import Dict

from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_ICMP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'icmp': ['icmp.type']
    }
    NAMED_TYPES = {
        'icmp.type': {
            '00': 'Echo Reply',
            '01': 'Unassigned',
            '02': 'Unassigned',
            '03': 'Destination Unreachable',
            '04': 'Source Quench (Deprecated)',
            '05': 'Redirect',
            '06': 'Alternate Host Address (Deprecated)',
            '07': 'Unassigned',
            '08': 'Echo',
            '09': 'Router Advertisement',
            '0a': 'Router Selection',
            '0b': 'Time Exceeded',
            '0c': 'Parameter Problem',
            '0d': 'Timestamp',
            '0e': 'Timestamp Reply',
            '0f': 'Information Request (Deprecated)',
            '10': 'Information Reply (Deprecated)',
            '11': 'Address Mask Request (Deprecated)',
            '12': 'Address Mask Reply (Deprecated)',
            '13': 'Reserved (for Security)',
            '14': 'Reserved (for Robustness Experiment)',
            '15': 'Reserved (for Robustness Experiment)',
            '16': 'Reserved (for Robustness Experiment)',
            '17': 'Reserved (for Robustness Experiment)',
            '18': 'Reserved (for Robustness Experiment)',
            '19': 'Reserved (for Robustness Experiment)',
            '1a': 'Reserved (for Robustness Experiment)',
            '1b': 'Reserved (for Robustness Experiment)',
            '1c': 'Reserved (for Robustness Experiment)',
            '1d': 'Reserved (for Robustness Experiment)',
            '1e': 'Traceroute (Deprecated)',
            '1f': 'Datagram Conversion Error (Deprecated)',
            '20': 'Mobile Host Redirect (Deprecated)',
            '21': 'IPv6 Where-Are-You (Deprecated)',
            '22': 'IPv6 I-Am-Here (Deprecated)',
            '23': 'Mobile Registration Request (Deprecated)',
            '24': 'Mobile Registration Reply (Deprecated)',
            '25': 'Domain Name Request (Deprecated)',
            '26': 'Domain Name Reply (Deprecated)',
            '27': 'SKIP (Deprecated)',
            '28': 'Photuris',
            '29': 'ICMP messages utilized by experimental mobility protocols such as Seamoby',
            '2a': 'Extended Echo Request',
            '2b': 'Extended Echo Reply',
            '2c-fc': 'Unassigned',
            'fd': 'RFC3692-style Experiment 1',
            'fe': 'RFC3692-style Experiment 2',
        }
    }

class ICMP(ParsingConstants):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_ICMP

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [ 'icmp.ident_le_raw', 'icmp.seq_le_raw' ]

    EXCLUDE_SUB_FIELDS = []
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()
    TYPELOOKUP['icmp.type'] = 'enum'  # has value: 08
    TYPELOOKUP['icmp.code'] = 'enum'  # has value: 00
    TYPELOOKUP['icmp.checksum'] = 'checksum'  # has value: d2ff
    TYPELOOKUP['icmp.ident'] = 'enum'  # has value: 0200
    TYPELOOKUP['icmp.seq'] = 'int_le'  # has value: 2300
    TYPELOOKUP['data'] = 'bytes'  # has value: 00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
    TYPELOOKUP['icmp.data'] = 'bytes'
    TYPELOOKUP['icmp.unused'] = 'pad'  # has value: 00000000
    TYPELOOKUP['icmp.ext.res'] = 'flags'  # has value: 2000
    TYPELOOKUP['icmp.ext.checksum'] = 'checksum'  # has value: 4a8e
    TYPELOOKUP['icmp.ext.length'] = 'int'  # has value: 0008
    TYPELOOKUP['icmp.ext.class'] = 'enum'  # has value: 01
    TYPELOOKUP['icmp.ext.ctype'] = 'enum'  # has value: 01
    TYPELOOKUP['icmp.mpls.label'] = 'int'  # has value: 936701
    TYPELOOKUP['icmp.mpls.ttl'] = 'int'  # has value: 01

    hooks = {
        'icmp.mpls.exp': ParsingConstants._hook_remove_field,
    }

class ICMP422(ICMP):
    COMPATIBLE_TO = Version('4.2.2')

    PSEUDOFIELDS = [
        'icmp.checksum.status', 'data.len', 'icmp.resp_to', 'icmp.resptime', 'icmp.ext.checksum.status',
    ]
    INCOMPLETEFIELDS = [
        'icmp.checksum.status', 'data.len', 'icmp.resp_to', 'icmp.resptime', 'icmp.ext.checksum.status',
    ]
    KNOWNNONCOVERED = ['icmp',]