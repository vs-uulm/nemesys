from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_IP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'ip': ['ip.version']
    }
    NAMED_TYPES = {}

class IP(ParsingConstants):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_IP

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [
        'ip.hdr_len_raw', # ip.hdr_len is the second half-byte of ip.version - tshark contains the full byte in both field raw values
        'ip.addr_raw', 'ip.src_host_raw', 'ip.host_raw', 'ip.dst_host_raw',
        'ip.flags_raw', # 'ip.flags' is the first half-byte of 'ip.frag_offset' - tshark contains the full byte in both field raw values
    ]



    EXCLUDE_SUB_FIELDS = [ 'ip.dsfield_tree', 'ip.flags_tree' ]
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = [ 'ip.checksum.status', 'ip.ttl.too_small' ]
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = [ 'ip.checksum.status', 'ip.ttl.too_small' ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()

    TYPELOOKUP['ip.version'] = 'enum'  # has value: 45
    TYPELOOKUP['ip.dsfield'] = 'enum'  # has value: 00
    TYPELOOKUP['ip.len'] = 'int'  # has value: 0057
    TYPELOOKUP['ip.id'] = 'id'  # has value: 0000
    TYPELOOKUP['ip.frag_offset'] = 'int'  # has value: 4000
    TYPELOOKUP['ip.ttl'] = 'int'  # has value: 40
    TYPELOOKUP['ip.proto'] = 'enum'  # has value: 11
    TYPELOOKUP['ip.checksum'] = 'checksum'  # has value: ac7a
    TYPELOOKUP['ip.src'] = 'addr'  # has value: 0a0d0001
    TYPELOOKUP['ip.dst'] = 'addr'  # has value: 0a0d7a01

    prehooks = dict()
    posthooks = dict()


class IP422(IP):
    COMPATIBLE_TO = Version('4.2.2')

    PSEUDOFIELDS = [ 'ip.checksum.status', 'ip.ttl.too_small', ]
    INCOMPLETEFIELDS = [ 'ip.checksum.status', 'ip.ttl.too_small', ]


class IP440(IP422):
    """Compatibility for tshark >= 4.4.0 (`ip.stream` introduced in Wireshark 4.4.0)."""
    COMPATIBLE_TO = Version('4.4.0')

    PSEUDOFIELDS = [ 'ip.stream', ]
    INCOMPLETEFIELDS = [ 'ip.stream', ]
