from typing import Dict

from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_DNS(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'dns'   : ['dns.flags', 'dns.qry.type'],
    }
    NAMED_TYPES = {
            'dns.flags' : {
            '0100': 'Standard query',
            '8182': 'Response (failure)',
            '8183': 'Response (no such name)',
            '8580': 'Response (success)',
        },
        'dns.qry.type': {
            '0001': 'A',
            '0002': 'NS',
            '0010': 'TXT',
            '001c': 'AAAA',
            '000f': 'MX',
            '000c': 'PTR',
            '0006': 'SOA',
            '0021': 'SRV',
        },
    }


class DNS(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_DNS

    INCLUDE_SUBFIELDS = [ 'Queries', 'Answers', 'Authoritative nameservers', ]
    PSEUDOFIELDS = [

    ]
    INCOMPLETEFIELDS = [

    ]


class DNS325(DNS):
    COMPATIBLE_TO = Version('3.2.5')

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [ 'dns.qry.name.len_raw', 'dns.count.labels_raw', ]

    EXCLUDE_SUB_FIELDS = [ 'dns.flags_tree', 'dns.id_tree', ]
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = [ 'Queries', 'Answers', 'Authoritative nameservers', ]

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = {}

    TYPELOOKUP['dns.id'] = 'id'  # transaction id/"cookie"
    TYPELOOKUP['dns.flags'] = 'flags'
    TYPELOOKUP['dns.count.queries'] = 'int'
    TYPELOOKUP['dns.count.answers'] = 'int'
    TYPELOOKUP['dns.count.auth_rr'] = 'int'
    TYPELOOKUP['dns.count.add_rr'] = 'int'
    TYPELOOKUP['dns.qry.name'] = 'chars'
    TYPELOOKUP['dns.qry.type'] = 'flags'  # or enum
    TYPELOOKUP['dns.qry.class'] = 'flags'  # or enum
    TYPELOOKUP['dns.resp.name'] = 'chars'  # has value: 0a6c697479616c65616b7300
    TYPELOOKUP['dns.resp.type'] = 'flags'  # or enum  # has value: 0001
    TYPELOOKUP['dns.resp.class'] = 'flags'  # or enum  # has value: 0001
    TYPELOOKUP['dns.resp.ttl'] = 'int'  # has value: 0000003c: unsigned
    TYPELOOKUP['dns.resp.len'] = 'int'  # has value: 0004
    TYPELOOKUP['dns.a'] = 'ipv4'  # has value: 0a10000a
    TYPELOOKUP['dns.ns'] = 'chars'  # has value: 012a00
    TYPELOOKUP['dns.ptr.domain_name'] = 'chars'  # has value: 0369726300
    TYPELOOKUP['dns.rr.udp_payload_size'] = 'int'  # has value: 1000
    TYPELOOKUP['dns.resp.ext_rcode'] = 'int'  # has value: 00
    TYPELOOKUP['dns.resp.edns0_version'] = 'int'  # has value: 00
    TYPELOOKUP['dns.resp.z'] = 'flags'  # has value: 8000
    TYPELOOKUP['dns.txt.length'] = 'int'  # has value: 44
    TYPELOOKUP['dns.txt'] = 'chars'  # has value: 676f6f676c652d736974652d766572696669636174696f6e3d39382d4c687939435365465133544a634b6e35314666506e437042564b4761746362787477594b79667173

    TYPELOOKUP['dns.soa.rname'] = 'chars'
    TYPELOOKUP['dns.soa.mname'] = 'chars'
    TYPELOOKUP['dns.soa.serial_number'] = 'int'
    TYPELOOKUP['dns.soa.refresh_interval'] = 'int'
    TYPELOOKUP['dns.soa.retry_interval'] = 'int'
    TYPELOOKUP['dns.soa.expire_limit'] = 'int'
    TYPELOOKUP['dns.soa.minimum_ttl'] = 'int'  # has value: 00015180
    TYPELOOKUP['dns.mx.preference'] = 'int'
    TYPELOOKUP['dns.mx.mail_exchange'] = 'chars'
    TYPELOOKUP['dns.aaaa'] = 'ipv6'
    TYPELOOKUP['dns.cname'] = 'chars'

    TYPELOOKUP['dns.soa.minimum_ttl'] = 'int'  # has value: 00000384
    TYPELOOKUP['dns.rrsig.type_covered'] = 'int'  # has value: 0006
    TYPELOOKUP['dns.rrsig.algorithm'] = 'enum'  # has value: 0d
    TYPELOOKUP['dns.rrsig.labels'] = 'enum'  # has value: 01
    TYPELOOKUP['dns.rrsig.original_ttl'] = 'int'  # has value: 00000384
    TYPELOOKUP['dns.rrsig.signature_expiration'] = 'timestamp'  # has value: 670fe249
    TYPELOOKUP['dns.rrsig.signature_inception'] = 'timestamp'  # has value: 67069761
    TYPELOOKUP['dns.rrsig.key_tag'] = 'enum'  # has value: e7da
    TYPELOOKUP['dns.rrsig.signers_name'] = 'chars'  # has value: 03636f6d00
    TYPELOOKUP['dns.rrsig.signature'] = 'crypto'  # has value: 00ff0dc2e1168305db6e23755f5221657c6476d2b6f495f9bbcb8f99bcc0edd46537083c5daa1f8a5c93d68a8f4833724403a1f1f3b731cd23f2c2f44667dc7a
    TYPELOOKUP['dns.nsec3.algo'] = 'enum'  # has value: 01
    TYPELOOKUP['dns.nsec3.flags'] = 'flags'  # has value: 01
    TYPELOOKUP['dns.nsec3.iterations'] = 'int'  # has value: 0000
    TYPELOOKUP['dns.nsec3.salt_value'] = 'crypto'  # has value: 73
    TYPELOOKUP['dns.nsec3.salt_length'] = 'int'  # has value: 00
    TYPELOOKUP['dns.nsec3.hash_length'] = 'int'  # has value: 14
    TYPELOOKUP['dns.nsec3.hash_value'] = 'crypto'  # has value: 6501a1f9b0431d4a29c7dfa99833a16ff9c8a2b5
    TYPELOOKUP['dns.rrsig.type_covered'] = 'int'  # has value: 0032

    TYPELOOKUP['dns.opt.code'] = 'enum'  # has value: 000a
    TYPELOOKUP['dns.opt.len'] = 'int'  # has value: 0008
    TYPELOOKUP['dns.opt.data'] = 'bytes'  # has value: 6429df77dc6cf1a1

    # RFC 2136 DNS Dynamic Updates
    TYPELOOKUP['dns.count.zones'] = 'int'  # has value: 0001
    TYPELOOKUP['dns.count.prerequisites'] = 'int'  # has value: 0002
    TYPELOOKUP['dns.count.updates'] = 'int'  # has value: 0000

    # RFC 2782 DNS SRV Resource Record
    TYPELOOKUP['dns.srv.service'] = 'chars'  # has value: c00c
    TYPELOOKUP['dns.srv.priority'] = 'int'  # has value: 0000
    TYPELOOKUP['dns.srv.weight'] = 'int'  # has value: 0064
    TYPELOOKUP['dns.srv.port'] = 'int'  # has value: 0185
    TYPELOOKUP['dns.srv.target'] = 'chars'  # has value: 0764632d626c756505626c75653202657800


class DNS422(DNS325):
    COMPATIBLE_TO = Version('4.2.2')

    PSEUDOFIELDS = [
        'dns.time', 'dns.response_to', 'dns.opt.cookie.server', 'dns.nsec3.salt_value', 'dns.unsolicited',
        'Queries', 'Authoritative nameservers', 'Additional records', 'Answers',

    ]
    INCOMPLETEFIELDS = [
        'dns.time', 'dns.response_to', 'dns.opt.cookie.server', 'dns.nsec3.salt_value', 'dns.unsolicited',
        'Queries', 'Authoritative nameservers', 'Additional records', 'Answers',

    ]
    KNOWNNONCOVERED = ['dns']
