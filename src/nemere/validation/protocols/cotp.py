"""
COTP (ISO 8073 / ITU-T X.224) and TPKT (RFC 1006) Protocol Parsing Constants.
"""

from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_COTP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'tpkt': [
            'cotp.type',
            {
                'field': 'tpkt.continuation_data',
                'filter': lambda x: True,
                'select': lambda x: 'continuation',
            },
            {
                'field': 'tpkt',
                'filter': lambda x: True,
                'select': lambda x: 'continuation',
            },
        ],
        'cotp': ['cotp.type'],
    }
    NAMED_TYPES = {
        'cotp.type': {
            'e0': 'CR Connection Request',
            'd0': 'CC Connection Confirm',
            '80': 'DR Disconnect Request',
            'c0': 'DC Disconnect Confirm',
            'f0': 'DT Data',
            '70': 'ED Expedited Data',
            '60': 'AK Data Acknowledgement',
            '40': 'EA Expedited Data Acknowledgement',
            '50': 'RJ Reject',
            '10': 'ER TPDU Error',
        },
        'tpkt.version': {
            '03': 'TPKT v3',
        },
        'tpkt.continuation_data': {
            'continuation': 'Continuation',
        },
        'tpkt': {
            'continuation': 'Continuation',
        },
    }


class COTP(ParsingConstants):
    """
    Connection-Oriented Transport Protocol (COTP, ISO 8073 / ITU-T X.224)
    and Transport Service on top of the TCP (TPKT, RFC 1006).
    """
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_COTP

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = []
    INCLUDE_SUBFIELDS = []
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = [
        'cotp.destref',
        'cotp.segment.count',
        'cotp.reassembled.length',
        'cotp.segment',
        'data.len',
    ]
    IGNORE_WHEN_FLATTENING = [
        'cotp.segments',
    ]
    IGNORE_IN_PROTOCOL_STACK = [
        'cotp.segments',
    ]
    INCOMPLETEFIELDS = [
        'cotp.destref',
        'cotp.segment.count',
        'cotp.reassembled.length',
        'cotp.segment',
        'data.len',
    ]
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = ['tpkt']

    TYPELOOKUP: Dict[str, str] = {
        'tpkt': 'unknown',
        'tpkt.version': 'int',
        'tpkt.reserved': 'pad',
        'tpkt.length': 'int',
        'tpkt.continuation_data': 'bytes',
        'cotp.li': 'int',
        'cotp.type': 'enum',
        'cotp.destref': 'id',
        'cotp.srcref': 'id',
        'cotp.class': 'enum',
        'cotp.opts.extended_formats': 'flags',
        'cotp.opts.no_explicit_flow_control': 'flags',
        'cotp.parameter_code': 'enum',
        'cotp.parameter_length': 'int',
        'cotp.src-tsap': 'chars',
        'cotp.src-tsap-bytes': 'bytes',
        'cotp.dst-tsap': 'chars',
        'cotp.dst-tsap-bytes': 'bytes',
        'cotp.tpdu_size': 'int',
        'cotp.tpdu-number': 'int',
        'cotp.eot': 'flags',
        'cotp.segment.count': 'int',
        'cotp.reassembled.length': 'int',
        'cotp.segment': 'unknown',
        'cotp.segment_data': 'unknown',
        'cotp.segments': 'bytes',
        'data': 'bytes',
        'data.data': 'bytes',
    }

    prehooks = dict()
    posthooks = dict()


class COTP362(COTP):
    COMPATIBLE_TO = Version('3.6.2')


class COTP422(COTP362):
    """
    Compatibility for tshark 4.2.2
    """
    COMPATIBLE_TO = Version('4.2.2')

    PSEUDOFIELDS = [
        'cotp.destref',
        'cotp.segment.count',
        'cotp.reassembled.length',
        'cotp.segment',
        'data.len',
    ]
    INCOMPLETEFIELDS = [
        'cotp.destref',
        'cotp.segment.count',
        'cotp.reassembled.length',
        'cotp.segment',
        'data.len',
    ]
    IGNORE_WHEN_FLATTENING = [
        'cotp.segments',
    ]
    IGNORE_IN_PROTOCOL_STACK = [
        'cotp.segments',
    ]
