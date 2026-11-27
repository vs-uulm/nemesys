"""
SMTP Protocol Parsing Constants.
"""

from typing import Dict
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_SMTP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'smtp': ['smtp.req.command', 'smtp.response.code']
    }
    NAMED_TYPES = {}


class SMTP(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_SMTP

    IGNORE_FIELDS = [
        'smtp.command_line_raw', 'smtp.response_raw',
    ]
    EXCLUDE_SUB_FIELDS = []
    INCLUDE_SUBFIELDS = [
        'smtp.command_line_tree', 'smtp.response_tree',
    ]
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = []

    TYPELOOKUP: Dict[str, str] = {
        'smtp.req.command': 'chars',
        'smtp.req.parameter': 'chars',
        'smtp.response.code': 'chars',
        'smtp.rsp.parameter': 'chars',
    }

    prehooks = {}
    posthooks = {}
    hooks = {}


class SMTP325(SMTP):
    COMPATIBLE_TO = Version('3.2.5')


class SMTP422(SMTP325):
    COMPATIBLE_TO = Version('4.2.2')
