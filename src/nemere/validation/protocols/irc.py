"""
IRC Protocol Parsing Constants.
"""

from typing import Dict, List, Tuple, Union
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_IRC(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'irc': ['irc.request.command', 'irc.response.command', 'irc.response.num_command']
    }
    NAMED_TYPES = {}


def _hook_append_colon(value, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Hook to return a colon as delimiter."""
    return [('delimiter', '3a')]


def _hook_append_colon_space(value, siblings) -> List[Tuple[str, str]]:
    """Hook to return a colon and a space as 2-char delimiter."""
    return [('delimiter', '203a')]


def _hook_irc_empty_trailer(value: str, siblings) -> Union[List[Tuple[str, str]], None]:
    """
    The IRC dissector outputs no "_raw" value if a field is empty.
    Add the delimiter at least.
    """
    if len(value) == 0:
        return [('delimiter', '203a')]
    return None


class IRC(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_IRC

    IGNORE_FIELDS = [
        'irc.response_raw', 'irc.request_raw', 'irc.response.num_command_raw', 'irc.ctcp_raw',
    ]
    EXCLUDE_SUB_FIELDS = []
    INCLUDE_SUBFIELDS = [
        'irc.request_tree', 'irc.response_tree', 'Command parameters', 'irc',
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
        'irc.request.prefix': 'chars',
        'irc.request.command': 'chars',
        'irc.request.trailer': 'chars',
        'irc.response.prefix': 'chars',
        'irc.response.command': 'chars',
        'irc.response.trailer': 'chars',
        'irc.response.num_command': 'chars',
        'irc.response.command_parameter': 'chars',
        'irc.request.command_parameter': 'chars',
    }

    prehooks = {
        'irc.response.prefix_raw': _hook_append_colon,
        'irc.response.trailer_raw': _hook_append_colon_space,
        'irc.response.trailer': _hook_irc_empty_trailer,
        'irc.request.prefix_raw': _hook_append_colon,
        'irc.request.trailer_raw': _hook_append_colon_space,
        'irc.request.trailer': _hook_irc_empty_trailer,
    }
    posthooks = {}
    hooks = {}


class IRC325(IRC):
    COMPATIBLE_TO = Version('3.2.5')


class IRC422(IRC325):
    COMPATIBLE_TO = Version('4.2.2')
