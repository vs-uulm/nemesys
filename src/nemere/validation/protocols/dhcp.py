"""
DHCP / BOOTP Protocol Parsing Constants.
"""

from typing import Dict, List, Tuple
from dataclasses import replace
from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants
from ..dissection import Field, OffsetMap
from .. import DissectionInvalidError


class MTID_DHCP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'bootp': ['bootp.option.dhcp'],
        'dhcp': ['dhcp.option.dhcp'],
    }
    NAMED_TYPES = {
        'bootp.option.dhcp': {
            '01': 'Discover',
            '02': 'Offer',
            '03': 'Request',
            '04': 'Decline',
            '05': 'ACK',
            '07': 'Release',
            '08': 'Inform',
        },
        'dhcp.option.dhcp': {
            '01': 'Discover',
            '02': 'Offer',
            '03': 'Request',
            '04': 'Decline',
            '05': 'ACK',
            '07': 'Release',
            '08': 'Inform',
        },
    }


def _hook_first_byte_bootp(value, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Hook to return the first byte of the given value for bootp option type."""
    return [('bootp.option.type', value[:2])]


def _hook_first_byte_dhcp(value, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Hook to return the first byte of the given value for dhcp option type."""
    return [('dhcp.option.type', value[:2])]


def _hook_dhcp_option_type(field: Field) -> List[Field]:
    """Hook to adjust dhcp.option.type subfields and handle gaps."""
    if len(field.subfields) == 1 and field.subfields[0].name == 'dhcp.option.end' and field.raw == 'ff':
        return field.subfields

    filteredSubfields = [
        subfield for subfield in field.subfields
        if not subfield.name == 'dhcp.option.value'
    ]
    newfields = [replace(field), *filteredSubfields]
    newfields[0].subfields = None
    newfields[0].length = 1
    newfields[0].original_raw = newfields[0].raw
    newfields[0].raw = newfields[0].raw[:2]

    offsetmap = OffsetMap(field, newfields)
    if offsetmap.has_gaps():
        newfields.extend(offsetmap.heal_uncovered_fields())
        newfields.sort(key=lambda newfield: newfield.offset)

    if not field.raw == "".join(newfield.raw for newfield in newfields):
        raise DissectionInvalidError(
            f"The byte values of the corrected field {field.name} do not match the dissected field."
        )

    return newfields


def _hook_dhcp_option_type_460(field: Field) -> List[Field]:
    """
    Hook for tshark >= 4.6.0 to adjust dhcp.option.type subfields, including
    Option 43 vendor suboptions (`dhcp.option.vendor.suboption` introduced in Wireshark 4.6.0).
    """
    if len(field.subfields) == 1 and field.subfields[0].name == 'dhcp.option.end' and field.raw == 'ff':
        return field.subfields

    expandedSubfields: List[Field] = []
    for subfield in field.subfields:
        if subfield.name == 'dhcp.option.value':
            continue
        if subfield.name == 'dhcp.option.vendor.suboption' and subfield.subfields:
            sub_header = replace(subfield)
            sub_header.subfields = None
            expandedSubfields.append(sub_header)
            expandedSubfields.extend(subfield.subfields)
        else:
            expandedSubfields.append(subfield)

    newfields = [replace(field), *expandedSubfields]
    newfields[0].subfields = None
    newfields[0].length = 1
    newfields[0].original_raw = newfields[0].raw
    newfields[0].raw = newfields[0].raw[:2]

    offsetmap = OffsetMap(field, newfields)
    if offsetmap.has_gaps():
        newfields.extend(offsetmap.heal_uncovered_fields())
        newfields.sort(key=lambda newfield: newfield.offset)

    if not field.raw == "".join(newfield.raw for newfield in newfields):
        raise DissectionInvalidError(
            f"The byte values of the corrected field {field.name} do not match the dissected field."
        )

    return newfields


class DHCP(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_DHCP

    IGNORE_FIELDS = [
        'bootp.option.type_raw', 'bootp.option.value_raw', 'bootp.option.end_raw',
    ]
    EXCLUDE_SUB_FIELDS = [
        'bootp.flags_tree', 'bootp.fqdn.flags_tree', 'bootp.secs_tree',
    ]
    INCLUDE_SUBFIELDS = [
        'bootp.option.type_tree',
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
        'bootp.type': 'flags',
        'bootp.hw.type': 'flags',
        'bootp.hw.len': 'int',
        'bootp.hops': 'int',
        'bootp.id': 'id',
        'bootp.secs': 'int_le',
        'bootp.flags': 'flags',
        'bootp.ip.client': 'ipv4',
        'bootp.ip.your': 'ipv4',
        'bootp.ip.server': 'ipv4',
        'bootp.ip.relay': 'ipv4',
        'bootp.hw.mac_addr': 'macaddr',
        'bootp.hw.addr_padding': 'bytes',
        'bootp.server': 'chars',
        'bootp.file': 'chars',
        'bootp.cookie': 'id',
        'bootp.option.padding': 'pad',
        'bootp.option.type': 'enum',
        'bootp.option.length': 'int',
        'bootp.option.dhcp': 'enum',
        'bootp.option.hostname': 'chars',
        'bootp.fqdn.flags': 'flags',
        'bootp.fqdn.rcode1': 'enum',
        'bootp.fqdn.rcode2': 'enum',
        'bootp.fqdn.name': 'chars',
        'bootp.option.vendor_class_id': 'chars',
        'bootp.option.vendor.value': 'bytes',
        'bootp.option.request_list_item': 'enum',
        'bootp.option.broadcast_address': 'ipv4',
        'bootp.option.dhcp_server_id': 'ipv4',
        'bootp.option.ip_address_lease_time': 'int',
        'bootp.option.renewal_time_value': 'int',
        'bootp.option.rebinding_time_value': 'int',
        'bootp.option.subnet_mask': 'ipv4',
        'bootp.option.router': 'ipv4',
        'bootp.option.domain_name_server': 'ipv4',
        'bootp.option.domain_name': 'chars',
        'bootp.option.requested_ip_address': 'ipv4',
        'bootp.option.dhcp_max_message_size': 'int',
        'bootp.client_id.uuid': 'id',
        'bootp.client_id.iaid': 'id',
        'bootp.client_id.duid_type': 'enum',
        'bootp.client_id.enterprise_num': 'id',
        'bootp.client_id': 'bytes',
        'bootp.option.ntp_server': 'ipv4',
        'bootp.option.client_system_architecture': 'enum',
        'bootp.client_network_id_major': 'int',
        'bootp.client_network_id_minor': 'int',
        'bootp.option.dhcp_auto_configuration': 'enum',
        'bootp.option.message': 'chars',
    }

    prehooks = {
        'bootp.option.type_raw': _hook_first_byte_bootp,
    }
    posthooks = {}
    hooks = {}


class DHCP325(DHCP):
    COMPATIBLE_TO = Version('3.2.5')

    IGNORE_FIELDS = [
        'bootp.option.type_raw', 'bootp.option.value_raw', 'bootp.option.end_raw',
        'dhcp.option.type_raw', 'dhcp.option.value_raw', 'dhcp.option.end_raw',
    ]
    EXCLUDE_SUB_FIELDS = [
        'bootp.flags_tree', 'bootp.fqdn.flags_tree', 'bootp.secs_tree',
        'dhcp.flags_tree', 'dhcp.fqdn.flags_tree', 'dhcp.secs_tree',
    ]
    INCLUDE_SUBFIELDS = [
        'bootp.option.type_tree',
        'dhcp.option.type_tree',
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
        **DHCP.TYPELOOKUP,
        'dhcp.type': 'flags',
        'dhcp.hw.type': 'flags',
        'dhcp.hw.len': 'int',
        'dhcp.hops': 'int',
        'dhcp.id': 'id',
        'dhcp.secs': 'int_le',
        'dhcp.flags': 'flags',
        'dhcp.ip.client': 'ipv4',
        'dhcp.ip.your': 'ipv4',
        'dhcp.ip.server': 'ipv4',
        'dhcp.ip.relay': 'ipv4',
        'dhcp.hw.mac_addr': 'macaddr',
        'dhcp.hw.addr_padding': 'bytes',
        'dhcp.server': 'chars',
        'dhcp.file': 'chars',
        'dhcp.cookie': 'id',
        'dhcp.option.padding': 'pad',
        'dhcp.option.type': 'enum',
        'dhcp.option.end': 'enum',
        'dhcp.option.length': 'int',
        'dhcp.option.dhcp': 'enum',
        'dhcp.option.hostname': 'chars',
        'dhcp.fqdn.flags': 'flags',
        'dhcp.fqdn.rcode1': 'enum',
        'dhcp.fqdn.rcode2': 'enum',
        'dhcp.fqdn.name': 'chars',
        'dhcp.option.vendor_class_id': 'chars',
        'dhcp.option.vendor.value': 'bytes',
        'dhcp.option.request_list_item': 'enum',
        'dhcp.option.request_list': 'bytes',
        'dhcp.option.broadcast_address': 'ipv4',
        'dhcp.option.dhcp_server_id': 'ipv4',
        'dhcp.option.ip_address_lease_time': 'int',
        'dhcp.option.renewal_time_value': 'int',
        'dhcp.option.rebinding_time_value': 'int',
        'dhcp.option.subnet_mask': 'ipv4',
        'dhcp.option.router': 'ipv4',
        'dhcp.option.domain_name_server': 'ipv4',
        'dhcp.option.domain_name': 'chars',
        'dhcp.option.requested_ip_address': 'ipv4',
        'dhcp.option.dhcp_max_message_size': 'int',
        'dhcp.client_id.uuid': 'id',
        'dhcp.client_id.iaid': 'id',
        'dhcp.client_id.duid_type': 'enum',
        'dhcp.client_id.enterprise_num': 'id',
        'dhcp.client_id': 'bytes',
        'dhcp.option.ntp_server': 'ipv4',
        'dhcp.option.client_system_architecture': 'enum',
        'dhcp.client_network_id_major': 'int',
        'dhcp.client_network_id_minor': 'int',
        'dhcp.option.dhcp_auto_configuration': 'enum',
        'dhcp.option.message': 'chars',
        'dhcp.option.value': 'bytes',
    }

    prehooks = {
        'bootp.option.type_raw': _hook_first_byte_bootp,
        'dhcp.option.type_raw': _hook_first_byte_dhcp,
    }
    posthooks = {}
    hooks = {
        'dhcp.option.type': _hook_dhcp_option_type,
    }


class DHCP422(DHCP325):
    COMPATIBLE_TO = Version('4.2.2')

    PSEUDOFIELDS = [
        'dhcp.secs_le',
    ]
    INCOMPLETEFIELDS = [
        'dhcp.secs_le',
    ]
    IGNORENONCOVERED = [
        'dhcp.option.type',
    ]


class DHCP460(DHCP422):
    """Compatibility for tshark >= 4.6.0 (Option 43 `dhcp.option.vendor.suboption` introduced in Wireshark 4.6.0)."""
    COMPATIBLE_TO = Version('4.6.0')

    TYPELOOKUP: Dict[str, str] = {
        'dhcp.option.vendor.suboption': 'enum',
        'dhcp.option.suboption_length': 'int',
    }

    hooks = {
        'dhcp.option.type': _hook_dhcp_option_type_460,
    }
