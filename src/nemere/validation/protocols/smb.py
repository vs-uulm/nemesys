"""
SMB / NetBIOS Protocol Parsing Constants.
"""

import re
from typing import Dict, Union, List, Tuple

from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class MTID_SMB(MessageTypeIdentifiers):
    FOR_PROTCOL = {
        'smb'   : [{
            'field': 'smb.cmd',
            'filter': lambda v: v != 'ff',
            'select': lambda w: w
        }, {
            'field': 'smb.flags',
            'filter': lambda v: True,
            'select': lambda w: (int.from_bytes(bytes.fromhex(w), "big") & 128) != 0  # first bit denotes request/response
        }],
        'nbss'  : ['nbss.type', {
            'field': 'smb.cmd',
            'filter': lambda v: v != 'ff',
            'select': lambda w: w
        }, {
            'field': 'smb.flags',
            'filter': lambda v: True,
            'select': lambda w: (int.from_bytes(bytes.fromhex(w), "big") & 128) != 0  # first bit denotes request/response
        }],
        'nbdgm' : ['nbdgm.type'],
    }
    NAMED_TYPES = {
        'nbss.type' : {
            '00': 'SMB'
        },
        'smb.cmd': {
            '04': 'Close (0x04)',
            '24': 'Locking AndX Request (0x24)',
            '2b': 'Echo Request (0x2b)',
            '2e': 'Read AndX (0x2e)',
            '2f': 'Write AndX Response (0x2f)',
            'a0': 'NT Trans (0xa0)',
            'a2': 'NT Create AndX (0xa2)',
            'a4': 'NT Cancel (0xa4)',
            '71': 'Tree Disconnect (0x71)',
            '72': 'Negotiate Protocol (0x72)',
            '73': 'Session Setup AndX (0x73)',
            '74': 'Logoff AndX (0x74)',
            '75': 'Tree Connect AndX (0x75)',
        },
        'smb.flags': {  # first bit == 0 denotes request
            True: 'response',
            False: 'request',
        },
    }


class SMB(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = MTID_SMB

    IGNORE_FIELDS = [
        'smb.max_raw',
        'lanman.server_raw', 'dcerpc.cn_ctx_item_raw', 'dcerpc.cn_bind_abstract_syntax_raw', 'dcerpc.cn_bind_trans_raw',
        'nbdgm.first_raw', 'nbdgm.node_type_raw',
        'smb.security_blob_raw', 'gss-api_raw', 'spnego_raw', 'spnego.negTokenInit_element_raw',
        'spnego.mechTypes_raw', 'ntlmssp_raw', 'ntlmssp.version_raw', 'ntlmssp.challenge.target_name_raw',
        'ntlmssp.challenge.target_info_raw', 'browser.windows_version_raw',
    ]

    EXCLUDE_SUB_FIELDS = [
        'smb.flags_tree', 'smb.flags2_tree', 'smb.sm_tree', 'smb.server_cap_tree',
        'smb.setup.action_tree', 'smb.connect.flags_tree', 'smb.tid_tree', 'smb.connect.support_tree',
        'smb.access_mask_tree', 'smb.transaction.flags_tree', 'browser.server_type_tree', 'smb.dfs.flags_tree',
        'smb.file_attribute_tree', 'smb.search.attribute_tree', 'smb.find_first2.flags_tree', 'smb.create_flags_tree',
        'smb.file_attribute_tree', 'smb.share_access_tree', 'smb.create_options_tree', 'smb.security.flags_tree',
        'smb.fid_tree', 'smb.ipc_state_tree', 'smb.dialect_tree',
        'smb.fs_attr_tree', 'smb.nt.notify.completion_filter_tree',
        'smb2.ioctl.function_tree', 'smb.nt.ioctl.completion_filter_tree', 'smb2.ioctl.function_tree',
        'smb.nt.ioctl.completion_filter_tree', 'smb.lock.type_tree', 'smb.nt_qsd_tree',
    ]

    INCLUDE_SUBFIELDS = [
        'SMB Header', 'Negotiate Protocol Response (0x72)', 'Session Setup AndX Request (0x73)',
        'Session Setup AndX Response (0x73)', 'Tree Connect AndX Request (0x75)', 'Tree Connect AndX Response (0x75)',
        'Maximal Share Access Rights', 'Guest Maximal Share Access Rights',
        'Trans Request (0x25)', 'Trans Response (0x25)', 'Trans2 Request (0x32)', 'Trans2 Response (0x32)',
        'GET_DFS_REFERRAL Parameters', 'GET_DFS_REFERRAL Da', 'Referrals', 'Referral',
        'Logoff AndX Request (0x74)', 'Logoff AndX Response (0x74)',
        'Tree Disconnect Request (0x71)', 'Tree Disconnect Response (0x71)', 'Negotiate Protocol Request (0x72)',
        'Requested Dialects', 'QUERY_PATH_INFO Parameters', 'QUERY_PATH_INFO Data', 'QUERY_FILE_INFO Parameters',
        'QUERY_FILE_INFO Data', 'FIND_FIRST2 Parameters', 'FIND_FIRST2 Data',
        'NT Create AndX Request (0xa2)', 'NT Create AndX Response (0xa2)',
        'Maximal Access Rights', 'Guest Maximal Access Rights',
        'Read AndX Request (0x2e)', 'Read AndX Response (0x2e)', 'QUERY_FS_INFO Parameters', 'QUERY_FS_INFO Data',
        'Close Request (0x04)', 'Close Response (0x04)', 'NT Cancel Request (0xa4)', 'NT Trans Request (0xa0)',
        'NT NOTIFY Setup', 'NT NOTIFY Parameters',
        'NT Trans Response (0xa0)', 'Trans2 Response (0x32)', 'NT IOCTL Setup', 'NT IOCTL Data', 'Range',
        'Write AndX Request (0x2f)', 'Write AndX Response (0x2f)',
        'Locking AndX Request (0x24)', 'Locking AndX Response (0x24)', 'Echo Request (0x2b)', 'Echo Response (0x2b)',
        'Unlocks', 'Unlock', 'Locks', 'Lock', 'SET_FILE_INFO Parameters', 'SET_FILE_INFO Data',
        'NT QUERY SECURITY DESC Parameters', 'NT QUERY SECURITY DESC Data', 'NT Security Descriptor',
        'NT User (DACL) ACL',
    ]
    INCLUDE_SUBFIELDS_RE = [re.compile(pattern) for pattern in [
        'NT ACE: .*'
    ]]
    RECORD_STRUCTURE = ['Unlocks', 'Locks']

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = ['nbss']

    TYPELOOKUP: Dict[str, str] = dict()
    TYPELOOKUP['browser.server_type'] = 'int_le'

    TYPELOOKUP['lanman.available_count'] = 'int_le'
    TYPELOOKUP['lanman.convert'] = 'int_le'
    TYPELOOKUP['lanman.entry_count'] = 'int_le'
    TYPELOOKUP['lanman.server.comment'] = 'chars'
    TYPELOOKUP['lanman.server.major'] = 'int'
    TYPELOOKUP['lanman.server.minor'] = 'int'
    TYPELOOKUP['lanman.server.name'] = 'chars'
    TYPELOOKUP['lanman.status'] = 'int_le'

    TYPELOOKUP['nbdgm.destination_name'] = 'chars'
    TYPELOOKUP['nbdgm.dgram_id'] = 'id'
    TYPELOOKUP['nbdgm.dgram_len'] = 'len'
    TYPELOOKUP['nbdgm.flags'] = 'flags'
    TYPELOOKUP['nbdgm.pkt_offset'] = 'int'
    TYPELOOKUP['nbdgm.source_name'] = 'chars'
    TYPELOOKUP['nbdgm.src.ip'] = 'addr'
    TYPELOOKUP['nbdgm.src.port'] = 'addr'
    TYPELOOKUP['nbdgm.type'] = 'enum'


class SMB325(SMB):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = MTID_SMB

    IGNORE_FIELDS = []
    EXCLUDE_SUB_FIELDS = []
    INCLUDE_SUBFIELDS = [
        'SMB Header', 'Negotiate Protocol Response (0x72)', 'Session Setup AndX Request (0x73)',
        'Session Setup AndX Response (0x73)', 'Tree Connect AndX Request (0x75)', 'Tree Connect AndX Response (0x75)',
        'Maximal Share Access Rights', 'Guest Maximal Share Access Rights',
        'Trans Request (0x25)', 'Trans Response (0x25)', 'Trans2 Request (0x32)', 'Trans2 Response (0x32)',
        'GET_DFS_REFERRAL Parameters', 'GET_DFS_REFERRAL Da', 'Referrals', 'Referral',
        'Logoff AndX Request (0x74)', 'Logoff AndX Response (0x74)',
        'Tree Disconnect Request (0x71)', 'Tree Disconnect Response (0x71)', 'Negotiate Protocol Request (0x72)',
        'Requested Dialects', 'QUERY_PATH_INFO Parameters', 'QUERY_PATH_INFO Data', 'QUERY_FILE_INFO Parameters',
        'QUERY_FILE_INFO Data', 'FIND_FIRST2 Parameters', 'FIND_FIRST2 Data',
        'NT Create AndX Request (0xa2)', 'NT Create AndX Response (0xa2)',
        'Maximal Access Rights', 'Guest Maximal Access Rights',
        'Read AndX Request (0x2e)', 'Read AndX Response (0x2e)', 'QUERY_FS_INFO Parameters', 'QUERY_FS_INFO Data',
        'Close Request (0x04)', 'Close Response (0x04)', 'NT Cancel Request (0xa4)', 'NT Trans Request (0xa0)',
        'NT NOTIFY Setup', 'NT NOTIFY Parameters',
        'NT Trans Response (0xa0)', 'Trans2 Response (0x32)', 'NT IOCTL Setup', 'NT IOCTL Data', 'Range',
        'Write AndX Request (0x2f)', 'Write AndX Response (0x2f)',
        'Locking AndX Request (0x24)', 'Locking AndX Response (0x24)', 'Echo Request (0x2b)', 'Echo Response (0x2b)',
        'Unlocks', 'Unlock', 'Locks', 'Lock', 'SET_FILE_INFO Parameters', 'SET_FILE_INFO Data',
        'NT QUERY SECURITY DESC Parameters', 'NT QUERY SECURITY DESC Data', 'NT Security Descriptor',
        'NT User (DACL) ACL',
    ]
    INCLUDE_SUBFIELDS_RE = [re.compile(pattern) for pattern in [
        'NT ACE: .*'
    ]]
    RECORD_STRUCTURE = []

    PSEUDOFIELDS = []
    IGNORE_WHEN_FLATTENING = []
    IGNORE_IN_PROTOCOL_STACK = []
    INCOMPLETEFIELDS = []
    KNOWNNONCOVERED = []
    IGNORENONCOVERED = []
    FLATTEN_SUBFIELDS_WITH_GAPS = ['nbss']

    # mapping of field names to general value types.
    TYPELOOKUP: Dict[str, str] = dict()

    # see https://www.wireshark.org/docs/dfref/s/smb.html

    # smb has mostly little endian numbers
    TYPELOOKUP['browser.server_type'] = 'int_le'

    TYPELOOKUP['lanman.available_count'] = 'int_le'
    TYPELOOKUP['lanman.convert'] = 'int_le'
    TYPELOOKUP['lanman.entry_count'] = 'int_le'
    TYPELOOKUP['lanman.server.comment'] = 'chars'
    TYPELOOKUP['lanman.server.major'] = 'int'
    TYPELOOKUP['lanman.server.minor'] = 'int'
    TYPELOOKUP['lanman.server.name'] = 'chars'
    TYPELOOKUP['lanman.status'] = 'int_le'

    TYPELOOKUP['nbdgm.destination_name'] = 'chars'
    TYPELOOKUP['nbdgm.dgram_id'] = 'id'
    TYPELOOKUP['nbdgm.dgram_len'] = 'len'
    TYPELOOKUP['nbdgm.flags'] = 'flags'
    TYPELOOKUP['nbdgm.pkt_offset'] = 'int'
    TYPELOOKUP['nbdgm.source_name'] = 'chars'
    TYPELOOKUP['nbdgm.src.ip'] = 'addr'
    TYPELOOKUP['nbdgm.src.port'] = 'addr'
    TYPELOOKUP['nbdgm.type'] = 'enum'

    TYPELOOKUP['nbss.continuation_data'] = 'bytes'
    TYPELOOKUP['nbss.flags'] = 'flags'
    TYPELOOKUP['nbss.length'] = 'int'
    TYPELOOKUP['nbss.type'] = 'id'

    TYPELOOKUP['nt.access_mask'] = 'flags'
    TYPELOOKUP['nt.ace.flags'] = 'flags'
    TYPELOOKUP['nt.ace.size'] = 'int_le'
    TYPELOOKUP['nt.ace.type'] = 'enum'
    TYPELOOKUP['nt.acl.num_aces'] = 'int_le'
    TYPELOOKUP['nt.acl.revision'] = 'int_le'
    TYPELOOKUP['nt.acl.size'] = 'int_le'
    TYPELOOKUP['nt.offset_to_dacl'] = 'int_le'
    TYPELOOKUP['nt.offset_to_group_sid'] = 'id'
    TYPELOOKUP['nt.offset_to_owner_sid'] = 'id'
    TYPELOOKUP['nt.offset_to_sacl'] = 'int_le'
    TYPELOOKUP['nt.sec_desc.revision'] = 'int_le'
    TYPELOOKUP['nt.sec_desc.type'] = 'enum'
    TYPELOOKUP['nt.sid'] = 'id'

    TYPELOOKUP['pad'] = 'pad'

    TYPELOOKUP['smb.access.check_if_office'] = 'int'
    TYPELOOKUP['smb.access.generic_all'] = 'int'
    TYPELOOKUP['smb.access.generic_execute'] = 'int'
    TYPELOOKUP['smb.access.generic_read'] = 'int'
    TYPELOOKUP['smb.access.generic_write'] = 'int'
    TYPELOOKUP['smb.access.maximum_allowed'] = 'int'
    TYPELOOKUP['smb.access.open_for_backup_intent'] = 'int'
    TYPELOOKUP['smb.access.system_security'] = 'int'
    TYPELOOKUP['smb.access_mask'] = 'flags'
    TYPELOOKUP['smb.account'] = 'chars'
    TYPELOOKUP['smb.account_dom'] = 'chars'
    TYPELOOKUP['smb.action'] = 'int_le'
    TYPELOOKUP['smb.alloc_size64'] = 'int_le'
    TYPELOOKUP['smb.bcount'] = 'int_le'
    TYPELOOKUP['smb.byte_count'] = 'int_le'
    TYPELOOKUP['smb.capabilities'] = 'flags'
    TYPELOOKUP['smb.close.last_write'] = 'int_le'
    TYPELOOKUP['smb.cmd'] = 'int'
    TYPELOOKUP['smb.create.action'] = 'int_le'
    TYPELOOKUP['smb.create.disposition'] = 'int_le'
    TYPELOOKUP['smb.create.extattributes'] = 'flags'
    TYPELOOKUP['smb.create.impersonation_level'] = 'int_le'
    TYPELOOKUP['smb.create.options'] = 'flags'
    TYPELOOKUP['smb.create_options'] = 'flags'
    TYPELOOKUP['smb.create.options.backup_intent'] = 'int'
    TYPELOOKUP['smb.create.options.complete_if_oplocked'] = 'int'
    TYPELOOKUP['smb.create.options.delete_on_close'] = 'int'
    TYPELOOKUP['smb.create.options.directory'] = 'int'
    TYPELOOKUP['smb.create.options.no_ea_knowledge'] = 'int'
    TYPELOOKUP['smb.create.options.non_directory'] = 'int'
    TYPELOOKUP['smb.create.options.open_by_fileid'] = 'int'
    TYPELOOKUP['smb.create.options.open_for_free_space_query'] = 'int'
    TYPELOOKUP['smb.create.options.open_reparse_point'] = 'int'
    TYPELOOKUP['smb.create.options.random_access'] = 'int'
    TYPELOOKUP['smb.create.options.reserve_opfilter'] = 'int'
    TYPELOOKUP['smb.create.options.sequential_only'] = 'int'
    TYPELOOKUP['smb.create.options.sync_io_alert'] = 'int'
    TYPELOOKUP['smb.create.options.sync_io_nonalert'] = 'int'
    TYPELOOKUP['smb.create.options.write_through'] = 'int'
    TYPELOOKUP['smb.create.security_flags'] = 'flags'
    TYPELOOKUP['smb.create_flags'] = 'flags'

    TYPELOOKUP['smb.access.time'] = 'timestamp_le'
    TYPELOOKUP['smb.actual_free_alloc_units'] = 'int_le'
    TYPELOOKUP['smb.andxoffset'] = 'int_le'
    TYPELOOKUP['smb.ansi_password'] = 'bytes'
    TYPELOOKUP['smb.ansi_pwlen'] = 'int_le'
    TYPELOOKUP['smb.bcc'] = 'int_le'
    TYPELOOKUP['smb.buffer_format'] = 'int_le'
    TYPELOOKUP['smb.caller_free_alloc_units'] = 'int_le'
    TYPELOOKUP['smb.challenge'] = 'crypto'
    TYPELOOKUP['smb.challenge_length'] = 'int'
    TYPELOOKUP['smb.change.time'] = 'timestamp_le'
    TYPELOOKUP['smb.connect.flags'] = 'flags'
    TYPELOOKUP['smb.connect.support'] = 'int_le'
    TYPELOOKUP['smb.count_high'] = 'int_le'
    TYPELOOKUP['smb.count_low'] = 'int_le'
    TYPELOOKUP['smb.create.file_id_64b'] = 'chars'
    TYPELOOKUP['smb.create.time'] = 'timestamp_le'
    TYPELOOKUP['smb.data_disp'] = 'int_le'
    TYPELOOKUP['smb.data_len_high'] = 'int_le'
    TYPELOOKUP['smb.data_len_low'] = 'int_le'
    TYPELOOKUP['smb.data_offset'] = 'int_le'
    TYPELOOKUP['smb.dc'] = 'int_le'
    TYPELOOKUP['smb.dcm'] = 'flags'
    TYPELOOKUP['smb.dialect'] = 'chars'
    TYPELOOKUP['smb.dialect.index'] = 'int_le'
    TYPELOOKUP['smb.dialect.name'] = 'chars'
    TYPELOOKUP['smb.ea.error_offset'] = 'int'
    TYPELOOKUP['smb.echo.count'] = 'int_le'
    TYPELOOKUP['smb.echo.data'] = 'bytes'
    TYPELOOKUP['smb.echo.seq_num'] = 'int_le'
    TYPELOOKUP['smb.end_of_file'] = 'bytes'
    TYPELOOKUP['smb.error_class'] = 'int'
    TYPELOOKUP['smb.error_code'] = 'int_le'
    TYPELOOKUP['smb.extra_byte_parameters'] = 'chars'
    TYPELOOKUP['smb.ff2_loi'] = 'int'
    TYPELOOKUP['smb.fid'] = 'id'
    TYPELOOKUP['smb.file'] = 'chars'
    TYPELOOKUP['smb.file_attribute'] = 'flags'
    TYPELOOKUP['smb.file_data'] = 'bytes'
    TYPELOOKUP['smb.file_name_len'] = 'int_le'
    TYPELOOKUP['smb.file_type'] = 'int_le'
    TYPELOOKUP['smb.find_first2.flags'] = 'flags'
    TYPELOOKUP['smb.flags'] = 'flags'
    TYPELOOKUP['smb.flags2'] = 'flags'
    TYPELOOKUP['smb.fs_attr'] = 'int'
    TYPELOOKUP['smb.fs_bytes_per_sector'] = 'int_le'
    TYPELOOKUP['smb.fs_max_name_len'] = 'int_le'
    TYPELOOKUP['smb.fs_name'] = 'chars'
    TYPELOOKUP['smb.fs_name.len'] = 'int_le'
    TYPELOOKUP['smb.fs_sector_per_unit'] = 'int_le'
    TYPELOOKUP['smb.impersonation.level'] = 'int_le'
    TYPELOOKUP['smb.index_number'] = 'int_le'
    TYPELOOKUP['smb.ipc_state'] = 'flags'
    TYPELOOKUP['smb.is_directory'] = 'flags'
    TYPELOOKUP['smb.last_write.time'] = 'timestamp_le'
    TYPELOOKUP['smb.lock.length'] = 'int_le'
    TYPELOOKUP['smb.lock.offset'] = 'int_le'
    TYPELOOKUP['smb.lock.type'] = 'flags'
    TYPELOOKUP['smb.locking.num_locks'] = 'int_le'
    TYPELOOKUP['smb.locking.num_unlocks'] = 'int_le'
    TYPELOOKUP['smb.locking.oplock.level'] = 'int'
    TYPELOOKUP['smb.max_buf'] = 'int'
    TYPELOOKUP['smb.max_bufsize'] = 'int_le'
    TYPELOOKUP['smb.max_mpx_count'] = 'int_le'
    TYPELOOKUP['smb.max_raw'] = 'int_le'
    TYPELOOKUP['smb.max_referral_level'] = 'int_le'
    TYPELOOKUP['smb.max_vcs'] = 'int_le'
    TYPELOOKUP['smb.maxcount_high'] = 'int_le'
    TYPELOOKUP['smb.maxcount_low'] = 'int_le'
    TYPELOOKUP['smb.mdc'] = 'int_le'
    TYPELOOKUP['smb.mid'] = 'id'
    TYPELOOKUP['smb.mincount'] = 'int_le'
    TYPELOOKUP['smb.mpc'] = 'int_le'
    TYPELOOKUP['smb.msc'] = 'int'
    TYPELOOKUP['smb.native_fs'] = 'chars'
    TYPELOOKUP['smb.native_lanman'] = 'chars'
    TYPELOOKUP['smb.native_os'] = 'chars'
    TYPELOOKUP['smb.nt.function'] = 'int_le'
    TYPELOOKUP['smb.nt.ioctl.completion_filter'] = 'flags'
    TYPELOOKUP['smb.nt.ioctl.isfsctl'] = 'enum'
    TYPELOOKUP['smb.nt.notify.completion_filter'] = 'flags'
    TYPELOOKUP['smb.nt.notify.watch_tree'] = 'int'
    TYPELOOKUP['smb.nt_qsd'] = 'int_le'
    TYPELOOKUP['smb.nt_status'] = 'int'
    TYPELOOKUP['smb.nt_transaction_setup'] = 'bytes'
    TYPELOOKUP['smb.offset'] = 'int'
    TYPELOOKUP['smb.offset_high'] = 'int_le'
    TYPELOOKUP['smb.oplock.level'] = 'int'
    TYPELOOKUP['smb.padding'] = 'pad'
    TYPELOOKUP['smb.password'] = 'bytes'
    TYPELOOKUP['smb.path'] = 'chars'
    TYPELOOKUP['smb.pc'] = 'int_le'
    TYPELOOKUP['smb.pd'] = 'int_le'
    TYPELOOKUP['smb.pid'] = 'id'
    TYPELOOKUP['smb.pid.high'] = 'id'
    TYPELOOKUP['smb.po'] = 'int_le'
    TYPELOOKUP['smb.primary_domain'] = 'chars'
    TYPELOOKUP['smb.pwlen'] = 'int_le'
    TYPELOOKUP['smb.qfsi_loi'] = 'int_le'
    TYPELOOKUP['smb.qpi_loi'] = 'int_le'
    TYPELOOKUP['smb.remaining'] = 'int_le'
    TYPELOOKUP['smb.reserved'] = 'int'
    TYPELOOKUP['smb.rfid'] = 'id'
    TYPELOOKUP['smb.sc'] = 'int'
    TYPELOOKUP['smb.search.attribute'] = 'flags'
    TYPELOOKUP['smb.search_count'] = 'int_le'
    TYPELOOKUP['smb.search_pattern'] = 'chars'
    TYPELOOKUP['smb.sec_desc_len'] = 'int_le'
    TYPELOOKUP['smb.security.flags'] = 'flags'
    TYPELOOKUP['smb.security_blob'] = 'bytes'
    TYPELOOKUP['smb.security_blob_len'] = 'int_le'
    TYPELOOKUP['smb.server'] = 'chars'
    TYPELOOKUP['smb.server_cap'] = 'flags'
    TYPELOOKUP['smb.server_component'] = 'addr'
    TYPELOOKUP['smb.server_guid'] = 'id'
    TYPELOOKUP['smb.server_timezone'] = 'id'
    TYPELOOKUP['smb.service'] = 'chars'
    TYPELOOKUP['smb.session_key'] = 'bytes'
    TYPELOOKUP['smb.setup.action'] = 'flags'
    TYPELOOKUP['smb.share_access'] = 'flags'
    TYPELOOKUP['smb.signature'] = 'crypto'
    TYPELOOKUP['smb.sm'] = 'id'
    TYPELOOKUP['smb.storage_type'] = 'int'
    TYPELOOKUP['smb.system.time'] = 'timestamp_le'
    TYPELOOKUP['smb.tdc'] = 'int_le'
    TYPELOOKUP['smb.tid'] = 'id'
    TYPELOOKUP['smb.timeout'] = 'int_le'
    TYPELOOKUP['smb.tpc'] = 'int_le'
    TYPELOOKUP['smb.trans2.cmd'] = 'id'
    TYPELOOKUP['smb.trans_data'] = 'bytes'
    TYPELOOKUP['smb.trans_data.parameters'] = 'bytes'
    TYPELOOKUP['smb.trans_name'] = 'chars'
    TYPELOOKUP['smb.transaction.flags'] = 'flags'
    TYPELOOKUP['smb.uid'] = 'id'
    TYPELOOKUP['smb.unicode_password'] = 'bytes'
    TYPELOOKUP['smb.unicode_pwlen'] = 'int_le'
    TYPELOOKUP['smb.unknown_data'] = 'unknown'
    TYPELOOKUP['smb.vc'] = 'id'
    TYPELOOKUP['smb.volume.label.len'] = 'int'
    TYPELOOKUP['smb.volume.serial'] = 'bytes'
    TYPELOOKUP['smb.volume_guid'] = 'chars'
    TYPELOOKUP['smb.wct'] = 'int'
    TYPELOOKUP['smb.file_size'] = 'int_le'
    TYPELOOKUP['smb.access.granted'] = 'flags'
    TYPELOOKUP['smb.open.action'] = 'enum'
    TYPELOOKUP['smb.server_fid'] = 'id'
    TYPELOOKUP['smb.open.flags'] = 'flags'
    TYPELOOKUP['smb.access.desired'] = 'flags'
    TYPELOOKUP['smb.open.function'] = 'flags'
    TYPELOOKUP['smb.alloc_size'] = 'int_le'
    TYPELOOKUP['smb.search_id'] = 'id'
    TYPELOOKUP['smb.end_of_search'] = 'flags'
    TYPELOOKUP['smb.last_name_offset'] = 'int_le'
    TYPELOOKUP['smb.next_entry_offset'] = 'int_le'
    TYPELOOKUP['smb.file_index'] = 'int_le'
    TYPELOOKUP['smb.ea.list_length'] = 'len'
    TYPELOOKUP['smb.short_file_name_len'] = 'len'
    TYPELOOKUP['smb.short_file'] = 'chars'
    TYPELOOKUP['smb.link_count'] = 'int_le'
    TYPELOOKUP['smb.delete_pending'] = 'flags'
    TYPELOOKUP['smb.dir_name'] = 'chars'
    TYPELOOKUP['smb.create.smb.date'] = 'timestamp_le'
    TYPELOOKUP['smb.create.smb.time'] = 'timestamp_le'
    TYPELOOKUP['smb.access.smb.date'] = 'timestamp_le'
    TYPELOOKUP['smb.access.smb.time'] = 'timestamp_le'
    TYPELOOKUP['smb.last_write.smb.date'] = 'timestamp_le'
    TYPELOOKUP['smb.last_write.smb.time'] = 'timestamp_le'
    TYPELOOKUP['smb.data_size'] = 'int_le'
    TYPELOOKUP['smb.maxcount'] = 'int_le'
    TYPELOOKUP['smb.resume.key_len'] = 'len'
    TYPELOOKUP['smb.count'] = 'int_le'
    TYPELOOKUP['smb.data_len'] = 'len'
    TYPELOOKUP['smb.resume.server.cookie'] = 'bytes'
    TYPELOOKUP['smb.resume.client.cookie'] = 'bytes'
    TYPELOOKUP['smb.resume.find_id'] = 'id'
    TYPELOOKUP['smb.spi_loi'] = 'enum'
    TYPELOOKUP['smb.ea.flags'] = 'flags'
    TYPELOOKUP['smb.ea.name_length'] = 'len'
    TYPELOOKUP['smb.ea.data_length'] = 'len'
    TYPELOOKUP['smb.ea.name'] = 'chars'
    TYPELOOKUP['smb.ea.data'] = 'bytes'
    TYPELOOKUP['smb.replace'] = 'flags'
    TYPELOOKUP['smb.root_dir_handle'] = 'id'
    TYPELOOKUP['smb.target_name_len'] = 'len'
    TYPELOOKUP['smb.target_name'] = 'chars'
    TYPELOOKUP['smb.write.mode'] = 'flags'
    TYPELOOKUP['smb.marked_for_deletion'] = 'flags'
    TYPELOOKUP['smb.mode'] = 'flags'
    TYPELOOKUP['smb.position'] = 'int_le'
    TYPELOOKUP['smb.disposition.delete_on_close'] = 'flags'
    TYPELOOKUP['smb.attribute'] = 'flags'
    TYPELOOKUP['smb.reparse_tag'] = 'enum'
    TYPELOOKUP['smb.compressed.file_size'] = 'int_le'
    TYPELOOKUP['smb.compressed.format'] = 'enum'
    TYPELOOKUP['smb.compressed.unit_shift'] = 'int_le'
    TYPELOOKUP['smb.compressed.chunk_shift'] = 'int_le'
    TYPELOOKUP['smb.compressed.cluster_shift'] = 'int_le'
    TYPELOOKUP['smb.stream_name_len'] = 'len'
    TYPELOOKUP['smb.stream_size'] = 'int_le'
    TYPELOOKUP['smb.stream_name'] = 'chars'
    TYPELOOKUP['smb.alignment'] = 'pad'
    TYPELOOKUP['smb.quota.soft.default'] = 'int_le'
    TYPELOOKUP['smb.quota.hard.default'] = 'int_le'
    TYPELOOKUP['smb.quota.flags'] = 'flags'
    TYPELOOKUP['smb.device.type'] = 'enum'
    TYPELOOKUP['smb.device'] = 'flags'
    TYPELOOKUP['smb.free_alloc_units'] = 'int_le'
    TYPELOOKUP['smb.units'] = 'int_le'
    TYPELOOKUP['smb.bpu'] = 'int_le'
    TYPELOOKUP['smb.blocksize'] = 'int_le'
    TYPELOOKUP['smb.free_units'] = 'int_le'
    TYPELOOKUP['smb.fs_id'] = 'id'
    TYPELOOKUP['smb.fs_units'] = 'int_le'
    TYPELOOKUP['smb.avail.units'] = 'int_le'
    TYPELOOKUP['smb.volume.label'] = 'chars'
    TYPELOOKUP['smb.resume'] = 'flags'
    TYPELOOKUP['smb.create.file_id'] = 'id'
    TYPELOOKUP['smb.nt.notify.action'] = 'enum'
    TYPELOOKUP['smb.response_type'] = 'enum'
    TYPELOOKUP['smb.sd.length'] = 'len'
    TYPELOOKUP['smb.word_parameters'] = 'bytes'
    TYPELOOKUP['smb.search_count_max'] = 'int_le'

    TYPELOOKUP['smb2.aid'] = 'id'
    TYPELOOKUP['smb2.allocation_size'] = 'int_le'
    TYPELOOKUP['smb2.boot_time'] = 'timestamp_le'
    TYPELOOKUP['smb2.buffer_code'] = 'int_le'
    TYPELOOKUP['smb2.capabilities'] = 'flags'
    TYPELOOKUP['smb2.chain_offset'] = 'int_le'
    TYPELOOKUP['smb2.channel'] = 'enum'
    TYPELOOKUP['smb2.channel_info_length'] = 'len'
    TYPELOOKUP['smb2.channel_info_offset'] = 'int_le'
    TYPELOOKUP['smb2.channel_sequence'] = 'int_le'
    TYPELOOKUP['smb2.class'] = 'enum'
    TYPELOOKUP['smb2.close.flags'] = 'flags'
    TYPELOOKUP['smb2.cmd'] = 'enum'
    TYPELOOKUP['smb2.create.action'] = 'enum'
    TYPELOOKUP['smb2.create.disposition'] = 'enum'
    TYPELOOKUP['smb2.create.extrainfo'] = 'bytes'
    TYPELOOKUP['smb2.create.oplock'] = 'enum'
    TYPELOOKUP['smb2.create.rep_flags'] = 'flags'
    TYPELOOKUP['smb2.create.time'] = 'timestamp_le'
    TYPELOOKUP['smb2.create_flags'] = 'flags'
    TYPELOOKUP['smb2.credit.charge'] = 'int_le'
    TYPELOOKUP['smb2.credits.granted'] = 'int_le'
    TYPELOOKUP['smb2.credits.requested'] = 'int_le'
    TYPELOOKUP['smb2.current_time'] = 'timestamp_le'
    TYPELOOKUP['smb2.data_offset'] = 'int_le'
    TYPELOOKUP['smb2.dialect'] = 'enum'
    TYPELOOKUP['smb2.eof'] = 'int_le'
    TYPELOOKUP['smb2.error.byte_count'] = 'len'
    TYPELOOKUP['smb2.error.context_count'] = 'int_le'
    TYPELOOKUP['smb2.error.data'] = 'bytes'
    TYPELOOKUP['smb2.error.reserved'] = 'pad'
    TYPELOOKUP['smb2.fid'] = 'id'
    TYPELOOKUP['smb2.file_attribute'] = 'flags'
    TYPELOOKUP['smb2.file_index'] = 'int_le'
    TYPELOOKUP['smb2.file_info.infolevel'] = 'enum'
    TYPELOOKUP['smb2.file_offset'] = 'int_le'
    TYPELOOKUP['smb2.file_standard_info'] = 'bytes'
    TYPELOOKUP['smb2.filename'] = 'chars'
    TYPELOOKUP['smb2.find.flags'] = 'flags'
    TYPELOOKUP['smb2.find.info_blob'] = 'bytes'
    TYPELOOKUP['smb2.find.infolevel'] = 'enum'
    TYPELOOKUP['smb2.find.pattern'] = 'chars'
    TYPELOOKUP['smb2.flags'] = 'flags'
    TYPELOOKUP['smb2.fs_info.infolevel'] = 'enum'
    TYPELOOKUP['smb2.getinfo_flags'] = 'flags'
    TYPELOOKUP['smb2.getinfo_input_offset'] = 'int_le'
    TYPELOOKUP['smb2.getinfo_input_size'] = 'len'
    TYPELOOKUP['smb2.getsetinfo_additional'] = 'flags'
    TYPELOOKUP['smb2.header_len'] = 'len'
    TYPELOOKUP['smb2.impersonation.level'] = 'enum'
    TYPELOOKUP['smb2.ioctl.enumerate_snapshots.array_size'] = 'int_le'
    TYPELOOKUP['smb2.ioctl.shadow_copy.count'] = 'int_le'
    TYPELOOKUP['smb2.ioctl.shadow_copy.num_labels'] = 'int_le'
    TYPELOOKUP['smb2.ioctl.shadow_copy.num_volumes'] = 'int_le'
    TYPELOOKUP['smb2.ioctl.flags'] = 'flags'
    TYPELOOKUP['smb2.ioctl.function'] = 'enum'
    TYPELOOKUP['smb2.ioctl.in'] = 'bytes'
    TYPELOOKUP['smb2.ioctl.out'] = 'bytes'
    TYPELOOKUP['smb2.last_access.time'] = 'timestamp_le'
    TYPELOOKUP['smb2.last_change.time'] = 'timestamp_le'
    TYPELOOKUP['smb2.last_write.time'] = 'timestamp_le'
    TYPELOOKUP['smb2.max_ioctl_in_size'] = 'int_le'
    TYPELOOKUP['smb2.max_ioctl_out_size'] = 'int_le'
    TYPELOOKUP['smb2.max_read_size'] = 'int_le'
    TYPELOOKUP['smb2.max_response_size'] = 'int_le'
    TYPELOOKUP['smb2.max_trans_size'] = 'int_le'
    TYPELOOKUP['smb2.max_write_size'] = 'int_le'
    TYPELOOKUP['smb2.min_count'] = 'int_le'
    TYPELOOKUP['smb2.msg_id'] = 'id'
    TYPELOOKUP['smb2.negotiate_context.count'] = 'int_le'
    TYPELOOKUP['smb2.notify.flags'] = 'flags'
    TYPELOOKUP['smb2.nt_status'] = 'enum'
    TYPELOOKUP['smb2.olb.length'] = 'len'
    TYPELOOKUP['smb2.olb.offset'] = 'int_le'
    TYPELOOKUP['smb2.output_buffer_len'] = 'len'
    TYPELOOKUP['smb2.pid'] = 'id'
    TYPELOOKUP['smb2.protocol_id'] = 'bytes'
    TYPELOOKUP['smb2.read_flags'] = 'flags'
    TYPELOOKUP['smb2.read_length'] = 'len'
    TYPELOOKUP['smb2.read_padding'] = 'pad'
    TYPELOOKUP['smb2.read_remaining'] = 'int_le'
    TYPELOOKUP['smb2.remaining_bytes'] = 'int_le'
    TYPELOOKUP['smb2.reserved'] = 'pad'
    TYPELOOKUP['smb2.sec_mode'] = 'flags'
    TYPELOOKUP['smb2.security_blob'] = 'bytes'
    TYPELOOKUP['smb2.server_guid'] = 'id'
    TYPELOOKUP['smb2.sesid'] = 'id'
    TYPELOOKUP['smb2.session_flags'] = 'flags'
    TYPELOOKUP['smb2.share_caps'] = 'flags'
    TYPELOOKUP['smb2.share_flags'] = 'flags'
    TYPELOOKUP['smb2.share_type'] = 'enum'
    TYPELOOKUP['smb2.signature'] = 'crypto'
    TYPELOOKUP['smb2.tc.flags'] = 'flags'
    TYPELOOKUP['smb2.tid'] = 'id'
    TYPELOOKUP['smb2.tree'] = 'chars'
    TYPELOOKUP['smb2.unknown'] = 'bytes'
    TYPELOOKUP['smb2.write.count'] = 'int_le'
    TYPELOOKUP['smb2.write.flags'] = 'flags'
    TYPELOOKUP['smb2.write.remaining'] = 'int_le'
    TYPELOOKUP['smb2.write_length'] = 'len'
    TYPELOOKUP['smb2.fsctl.range_offset'] = 'int_le'
    TYPELOOKUP['smb2.fsctl.range_length'] = 'len'

    TYPELOOKUP['smb2.ioctl.enumerate_snapshots.num_snapshots'] = 'int'  # has value: 00000000
    TYPELOOKUP['smb2.ioctl.enumerate_snapshots.num_snapshots_returned'] = 'int'  # has value: 00000000

    # noinspection PyUnusedLocal
    @staticmethod
    def _hook_gssapi(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return the value of "Unknown Transaction2 Parameters". See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('gss-api', value[:8]),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hook_append_net_server_enum2(value, siblings) -> None:
        """
        Hook to fail on LANMAN's Function Code: NetServerEnum2 (104).

        See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        if value == '104':  # Function Code: NetServerEnum2 (104)
            raise NotImplementedError("LANMAN protocol's NetServerEnum2 not supported due to unparsed field at the end "
                                      "of each Server entry in the tshark dissector.")
        return None

    # noinspection PyUnusedLocal
    @staticmethod
    def _hook_append_unknown_trans_params(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return the value of "Unknown Transaction2 Parameters". See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('unknownTrans2params', value),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hook_append_unknown_trans_data(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return the value of "Unknown Transaction2 Parameters". See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('unknownTrans2data', value),]

    @staticmethod
    def _hook_append_unknown_trans_req_bytes(value, siblings) -> Union[List[Tuple[str, str]], None]:
        """
        Hook to return the value of "Unknown Transaction2 Parameters". See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        if value == '00' and siblings[-1] == ('smb.sc', '03'):
            return [('unknownTransReqBytes', '010001000200'),]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hook_ntioctl_data_trail(value: list, siblings: List[Tuple[str, str]]) -> Union[List[Tuple[str, str]], None]:
        """
        Hook to append the trail of 'NT IOCTL Data' that is omitted in the dissector.
        Return the constant value 50006900. (This is not generic: the value is non-static!)

        unused, see DirectParsedMessage#_reassemblePostProcessing()

        :param value: hex value of the field we are working on
        :param siblings: subfields that we know of by now
        :return: tuple of field name and value to add as new field
        """
        import logging

        if value[0][0] == 'smb2.ioctl.enumerate_snapshots.num_snapshots_raw':
            return [('smb.unknown_data', '50006900'), ]
        else:
            logging.getLogger(__name__).debug("NT IOCTL Data value: " + repr(value))
        return None

    # noinspection PyUnresolvedReferences
    prehooks = {
        'gss-api_raw': _hook_gssapi.__func__,
        'ntlmssp.version.ntlm_current_revision_raw': ParsingConstants._hook_append_three_zeros,
    }

    # noinspection PyUnresolvedReferences
    posthooks = {
        'lanman.function_code': _hook_append_net_server_enum2.__func__,
        'smb.dfs.referral.version': ParsingConstants._hook_raise_not_impl,
        'dcerpc.cn_num_ctx_items': ParsingConstants._hook_append_three_zeros,
        'Unknown Transaction2 Parameters': _hook_append_unknown_trans_params.__func__,
        'Unknown Transaction2 Data': _hook_append_unknown_trans_data.__func__,
        'smb.reserved': _hook_append_unknown_trans_req_bytes.__func__,
        # 'NT IOCTL Data': _hookNTIOCTLDatatrail.__func__,
    }

    hooks = {
        'smb2.fsctl.wait.name': ParsingConstants._hook_remove_field,
    }


class SMB422(SMB325):
    COMPATIBLE_TO = Version('4.2.2')

    IGNORE_IN_PROTOCOL_STACK = [
        'ntlmssp', 'gss-api', 'spnego', 'spnego-krb5', 'mailslot', 'browser', 'lanman', 'smb_pipe', 'srvsvc',
    ]
    IGNORE_WHEN_FLATTENING = [
        'mailslot', 'browser', 'lanman', 'smb_pipe', 'dcerpc', 'srvsvc',
    ]
    KNOWNNONCOVERED = [ 'smb', 'smb2', ]
    IGNORENONCOVERED = [ 'smb.fid' ]
    FLATTEN_SUBFIELDS_WITH_GAPS = ['nbss']
    PSEUDOFIELDS = [
        'smb.fid.mapped_in', 'Maximal Share Access Rights', 'Guest Maximal Share Access Rights',
        'smb.response_to', 'smb.time', 'smb.security_blob', 'smb.path', 'smb.fid', 'Requested Dialects',
        'smb.nt.function', 'smb.fid.opened_in', 'smb.fid.closed_in', 'smb.max', 'smb.tid',
        'smb.create.disposition', 'smb.file', 'smb.trans2.cmd', 'smb.qpi_loi',
        'smb.ff2_loi', 'smb.search_pattern', 'FIND_FIRST2 Data',
        'smb.file.rw.offset', 'smb.file.rw.length', 'smb.password', 'Unknown Transaction2 Parameters',
        'Unknown Transaction2 Data',
        'QUERY_FILE_INFO Data', 'QUERY_PATH_INFO Data', 'smb.qfsi_loi',
        'NT SET SECURITY DESC Data', 'NT QUERY SECURITY DESC Data',
        'FIND_NEXT2 Data', 'NT CREATE Data', 'lanman.enumeration_domain', 'smb.cancel_to', 'smb.ea.data',
        'smb.file_data',
        'smb.lock.length', 'smb.lock.offset', 'smb.pid', 'smb.nt.notify.watch',

        'lsarpc.opnum', 'Pointer to Handle (policy_handle)', 'smb_pipe.function', 'smb.lock.type.oplock_release',
        'smb.lock.type.shared', 'smb.locking.oplock.level', 'smb.locking.num_unlocks', 'smb.locking.num_locks',
        'Locks', 'Unlocks', 'smb.lock.type.large', 'smb.lock.type.cancel', 'smb.lock.type.change', 'smb.primary_domain',
        'smb.account', 'smb.logged_in', 'smb.old_file',

        'smb2.auth_frame', 'smb2.response_to', 'smb2.time', 'smb2.share_type', 'smb2.share_type',
        'smb2.tcon_frame', 'smb2.create.extrainfo', 'GUID handle File: srvsvc', 'smb2.channel_info_blob',
        'Ctx Item[1]: Acceptance, 32bit NDR', 'Ctx Item[2]: Negotiate ACK, PNIO (Implicit Ar)',
        'smb2.ioctl.out', 'Ctx Item[2]: Negotiate ACK, PNIO (Implicit Ar)',
        'Complete stub data (72 bytes)', 'srvsvc.opnum', 'Pointer to Ctr (srvsvc_NetShareCtr)',
        'dcerpc.opnum', 'dcerpc.request_in', 'dcerpc.time',
        'smb2.create.chain_data', 'Pointer to Info (srvsvc_NetShareInfo)', 'smb2.notify.watch', 'smb2.find.infolevel',
        'smb2.fsctl.wait.name', 'gssapi.unknown_header',
        'smb.nt_transaction_setup.unknown', 'Unknown NT Transaction Setup (matching request not seen)',
        'Unknown NT Transaction Parameters (matching request not seen)', "NT IOCTL Data",
    ]
    INCOMPLETEFIELDS = [
        'smb.security_blob', 'smb.fid.opened_in', 'smb.fid.closed_in', 'smb.fid.mapped_in', 'smb.response_to',
        'smb.time', 'smb.nt.function', 'smb.path', 'smb.max', 'smb.create.disposition', 'smb.file', 'smb.trans2.cmd',
        'smb.qpi_loi', 'smb.ff2_loi', 'smb.search_pattern', 'FIND_FIRST2 Data', 'smb.file.rw.offset', 'smb.file.rw.length',
        'smb.password', 'Unknown Transaction2 Parameters', 'Unknown Transaction2 Data',
        'QUERY_FILE_INFO Data', 'QUERY_PATH_INFO Data', 'smb.qfsi_loi',
        'NT SET SECURITY DESC Data', 'NT QUERY SECURITY DESC Data',
        'lsarpc.opnum', 'Pointer to Handle (policy_handle)', 'smb_pipe.function', 'smb.lock.type.oplock_release',
        'smb.lock.type.shared', 'smb.locking.oplock.level', 'smb.locking.num_unlocks', 'smb.locking.num_locks',
        'Locks', 'Unlocks', 'smb.lock.type.large', 'smb.lock.type.cancel', 'smb.lock.type.change', 'smb.primary_domain',
        'smb.account', 'smb.logged_in', 'smb.old_file',
        'FIND_NEXT2 Data', 'NT CREATE Data', 'lanman.enumeration_domain', 'smb.cancel_to', 'smb.ea.data', 'smb.file_data',
        'smb.lock.length', 'smb.lock.offset', 'smb.pid', 'gssapi.unknown_header',
        'smb.nt_transaction_setup.unknown', 'Unknown NT Transaction Setup (matching request not seen)',
        'Unknown NT Transaction Parameters (matching request not seen)', "NT IOCTL Data",

        'smb2.time', 'smb2.share_type', 'smb2.tcon_frame', 'smb2.auth_frame', 'smb2.share_type', 'smb2.tcon_frame',
        'smb2.auth_frame', 'smb2.response_to', 'Pointer to Ctr (srvsvc_NetShareCtr)', 'smb2.notify.watch',
    ]


class SMB440(SMB422):
    """Compatibility for tshark >= 4.4.0 (`smb.bytes_until_tdc` introduced in Wireshark 4.4.0)."""
    COMPATIBLE_TO = Version('4.4.0')

    PSEUDOFIELDS = [
        'smb.bytes_until_tdc',
    ]
    INCOMPLETEFIELDS = [
        'smb.bytes_until_tdc', 'smb.fid',
    ]
