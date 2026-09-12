import re
from typing import Dict, Union, List, Tuple

from packaging.version import Version

from ..parsingConstants import MessageTypeIdentifiers, ParsingConstants


class SMB_ICMP(MessageTypeIdentifiers):
    FOR_PROTCOL = {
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


class SMB226(ParsingConstants):
    COMPATIBLE_TO = Version('2.2.6')
    MESSAGE_TYPE_IDS = SMB_ICMP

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


class SMB(SMB226):
    COMPATIBLE_TO = Version('3.2.5')
    MESSAGE_TYPE_IDS = SMB_ICMP

    # This means the full name including the '_raw' suffix, if desired
    IGNORE_FIELDS = [ 'icmp.ident_le_raw', 'icmp.seq_le_raw' ]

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
        'NT User (DACL) ACL'
        # 'dcerpc.cn_ctx_item', 'dcerpc.cn_bind_abstract_syntax', 'dcerpc.cn_bind_trans',
        # 'smb.security_blob_tree', 'gss-api',
        # 'spnego', 'spnego.negTokenInit_element', 'spnego.mechTypes_tree', 'spnego.negHints_element',
        # 'ntlmssp', 'ntlmssp.version', 'ntlmssp.challenge.target_name_tree', 'ntlmssp.challenge.target_info',
        # 'Servers', 'lanman.server_tree'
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
    TYPELOOKUP['browser.server_type'] = 'int_le'  # has value: 2b108400

    TYPELOOKUP['lanman.available_count'] = 'int_le'  # has value: 0b00
    TYPELOOKUP['lanman.convert'] = 'int_le'  # has value: 3f0f
    TYPELOOKUP['lanman.entry_count'] = 'int_le'  # has value: 0b00
    TYPELOOKUP['lanman.server.comment'] = 'chars'  # has value: 00
    TYPELOOKUP['lanman.server.major'] = 'int'  # has value: 05
    TYPELOOKUP['lanman.server.minor'] = 'int'  # has value: 02
    TYPELOOKUP['lanman.server.name'] = 'chars'  # has value: 44432d424c5545000000000000000000
    TYPELOOKUP['lanman.status'] = 'int_le'  # has value: 0000

    TYPELOOKUP['nbdgm.destination_name'] = 'chars'  # has value: 20454e464445494550454e454643414341434143414341434143...
    TYPELOOKUP['nbdgm.dgram_id'] = 'id'  # has value: 8132
    TYPELOOKUP['nbdgm.dgram_len'] = 'len'  # has value: 00a2
    TYPELOOKUP['nbdgm.flags'] = 'flags'  # has value: 0e
    TYPELOOKUP['nbdgm.pkt_offset'] = 'int'  # has value: 0000
    TYPELOOKUP['nbdgm.source_name'] = 'chars'  # has value: 204547454d4542454e454643414341434143414341434143414341434...
    TYPELOOKUP['nbdgm.src.ip'] = 'addr'  # has value: a9fef3cc
    TYPELOOKUP['nbdgm.src.port'] = 'addr'  # has value: 008a
    TYPELOOKUP['nbdgm.type'] = 'enum'  # has value: 11

    TYPELOOKUP['nbss.continuation_data'] = 'bytes'
    TYPELOOKUP['nbss.flags'] = 'flags'  # has value: 00
    TYPELOOKUP['nbss.length'] = 'int'  # has value: 000048
    TYPELOOKUP['nbss.type'] = 'enum'  # has value: 00

    TYPELOOKUP['smb.access.check_if_office'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access.generic_all'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access.generic_execute'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access.generic_read'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access.generic_write'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access.maximum_allowed'] = 'int'  # has value: 01
    TYPELOOKUP['smb.access.open_for_backup_intent'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access.system_security'] = 'int'  # has value: 00
    TYPELOOKUP['smb.access_mask'] = 'flags'  # has value: 02000000
    TYPELOOKUP['smb.account'] = 'chars'  # has value: 00
    TYPELOOKUP['smb.account_dom'] = 'chars'  # has value: 00
    TYPELOOKUP['smb.action'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.alloc_size64'] = 'int_le'  # has value: 0000000000000000
    TYPELOOKUP['smb.bcount'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.byte_count'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.capabilities'] = 'flags'  # has value: d3f300e0
    TYPELOOKUP['smb.close.last_write'] = 'int_le'  # has value: ffffffff
    TYPELOOKUP['smb.cmd'] = 'enum'  # has value: 72
    TYPELOOKUP['smb.create.action'] = 'int_le'  # has value: 01000000
    TYPELOOKUP['smb.create.disposition'] = 'int_le'  # has value: 01000000
    TYPELOOKUP['smb.create.extattributes'] = 'flags'  # has value: 80000000
    TYPELOOKUP['smb.create.impersonation_level'] = 'int_le'  # has value: 02000000
    TYPELOOKUP['smb.create.options'] = 'flags'  # has value: 40004000
    TYPELOOKUP['smb.create.options.backup_intent'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.complete_if_oplocked'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.delete_on_close'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.directory'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.no_ea_knowledge'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.non_directory'] = 'int'  # has value: 01
    TYPELOOKUP['smb.create.options.open_by_fileid'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.open_for_free_space_query'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.open_reparse_point'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.random_access'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.reserve_opfilter'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.sequential_only'] = 'int'  # has value: 01
    TYPELOOKUP['smb.create.options.sync_io_alert'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.sync_io_nonalert'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.options.write_through'] = 'int'  # has value: 00
    TYPELOOKUP['smb.create.security_flags'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.create_flags'] = 'flags'  # has value: 16000000
    TYPELOOKUP['smb.create_time'] = 'timestamp_le'  # has value: f5073e527d7bd401
    TYPELOOKUP['smb.data.offset'] = 'int_le'  # has value: 3c00
    TYPELOOKUP['smb.data_len_low'] = 'int_le'  # has value: 3c00
    TYPELOOKUP['smb.dfs.flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.alt_path'] = 'chars'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.alt_path_offset'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.node'] = 'chars'  # has value: 5c00440043002d0042004c00550045005c0053005900530056004f00...
    TYPELOOKUP['smb.dfs.referral.node_offset'] = 'int_le'  # has value: 2000
    TYPELOOKUP['smb.dfs.referral.path'] = 'chars'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.path_offset'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.proximity'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.dfs.referral.server_type'] = 'enum'  # has value: 0001
    TYPELOOKUP['smb.dfs.referral.size'] = 'int_le'  # has value: 4400
    TYPELOOKUP['smb.dfs.referral.ttl'] = 'int_le'  # has value: 2c010000
    TYPELOOKUP['smb.dfs.referral.version'] = 'enum'  # has value: 0003
    TYPELOOKUP['smb.dfs.referral_count'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.dfs.referral_resp_flags'] = 'flags'  # has value: 0100
    TYPELOOKUP['smb.dialect.index'] = 'int_le'  # has value: 0500
    TYPELOOKUP['smb.ea_size'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.echo.count'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.echo.data'] = 'chars'  # has value: 7465737400
    TYPELOOKUP['smb.echo.seq_num'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.end_of_file'] = 'int_le'  # has value: 0000000000000000
    TYPELOOKUP['smb.ext_sec'] = 'flags'  # has value: 02
    TYPELOOKUP['smb.ff2.resume.file_index'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.fid'] = 'id'  # has value: 0040
    TYPELOOKUP['smb.file.alloc_size'] = 'int_le'  # has value: 0010000000000000
    TYPELOOKUP['smb.file.end_of_file'] = 'int_le'  # has value: e800000000000000
    TYPELOOKUP['smb.file.fs_attr.max_file_name_len'] = 'int_le'  # has value: ff000000
    TYPELOOKUP['smb.file.fs_attr.support'] = 'flags'  # has value: ff000700
    TYPELOOKUP['smb.file.fs_attr.support.compressed_files'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file.fs_attr.support.encryption'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.extended_attributes'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file.fs_attr.support.file_compression'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.is_compressed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file.fs_attr.support.named_streams'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.object_ids'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.persistent_acls'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.quotas'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.reparse_points'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.sparse_files'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.unicode_on_disk'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file.fs_attr.support.volume_quotas'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file.fs_attr.type'] = 'chars'  # has value: 4e005400460053000000
    TYPELOOKUP['smb.file.fs_attr.type_len'] = 'int_le'  # has value: 08000000
    TYPELOOKUP['smb.file.index_number'] = 'int_le'  # has value: 0000000000000000
    TYPELOOKUP['smb.file.last_access_time'] = 'timestamp_le'  # has value: f5073e527d7bd401
    TYPELOOKUP['smb.file.last_change_time'] = 'timestamp_le'  # has value: f5073e527d7bd401
    TYPELOOKUP['smb.file.last_write_time'] = 'timestamp_le'  # has value: f5073e527d7bd401
    TYPELOOKUP['smb.file.num_links'] = 'int_le'  # has value: 01000000
    TYPELOOKUP['smb.file_attributes'] = 'flags'  # has value: 8000
    TYPELOOKUP['smb.file_attributes.archive'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.file_attributes.compressed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.directory'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.encrypted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.hidden'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.normal'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.not_content_indexed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.offline'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.read_only'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.reparse_point'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.sparse'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.system'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_attributes.temporary'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.file_name'] = 'chars'  # has value: 5c00440043002d0042004c00550045005c0073007900730076006f00...
    TYPELOOKUP['smb.file_name_len'] = 'int_le'  # has value: 3e00
    TYPELOOKUP['smb.file_type'] = 'enum'  # has value: 0000
    TYPELOOKUP['smb.flags'] = 'flags'  # has value: 18
    TYPELOOKUP['smb.flags.canonical_pathnames'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags.caseless_pathnames'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.flags.notify'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags.oplock'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags.receive_buffer_posted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags.reply'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags.response'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2'] = 'flags'  # has value: 01c8
    TYPELOOKUP['smb.flags2.compressed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.dfs'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.eas'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.error_code_type'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.flags2.execute_only'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.extended_attributes'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.extended_security'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.flags2.is_long_name'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.flags2.long_names_allowed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.nt_status'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.flags2.read_if_exec'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.security_signatures'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.security_signatures_required'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.flags2.unicode_strings'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.fs_attr.support'] = 'flags'  # has value: ff000700
    TYPELOOKUP['smb.fs_attr.type'] = 'chars'  # has value: 4e005400460053000000
    TYPELOOKUP['smb.fs_attr.type_len'] = 'int_le'  # has value: 08000000
    TYPELOOKUP['smb.ipc_state'] = 'flags'  # has value: 0005
    TYPELOOKUP['smb.ipc_state.blocking'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.ipc_state.call_count'] = 'int'  # has value: 00
    TYPELOOKUP['smb.ipc_state.endpoint'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.ipc_state.mode'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.ipc_state.nonblocking'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.ipc_state.read_mode'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.last_write_time'] = 'timestamp_le'  # has value: f5073e527d7bd401
    TYPELOOKUP['smb.lock.large.length'] = 'int_le'  # has value: 0100000000000000
    TYPELOOKUP['smb.lock.large.offset'] = 'int_le'  # has value: 0000000000000000
    TYPELOOKUP['smb.lock.large.pid'] = 'id'  # has value: feff
    TYPELOOKUP['smb.lock.num_locks'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.lock.num_unlocks'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.lock.timeout'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.lock.type'] = 'flags'  # has value: 10
    TYPELOOKUP['smb.lock.type.change'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.lock.type.cancel_oplock'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.lock.type.large'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.lock.type.large_files'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.lock.type.shared'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.lock.type.shared_lock'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.lock_andx.length'] = 'int_le'  # has value: 01000000
    TYPELOOKUP['smb.lock_andx.offset'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.max_buffer_size'] = 'int_le'  # has value: 0443
    TYPELOOKUP['smb.max_mpx_count'] = 'int_le'  # has value: 3200
    TYPELOOKUP['smb.max_raw'] = 'int_le'  # has value: 00000100
    TYPELOOKUP['smb.max_raw_buffer_size'] = 'int_le'  # has value: 00000100
    TYPELOOKUP['smb.max_vcs_number'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.mid'] = 'id'  # has value: 4500
    TYPELOOKUP['smb.native_lanman'] = 'chars'  # has value: 57696e646f7773205365727665722032303033203337393020536572...
    TYPELOOKUP['smb.native_os'] = 'chars'  # has value: 57696e646f777320352e3200
    TYPELOOKUP['smb.next_command'] = 'enum'  # has value: ff
    TYPELOOKUP['smb.next_offset'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.nt.access_mask'] = 'flags'  # has value: 89001200
    TYPELOOKUP['smb.nt.access_mask.generic_all'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.generic_execute'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.generic_read'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.generic_write'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.maximum_allowed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.read_control'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.access_mask.synchronize'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.access_mask.system_security'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.write_dac'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.access_mask.write_owner'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.container_inherit'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.failed_access'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.inherit_only'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.no_propagate_inherit'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.non_directory'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.object_inherit'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.flags.successful_access'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask'] = 'flags'  # has value: ff011f00
    TYPELOOKUP['smb.nt.ace.mask.generic_all'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask.generic_execute'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask.generic_read'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask.generic_write'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask.maximum_allowed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask.read_control'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ace.mask.synchronize'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ace.mask.system_security'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ace.mask.write_dac'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ace.mask.write_owner'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ace.size'] = 'int_le'  # has value: 1400
    TYPELOOKUP['smb.nt.ace.type'] = 'enum'  # has value: 00
    TYPELOOKUP['smb.nt.acl.ace_count'] = 'int_le'  # has value: 0300
    TYPELOOKUP['smb.nt.acl.revision'] = 'enum'  # has value: 0200
    TYPELOOKUP['smb.nt.acl.size'] = 'int_le'  # has value: 5000
    TYPELOOKUP['smb.nt.cancel.uid'] = 'id'  # has value: 0008
    TYPELOOKUP['smb.nt.file.access_mask.append_data'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file.access_mask.delete'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file.access_mask.delete_child'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file.access_mask.execute'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.file.access_mask.read_attributes'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.file.access_mask.read_data'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.file.access_mask.read_ea'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file.access_mask.write_attributes'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file.access_mask.write_data'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file.access_mask.write_ea'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.archive'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.compressed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.directory'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.encrypted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.hidden'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.normal'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.file_attributes.not_content_indexed'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.offline'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.read_only'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.reparse_point'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.sparse'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.system'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.file_attributes.temporary'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.function'] = 'enum'  # has value: 0200
    TYPELOOKUP['smb.nt.ioctl.completion_filter.attributes'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.completion_filter.creation_time'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.completion_filter.dir_name'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.completion_filter.ea'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.completion_filter.file_name'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ioctl.completion_filter.last_access_time'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.completion_filter.last_write_time'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ioctl.completion_filter.security'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.completion_filter.size'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.flags'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ioctl.function'] = 'enum'  # has value: 00000900
    TYPELOOKUP['smb.nt.ioctl.isfsctl'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.ioctl.max_data_count'] = 'int_le'  # has value: 00100000
    TYPELOOKUP['smb.nt.ioctl.max_param_count'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.nt.ioctl.watch_tree'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.notify.action'] = 'enum'  # has value: 03000000
    TYPELOOKUP['smb.nt.notify.completion_filter'] = 'flags'  # has value: 13000000
    TYPELOOKUP['smb.nt.notify.file_name'] = 'chars'  # has value: 74006500730074002e00740078007400
    TYPELOOKUP['smb.nt.notify.file_name_len'] = 'int_le'  # has value: 10000000
    TYPELOOKUP['smb.nt.notify.next_offset'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.nt.notify_flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.nt.qsd.flags'] = 'flags'  # has value: 04000000
    TYPELOOKUP['smb.nt.qsd.flags.dacl'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.qsd.flags.group'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.qsd.flags.owner'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.qsd.flags.sacl'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control'] = 'flags'  # has value: 1480
    TYPELOOKUP['smb.nt.sec_desc.control.dacl_auto_inherit_req'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.dacl_auto_inherited'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.sec_desc.control.dacl_defaulted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.dacl_present'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.sec_desc.control.dacl_protected'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.dacl_trusted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.group_defaulted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.owner_defaulted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.rm_control_valid'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.sacl_auto_inherit_req'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.sacl_auto_inherited'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.sacl_defaulted'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.sacl_present'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.sacl_protected'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.control.self_relative'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.nt.sec_desc.control.server_security'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.sec_desc.dacl_offset'] = 'int_le'  # has value: 14000000
    TYPELOOKUP['smb.nt.sec_desc.group_offset'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.nt.sec_desc.owner_offset'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.nt.sec_desc.revision'] = 'enum'  # has value: 01
    TYPELOOKUP['smb.nt.sec_desc.sacl_offset'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.nt.sid'] = 'chars'  # has value: 01010000000000050b000000
    TYPELOOKUP['smb.nt.sid.auth'] = 'int'  # has value: 000000000005
    TYPELOOKUP['smb.nt.sid.num_auth'] = 'int'  # has value: 01
    TYPELOOKUP['smb.nt.sid.revision'] = 'enum'  # has value: 01
    TYPELOOKUP['smb.nt.sid.subauth'] = 'id'  # has value: 0b000000
    TYPELOOKUP['smb.nt_error'] = 'enum'  # has value: 00000000
    TYPELOOKUP['smb.nt_status'] = 'enum'  # has value: 00000000
    TYPELOOKUP['smb.offset'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.offset64'] = 'int_le'  # has value: 0000000000000000
    TYPELOOKUP['smb.oplock_level'] = 'enum'  # has value: 00
    TYPELOOKUP['smb.os'] = 'chars'  # has value: 57696e646f777320323030322053657276696365205061636b20322032...
    TYPELOOKUP['smb.param.offset'] = 'int_le'  # has value: 3800
    TYPELOOKUP['smb.param_count'] = 'int_le'  # has value: 0200
    TYPELOOKUP['smb.param_count_low'] = 'int_le'  # has value: 0400
    TYPELOOKUP['smb.param_offset'] = 'int_le'  # has value: 4400
    TYPELOOKUP['smb.pass_len'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.password'] = 'chars'  # has value: 00
    TYPELOOKUP['smb.path'] = 'chars'  # has value: 5c00440043002d0042004c00550045005c0073007900730076006f00...
    TYPELOOKUP['smb.pid'] = 'id'  # has value: feff
    TYPELOOKUP['smb.pid_high'] = 'id'  # has value: 0000
    TYPELOOKUP['smb.primary_domain'] = 'chars'  # has value: 424c554500
    TYPELOOKUP['smb.qpi_loi'] = 'enum'  # has value: 0701
    TYPELOOKUP['smb.remaining'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.response_andx.offset'] = 'int_le'  # has value: a800
    TYPELOOKUP['smb.response_andx.reserved'] = 'bytes'  # has value: 00
    TYPELOOKUP['smb.reserved'] = 'bytes'  # has value: 00
    TYPELOOKUP['smb.sc'] = 'enum'  # has value: 03
    TYPELOOKUP['smb.search.attribute'] = 'flags'  # has value: 1600
    TYPELOOKUP['smb.search.attribute.archive'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.search.attribute.directory'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.attribute.hidden'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.attribute.read_only'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.search.attribute.system'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.attribute.volume'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.search.count'] = 'int_le'  # has value: 8800
    TYPELOOKUP['smb.search.eos'] = 'flags'  # has value: 0100
    TYPELOOKUP['smb.search.ea_error_offset'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.search.flags'] = 'flags'  # has value: 0600
    TYPELOOKUP['smb.search.flags.backup_intent'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.search.flags.close_at_eos'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.flags.close_eos'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.flags.continue_search'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.search.flags.eos'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.flags.find_with_backup_intent'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.search.flags.resume_keys'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.search.last_name_offset'] = 'int_le'  # has value: 5c00
    TYPELOOKUP['smb.search.storage_type'] = 'enum'  # has value: 00000000
    TYPELOOKUP['smb.sec_blob_len'] = 'int_le'  # has value: 4a00
    TYPELOOKUP['smb.sec_mode'] = 'flags'  # has value: 0f
    TYPELOOKUP['smb.sec_mode.encrypt'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.sec_mode.pw_encrypt'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.sec_mode.signatures'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.sec_mode.signatures_req'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.sec_mode.user'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.compression'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.server_cap.dfs'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.ext_sec'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.infolevel_passthru'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.is_large_file'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.large_files'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.large_rdx'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.large_wrx'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.level_ii_oplocks'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.lock_and_read'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.lwio'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.server_cap.mp_msg_start'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.server_cap.nt_find'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.nt_smbs'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.nt_status'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.raw_mode'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.rpc_remote_apis'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.server_cap.status32'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.server_cap.time_is_utc'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.server_cap.unix'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.server_date_time'] = 'timestamp_le'  # has value: 723223405747
    TYPELOOKUP['smb.server_timezone'] = 'int_le'  # has value: 88ff
    TYPELOOKUP['smb.service'] = 'chars'  # has value: 3f3f3f3f3f00
    TYPELOOKUP['smb.session.action.guest'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.session.action.guest_null'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.session.action.guest_user'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.session.action.null'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.session.action.user'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.session.action_flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.session_key'] = 'id'  # has value: 00000000
    TYPELOOKUP['smb.share_access'] = 'flags'  # has value: 07000000
    TYPELOOKUP['smb.share_access.delete'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.share_access.read'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.share_access.write'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.signature'] = 'id'  # has value: 0000000000000000
    TYPELOOKUP['smb.support.dfs'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.dfs_share'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.extended_signature'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.flags'] = 'flags'  # has value: 0100
    TYPELOOKUP['smb.support.force_extended_security'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.force_user_security'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.guest'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.guest_null'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.guest_user'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.null'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.priv_search'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.restrict_anonymous'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.search_bits'] = 'flags'  # has value: 01
    TYPELOOKUP['smb.support.share_is_in_dfs'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.support.user'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.system_time'] = 'timestamp_le'  # has value: f5073e527d7bd401
    TYPELOOKUP['smb.tid'] = 'id'  # has value: 0008
    TYPELOOKUP['smb.total_data_count'] = 'int_le'  # has value: 3c00
    TYPELOOKUP['smb.total_param_count'] = 'int_le'  # has value: 0200
    TYPELOOKUP['smb.trans.flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.trans.flags.disconnect'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.trans.flags.no_response'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.trans.flags.one_way'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.trans2.cmd'] = 'enum'  # has value: 0000
    TYPELOOKUP['smb.trans2.max_data_count'] = 'int_le'  # has value: 0040
    TYPELOOKUP['smb.trans2.max_param_count'] = 'int_le'  # has value: 0200
    TYPELOOKUP['smb.trans2.max_setup_count'] = 'int_le'  # has value: 00
    TYPELOOKUP['smb.uid'] = 'id'  # has value: 0008
    TYPELOOKUP['smb.unknown_data'] = 'bytes'  # has value: 00
    TYPELOOKUP['smb.vc_num'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.wct'] = 'int'  # has value: 00

    TYPELOOKUP['smb2.ioctl.function'] = 'enum'  # has value: 00000900

    TYPELOOKUP['dcerpc.cn_alloc_hint'] = 'int_le'  # has value: 48000000
    TYPELOOKUP['dcerpc.cn_assoc_group_id'] = 'id'  # has value: e3330100
    TYPELOOKUP['dcerpc.cn_auth_len'] = 'int_le'  # has value: 0000
    TYPELOOKUP['dcerpc.cn_call_id'] = 'id'  # has value: 01000000
    TYPELOOKUP['dcerpc.cn_ctx_id'] = 'id'  # has value: 0000
    TYPELOOKUP['dcerpc.cn_flags'] = 'flags'  # has value: 03
    TYPELOOKUP['dcerpc.cn_flags.alert'] = 'flags'  # has value: 00
    TYPELOOKUP['dcerpc.cn_flags.cancel_pending'] = 'flags'  # has value: 00
    TYPELOOKUP['dcerpc.cn_flags.concurrent_multiplexing'] = 'flags'  # has value: 00
    TYPELOOKUP['dcerpc.cn_flags.did_not_execute'] = 'flags'  # has value: 00
    TYPELOOKUP['dcerpc.cn_flags.first_frag'] = 'flags'  # has value: 01
    TYPELOOKUP['dcerpc.cn_flags.last_frag'] = 'flags'  # has value: 01
    TYPELOOKUP['dcerpc.cn_flags.maybe'] = 'flags'  # has value: 00
    TYPELOOKUP['dcerpc.cn_flags.object_uuid'] = 'flags'  # has value: 00
    TYPELOOKUP['dcerpc.cn_frag_len'] = 'int_le'  # has value: 6000
    TYPELOOKUP['dcerpc.cn_max_recv_frag'] = 'int_le'  # has value: 2810
    TYPELOOKUP['dcerpc.cn_max_xmit_frag'] = 'int_le'  # has value: 2810
    TYPELOOKUP['dcerpc.cn_num_ctx_items'] = 'int'  # has value: 01
    TYPELOOKUP['dcerpc.cn_num_results'] = 'int'  # has value: 01
    TYPELOOKUP['dcerpc.cn_opnum'] = 'enum'  # has value: 0f00
    TYPELOOKUP['dcerpc.cn_pkt_type'] = 'enum'  # has value: 00
    TYPELOOKUP['dcerpc.drep.char'] = 'enum'  # has value: 10
    TYPELOOKUP['dcerpc.drep.fp'] = 'enum'  # has value: 00
    TYPELOOKUP['dcerpc.majver'] = 'int'  # has value: 05
    TYPELOOKUP['dcerpc.minver'] = 'int'  # has value: 00
    TYPELOOKUP['dcerpc.sec_addr_len'] = 'int_le'  # has value: 0d00
    TYPELOOKUP['dcerpc.sec_addr_port'] = 'chars'  # has value: 5c504950455c73727673766300
    TYPELOOKUP['dcerpc.sync_ack_reserved'] = 'bytes'  # has value: 0000

    TYPELOOKUP['gss-api'] = 'bytes'

    TYPELOOKUP['spnego.mechType'] = 'id'  # has value: 2b06010401823702020a
    TYPELOOKUP['spnego.negtokentype'] = 'enum'  # has value: a1

    TYPELOOKUP['ntlmssp.auth.domain'] = 'chars'  # has value: 42004c0055004500
    TYPELOOKUP['ntlmssp.auth.domain.len'] = 'int_le'  # has value: 0800
    TYPELOOKUP['ntlmssp.auth.domain.maxlen'] = 'int_le'  # has value: 0800
    TYPELOOKUP['ntlmssp.auth.domain.offset'] = 'int_le'  # has value: 40000000
    TYPELOOKUP['ntlmssp.auth.sesskey'] = 'crypto'  # has value: 8908ecf6a7d5b880ec1828f707f1ea5d
    TYPELOOKUP['ntlmssp.auth.sesskey.len'] = 'int_le'  # has value: 1000
    TYPELOOKUP['ntlmssp.auth.sesskey.maxlen'] = 'int_le'  # has value: 1000
    TYPELOOKUP['ntlmssp.auth.sesskey.offset'] = 'int_le'  # has value: 58000000
    TYPELOOKUP['ntlmssp.auth.username'] = 'chars'  # has value: 410064006d0069006e006900730074007200610074006f007200
    TYPELOOKUP['ntlmssp.auth.username.len'] = 'int_le'  # has value: 1a00
    TYPELOOKUP['ntlmssp.auth.username.maxlen'] = 'int_le'  # has value: 1a00
    TYPELOOKUP['ntlmssp.auth.username.offset'] = 'int_le'  # has value: 78000000
    TYPELOOKUP['ntlmssp.auth.workstation'] = 'chars'  # has value: 43004c00490045004e0054002d0042004c0055004500
    TYPELOOKUP['ntlmssp.auth.workstation.len'] = 'int_le'  # has value: 1600
    TYPELOOKUP['ntlmssp.auth.workstation.maxlen'] = 'int_le'  # has value: 1600
    TYPELOOKUP['ntlmssp.auth.workstation.offset'] = 'int_le'  # has value: 48000000
    TYPELOOKUP['ntlmssp.challenge.target_info.item.len'] = 'int_le'  # has value: 0800
    TYPELOOKUP['ntlmssp.challenge.target_info.item.type'] = 'enum'  # has value: 0200
    TYPELOOKUP['ntlmssp.challenge.target_info.item.val'] = 'chars'  # has value: 42004c0055004500
    TYPELOOKUP['ntlmssp.challenge.target_name'] = 'chars'  # has value: 42004c0055004500
    TYPELOOKUP['ntlmssp.challenge.target_name.len'] = 'int_le'  # has value: 0800
    TYPELOOKUP['ntlmssp.challenge.target_name.maxlen'] = 'int_le'  # has value: 0800
    TYPELOOKUP['ntlmssp.challenge.target_name.offset'] = 'int_le'  # has value: 38000000
    TYPELOOKUP['ntlmssp.identifier'] = 'id'  # has value: 4e544c4d53535000
    TYPELOOKUP['ntlmssp.message.type'] = 'enum'  # has value: 01000000
    TYPELOOKUP['ntlmssp.negotiateflags'] = 'flags'  # has value: 07820862
    TYPELOOKUP['ntlmssp.negotiateflags.128'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.56'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.alwayssign'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.anonymous'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.datagram'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.domain_supp'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.ent_auth'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.ext_sec'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.identify'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.key_exch'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.lm_key'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.netware'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.non_nt_key'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.ntlm'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.ntlm2'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.oem_domain_supp'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.oem_workstation_supp'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.seal'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.sign'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.target'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.target_info'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.target_type_domain'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.target_type_server'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.target_type_share'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.negotiateflags.unicode'] = 'flags'  # has value: 01
    TYPELOOKUP['ntlmssp.negotiateflags.workstation_supp'] = 'flags'  # has value: 00
    TYPELOOKUP['ntlmssp.ntlm'] = 'crypto'  # has value: e8f591965aef42bb6c8a30626a5c18ec
    TYPELOOKUP['ntlmssp.ntlm.len'] = 'int_le'  # has value: 1800
    TYPELOOKUP['ntlmssp.ntlm.maxlen'] = 'int_le'  # has value: 1800
    TYPELOOKUP['ntlmssp.ntlm.offset'] = 'int_le'  # has value: 28000000
    TYPELOOKUP['ntlmssp.ntlmchallenge'] = 'id'  # has value: ed9cb353284ff0d0
    TYPELOOKUP['ntlmssp.ntlmserverchallenge'] = 'id'  # has value: ed9cb353284ff0d0
    TYPELOOKUP['ntlmssp.ntresponse'] = 'crypto'  # has value: 7119fdfbfa00ef07102e3b2e5a40a5a3a1491cf0eb209b55
    TYPELOOKUP['ntlmssp.ntresponse.len'] = 'int_le'  # has value: 1800
    TYPELOOKUP['ntlmssp.ntresponse.maxlen'] = 'int_le'  # has value: 1800
    TYPELOOKUP['ntlmssp.ntresponse.offset'] = 'int_le'  # has value: 60000000
    TYPELOOKUP['ntlmssp.reserved'] = 'bytes'  # has value: 0000
    TYPELOOKUP['ntlmssp.version.build_number'] = 'int_le'  # has value: 280a
    TYPELOOKUP['ntlmssp.version.major'] = 'int'  # has value: 05
    TYPELOOKUP['ntlmssp.version.minor'] = 'int'  # has value: 01
    TYPELOOKUP['ntlmssp.version.ntlm_current_revision'] = 'int'  # has value: 0f

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookGssapi(value: list, siblings: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Hook to return the first byte of the given value for bootp.option.type

        :param value: hex value of the field we are working on
        :param siblings: subfields that we know of by now
        :return: tuple of field name and value to add as new field
        """
        # siblings[0][1][4:6] is length of spnego.negTokenInit_element
        negTokenInitLen = int.from_bytes(bytes.fromhex(siblings[0][1][4:6]), "big")
        # siblings[0][1][2:4] is length of gss-api
        gssapiLen = int.from_bytes(bytes.fromhex(siblings[0][1][2:4]), "big")

        if negTokenInitLen + 4 != gssapiLen:
            raise NotImplementedError("GSS-API length and negTokenInit length do not match.")

        # length of gss-api header is:
        # 1 byte identifier + 1 byte length + gssapiLen - negTokenInitLen
        gssapiHeaderLen = 2 + gssapiLen - negTokenInitLen

        return [('gss-api', value[0][1][:gssapiHeaderLen * 2]), ]

    # noinspection PyUnusedLocal
    @staticmethod
    def _hookAppendNetServerEnum2(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return NetServerEnum2 string in RAP. See :func:`walkSubTree()`
        for posthooks.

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
    def _hookAppendUnknownTransParams(value, siblings) -> List[Tuple[str, str]]:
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
    def _hookAppendUnknownTransData(value, siblings) -> List[Tuple[str, str]]:
        """
        Hook to return the value of "Unknown Transaction2 Parameters". See :func:`walkSubTree()`.

        :param value: value of the field we are working on (str or list)
        :param siblings: subfields that we know of by now
        :type siblings: list[tuple[str, str]]
        :return: tuple to add as new field
        """
        return [('unknownTrans2data', value),]

    @staticmethod
    def _hookAppendUnknownTransReqBytes(value, siblings) -> Union[List[Tuple[str, str]], None]:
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
    def _hookNTIOCTLDatatrail(value: list, siblings: List[Tuple[str, str]]) -> Union[List[Tuple[str, str]], None]:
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
        'gss-api_raw': _hookGssapi.__func__,
        'ntlmssp.version.ntlm_current_revision_raw': ParsingConstants._hookAppendThreeZeros,
    }

    # noinspection PyUnresolvedReferences
    posthooks = {
        'lanman.function_code': _hookAppendNetServerEnum2.__func__,
        'smb.dfs.referral.version': ParsingConstants._hookRaiseNotImpl,
        'dcerpc.cn_num_ctx_items': ParsingConstants._hookAppendThreeZeros,
        'Unknown Transaction2 Parameters': _hookAppendUnknownTransParams.__func__,
        'Unknown Transaction2 Data': _hookAppendUnknownTransData.__func__,
        'smb.reserved': _hookAppendUnknownTransReqBytes.__func__,
        # 'NT IOCTL Data': _hookNTIOCTLDatatrail.__func__,
    }

    hooks = {
        'smb2.fsctl.wait.name': ParsingConstants._hookRemoveField,
    }


class SMB422(SMB):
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
        'NT ACE: NT Authority (Well-Known Group) (Full Control)',
        'NT ACE: Authenticated Users (Well-Known Group) (Full Control)',
        'NT ACE: System (Well-Known Group) (Full Control)',
        'NT ACE: Administrators (Well-Known Group) (Full Control)',
        'NT ACE: Everyone (Well-Known Group) (Read and Execute)',
        'NT ACE: Domain Admins (Domain Group) (Full Control)',
        'NT ACE: Domain Users (Domain Group) (Read and Execute)',
        'NT ACE: Domain Computers (Domain Group) (Read and Execute)',
        'NT ACE: Builtin\\Users (Alias) (Read and Execute)',
        'NT ACE: Builtin\\Administrators (Alias) (Full Control)',
        'NT ACE: (Well-Known Group) (Full Control)',
        'NT ACE: (Well-Known Group) (Read and Execute)',
        'NT ACE: (Domain Group) (Full Control)',
        'NT ACE: (Domain Group) (Read and Execute)',
        'NT ACE: (Alias) (Full Control)',
        'NT ACE: (Alias) (Read and Execute)',
        'NT ACE: NT Authority\\System (Full Control)',
        'NT ACE: Builtin\\Administrators (Full Control)',
        'NT ACE: Builtin\\Users (Read and Execute)',
        'NT ACE: BLUE\\Domain Admins (Full Control)',
        'NT ACE: BLUE\\Domain Users (Read and Execute)',
        'NT ACE: BLUE\\Domain Computers (Read and Execute)',
        'NT ACE: NT Authority\\Authenticated Users (Full Control)',
        'NT ACE: \\Everyone (Read and Execute)',
        'NT ACE: \\ (Full Control)',
        'NT ACE: \\ (Read and Execute)',
    ]
    INCOMPLETEFIELDS = [
        'smb.fid.mapped_in', 'Maximal Share Access Rights', 'Guest Maximal Share Access Rights',
        'smb.response_to', 'smb.time', 'smb.security_blob', 'smb.path', 'smb.fid', 'Requested Dialects',
        'smb.nt.function', 'smb.fid.opened_in', 'smb.fid.closed_in', 'smb.max', 'smb.tid',
        'smb.create.disposition', 'smb.file', 'smb.trans2.cmd', 'smb.qpi_loi',
        'smb.ff2_loi', 'smb.search_pattern', 'FIND_FIRST2 Data',
        'NT ACE: NT Authority (Well-Known Group) (Full Control)',
        'NT ACE: Authenticated Users (Well-Known Group) (Full Control)',
        'NT ACE: System (Well-Known Group) (Full Control)',
        'NT ACE: Administrators (Well-Known Group) (Full Control)',
        'NT ACE: Everyone (Well-Known Group) (Read and Execute)',
        'NT ACE: Domain Admins (Domain Group) (Full Control)',
        'NT ACE: Domain Users (Domain Group) (Read and Execute)',
        'NT ACE: Domain Computers (Domain Group) (Read and Execute)',
        'NT ACE: Builtin\\Users (Alias) (Read and Execute)',
        'NT ACE: Builtin\\Administrators (Alias) (Full Control)',
        'NT ACE: (Well-Known Group) (Full Control)',
        'NT ACE: (Well-Known Group) (Read and Execute)',
        'NT ACE: (Domain Group) (Full Control)',
        'NT ACE: (Domain Group) (Read and Execute)',
        'NT ACE: (Alias) (Full Control)',
        'NT ACE: (Alias) (Read and Execute)',
        'NT ACE: NT Authority\\System (Full Control)',
        'NT ACE: Builtin\\Administrators (Full Control)',
        'NT ACE: Builtin\\Users (Read and Execute)',
        'NT ACE: BLUE\\Domain Admins (Full Control)',
        'NT ACE: BLUE\\Domain Users (Read and Execute)',
        'NT ACE: BLUE\\Domain Computers (Read and Execute)',
        'NT ACE: NT Authority\\Authenticated Users (Full Control)',
        'NT ACE: \\Everyone (Read and Execute)',
        'NT ACE: \\ (Full Control)',
        'NT ACE: \\ (Read and Execute)',
    ]
