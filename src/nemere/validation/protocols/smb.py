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

class SMB(ParsingConstants):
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
    IGNORENONCOVERED = ['nbss']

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
    TYPELOOKUP['nbss.length'] = 'int'  # has value: 000038
    TYPELOOKUP['nbss.type'] = 'id'  # has value: 00

    TYPELOOKUP['nt.access_mask'] = '???'  # has value: ff011f00
    TYPELOOKUP['nt.access_mask'] = 'flags'  # has value: ff011f00
    TYPELOOKUP['nt.ace.flags'] = 'flags'  # has value: 10
    TYPELOOKUP['nt.ace.size'] = 'int_le'  # has value: 1400
    TYPELOOKUP['nt.ace.type'] = 'enum'  # has value: 00
    TYPELOOKUP['nt.acl.num_aces'] = 'int_le'  # has value: 06000000
    TYPELOOKUP['nt.acl.revision'] = 'int_le'  # has value: 0200
    TYPELOOKUP['nt.acl.size'] = 'int_le'  # has value: a800
    TYPELOOKUP['nt.offset_to_dacl'] = 'int_le'  # has value: 14000000
    TYPELOOKUP['nt.offset_to_group_sid'] = 'id'  # has value: 00000000
    TYPELOOKUP['nt.offset_to_owner_sid'] = 'id'  # has value: 00000000
    TYPELOOKUP['nt.offset_to_sacl'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['nt.sec_desc.revision'] = 'int_le'  # has value: 0100
    TYPELOOKUP['nt.sec_desc.type'] = 'enum'  # has value: 0484
    TYPELOOKUP['nt.sid'] = 'id'  # has value: 010500000000000515000000ff424cbf49cbe5ae01ea0c4af4010000

    TYPELOOKUP['pad'] = 'pad'  # has value: 000000

    TYPELOOKUP['smb.access.time'] = 'timestamp_le'  # has value: a34bd360ef84cc01
    TYPELOOKUP['smb.access_mask'] = 'flags'  # has value: 89000200
    TYPELOOKUP['smb.account'] = 'chars'  # has value: 0000
    TYPELOOKUP['smb.actual_free_alloc_units'] = '???'  # has value: a6791d0000000000
    TYPELOOKUP['smb.alloc_size64'] = 'int'  # has value: 0000000000000000
    TYPELOOKUP['smb.andxoffset'] = 'int_le'  # has value: 3800 - little endian
    TYPELOOKUP['smb.ansi_password'] = 'bytes'  # has value: 00
    TYPELOOKUP['smb.ansi_pwlen'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.bcc'] = 'int_le'  # has value: 0700 (Byte count)
    TYPELOOKUP['smb.buffer_format'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.caller_free_alloc_units'] = '???'  # has value: a6791d0000000000
    TYPELOOKUP['smb.challenge'] = 'crypto'  # (bytes) has value: 1340e2b3305971f8
    TYPELOOKUP['smb.challenge_length'] = 'int'  # has value: 00
    TYPELOOKUP['smb.change.time'] = 'timestamp_le'  # has value: 2bd5dc60ef84cc01
    TYPELOOKUP['smb.cmd'] = 'int'  # has value: 73
    TYPELOOKUP['smb.connect.flags'] = 'flags'  # has value: 0800
    TYPELOOKUP['smb.connect.support'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.count_high'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.count_low'] = 'int_le'  # has value: 4800
    TYPELOOKUP['smb.create.action'] = 'flags'  # has value: 01000000
    TYPELOOKUP['smb.create.disposition'] = 'flags'  # has value: 01000000
    TYPELOOKUP['smb.create.file_id_64b'] = 'chars'  # id, mostly uses utf8-chars, has value: 0000000000000000
    TYPELOOKUP['smb.create.time'] = 'timestamp_le'  # has value: a34bd360ef84cc01
    TYPELOOKUP['smb.create_flags'] = 'flags'  # has value: 16000000
    TYPELOOKUP['smb.create_options'] = 'flags'  # has value: 40000000
    TYPELOOKUP['smb.data_disp'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.data_len_high'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.data_len_low'] = 'int_le'  # has value: 6b00
    TYPELOOKUP['smb.data_offset'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.dc'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.dcm'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.dialect'] = 'chars'  # has value: 024e54204c4d20302e313200
    TYPELOOKUP['smb.dialect.index'] = 'int_le'  # has value: 0500
    TYPELOOKUP['smb.dialect.name'] = 'chars'  # has value: 5043204e4554574f524b2050524f4752414d20312e3000
    TYPELOOKUP['smb.ea.error_offset'] = 'int'  # has value: 0000
    TYPELOOKUP['smb.echo.count'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.echo.data'] = 'bytes'  # has value: 4a6c4a6d4968436c42737200
    TYPELOOKUP['smb.echo.seq_num'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.end_of_file'] = 'bytes'  # has value: 6b00000000000000
    TYPELOOKUP['smb.error_class'] = 'int'  # has value: 00
    TYPELOOKUP['smb.error_code'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.extra_byte_parameters'] = 'chars'  # has value: b'W\x00i\x00n\x00d\x00o\x00w\x00s\x00 \x00N\x00T...
    TYPELOOKUP['smb.ff2_loi'] = 'int'  # has value: 0401
    TYPELOOKUP['smb.fid'] = 'id'  # (int_le) has value: 07c0
    TYPELOOKUP['smb.file'] = 'chars'  # has value: 5c0042004c005500450034000000
    TYPELOOKUP['smb.file_attribute'] = 'flags'  # has value: 26000000
    TYPELOOKUP['smb.file_data'] = 'bytes' # sometimes chars, has value:  b'[.ShellClassInfo]\r\nInfoTip...
    TYPELOOKUP['smb.file_name_len'] = 'int_le'  # has value: 3000
    TYPELOOKUP['smb.file_type'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.find_first2.flags'] = 'flags'  # has value: 0600
    TYPELOOKUP['smb.flags'] = 'flags'  # has value: 18
    TYPELOOKUP['smb.flags2'] = 'flags'  # has value: 07c8
    TYPELOOKUP['smb.fs_attr'] = 'int'  # has value: ff002700
    TYPELOOKUP['smb.fs_bytes_per_sector'] = '???'  # has value: 00020000
    TYPELOOKUP['smb.fs_max_name_len'] = 'int_le'  # has value: ff000000
    TYPELOOKUP['smb.fs_name'] = 'chars'  # has value: 4e00540046005300
    TYPELOOKUP['smb.fs_name.len'] = 'int_le'  # has value: 08000000
    TYPELOOKUP['smb.fs_sector_per_unit'] = '???'  # has value: 08000000
    TYPELOOKUP['smb.impersonation.level'] = 'int_le'  # has value: 02000000
    TYPELOOKUP['smb.index_number'] = 'int_le'  # has value: 64bf000000000500
    TYPELOOKUP['smb.ipc_state'] = 'flags'  # has value: 0700
    TYPELOOKUP['smb.is_directory'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.last_write.time'] = 'timestamp_le'  # has value: 2bd5dc60ef84cc01
    TYPELOOKUP['smb.lock.length'] = 'int_le'
    TYPELOOKUP['smb.lock.offset'] = 'int_le'
    TYPELOOKUP['smb.lock.type'] = 'flags'  # has value: 12
    TYPELOOKUP['smb.locking.num_locks'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.locking.num_unlocks'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.locking.oplock.level'] = 'int'  # has value: 01
    TYPELOOKUP['smb.max_buf'] = 'int'  # has value: 0411
    TYPELOOKUP['smb.max_bufsize'] = 'int_le'  # has value: 04110000
    TYPELOOKUP['smb.max_mpx_count'] = 'int_le'  # has value: 3200
    TYPELOOKUP['smb.max_raw'] = 'int_le'  # has value: 00000100
    TYPELOOKUP['smb.max_referral_level'] = 'int_le'  # has value: 0300
    TYPELOOKUP['smb.max_vcs'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.maxcount_high'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.maxcount_low'] = 'int_le'  # has value: 6b00
    TYPELOOKUP['smb.mdc'] = 'int_le'  # has value: 6810
    TYPELOOKUP['smb.mid'] = 'id'  # 'id' behaves like flags  # has value: 4000
    TYPELOOKUP['smb.mincount'] = 'int_le'  # has value: 6b00
    TYPELOOKUP['smb.mpc'] = 'int_le'  # has value: 0800
    TYPELOOKUP['smb.msc'] = 'int'  # has value: 00
    TYPELOOKUP['smb.native_fs'] = 'chars'  # has value: 0000
    TYPELOOKUP['smb.native_lanman'] = 'chars'
    TYPELOOKUP['smb.native_os'] = 'chars'
    TYPELOOKUP['smb.nt.function'] = 'int_le'  # has value: 0400
    TYPELOOKUP['smb.nt.ioctl.completion_filter'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.nt.ioctl.isfsctl'] = 'enum'  # has value: 01
    TYPELOOKUP['smb.nt.notify.completion_filter'] = 'flags'  # has value: 17000000
    TYPELOOKUP['smb.nt.notify.watch_tree'] = 'int'  # has value: 00
    TYPELOOKUP['smb.nt_qsd'] = 'int_le'
    TYPELOOKUP['smb.nt_status'] = 'int'  # has value: 00000000
    TYPELOOKUP['smb.nt_transaction_setup'] = 'bytes'  # has value: 0200644014000580
    TYPELOOKUP['smb.offset'] = 'int'  # has value: 00000000
    TYPELOOKUP['smb.offset_high'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.oplock.level'] = 'int'  # has value: 02
    TYPELOOKUP['smb.padding'] = 'pad'  # has value: 0000
    TYPELOOKUP['smb.password'] = 'bytes'  # has value: 00
    TYPELOOKUP['smb.path'] = 'chars'  # has value: 5c005c005700570057005c0049005000430024000000
    TYPELOOKUP['smb.pc'] = 'int_le'  # has value: 1a00
    TYPELOOKUP['smb.pd'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.pid'] = 'id'  # 'id' behaves like flags  # has value: fffe
    TYPELOOKUP['smb.pid.high'] = 'id'  # has value: 0000
    TYPELOOKUP['smb.po'] = 'int_le'  # has value: 5c00
    TYPELOOKUP['smb.primary_domain'] = 'chars'  # has value: 0000
    TYPELOOKUP['smb.pwlen'] = 'int_le'  # has value: 0100
    TYPELOOKUP['smb.qfsi_loi'] = 'int_le'  # has value: 0201
    TYPELOOKUP['smb.qpi_loi'] = 'int_le'  # has value: ec03
    TYPELOOKUP['smb.remaining'] = 'int_le'  # has value: 6b00
    TYPELOOKUP['smb.reserved'] = 'int'  # has value: 0000
    TYPELOOKUP['smb.rfid'] = 'id'  # has value: 00000000
    TYPELOOKUP['smb.sc'] = 'int'  # has value: 00
    TYPELOOKUP['smb.search.attribute'] = 'flags'  # has value: 1600
    TYPELOOKUP['smb.search_count'] = 'int_le'  # has value: 5605
    TYPELOOKUP['smb.search_pattern'] = 'chars'  # has value: 5c002a000000
    TYPELOOKUP['smb.sec_desc_len'] = 'int_le'  # has value: bc000000
    TYPELOOKUP['smb.security.flags'] = 'flags'  # has value: 00
    TYPELOOKUP['smb.security_blob'] = 'bytes'
    TYPELOOKUP['smb.security_blob_len'] = 'int_le'  # has value: 6b00
    TYPELOOKUP['smb.server'] = 'chars'  # has value: 440043002d0042004c00550045000000
    TYPELOOKUP['smb.server_cap'] = 'flags'  # has value: d4000080
    TYPELOOKUP['smb.server_component'] = 'addr'  # has value: ff534d42 = ".SMB"  # somewhat similar to a addr
    TYPELOOKUP['smb.server_guid'] = 'id'  # has value: 535ab176fc509c4697f4f3969e6c3d8d
    TYPELOOKUP['smb.server_timezone'] = 'id'  # has value: 88ff
    TYPELOOKUP['smb.service'] = 'chars'  # its coded as 8 bit ASCII 'chars', e.g: 49504300 - http://ubiqx.org/cifs/Book.html p. 311
    TYPELOOKUP['smb.session_key'] = 'bytes'  # has value: 00000000
    TYPELOOKUP['smb.setup.action'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.share_access'] = 'flags'  # has value: 07000000
    TYPELOOKUP['smb.signature'] = 'crypto'  # has value: 4253525350594c20
    TYPELOOKUP['smb.sm'] = 'id'  # has value: 0f
    TYPELOOKUP['smb.storage_type'] = 'int'  # has value: 00000000
    TYPELOOKUP['smb.system.time'] = 'timestamp_le'  # has value: eec89f561287cc01
    TYPELOOKUP['smb.tdc'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.tid'] = 'id'  # 'id' behaves like flags  # has value: 0000
    TYPELOOKUP['smb.timeout'] = 'int_le'  # has value: 88130000
    TYPELOOKUP['smb.tpc'] = 'int_le'  # has value: 1a00
    TYPELOOKUP['smb.trans2.cmd'] = 'id'  # has value: 1000
    TYPELOOKUP['smb.trans_data'] = 'bytes'
    TYPELOOKUP['smb.trans_data.parameters'] = 'bytes'  # has value: 000093ff04000400
    TYPELOOKUP['smb.trans_name'] = 'chars'  # has value: 5c0050004900500045005c004c0041004e004d0041004e000000
    TYPELOOKUP['smb.transaction.flags'] = 'flags'  # has value: 0000
    TYPELOOKUP['smb.uid'] = 'id'  # 'id' behaves like flags  # has value: 0000
    TYPELOOKUP['smb.unicode_password'] = 'bytes'
    TYPELOOKUP['smb.unicode_pwlen'] = 'int_le'  # has value: 0000
    TYPELOOKUP['smb.unknown_data'] = 'unknown'  # has value: 00000000
    TYPELOOKUP['smb.vc'] = 'id'  # has value: 0000  # virtual circuits (VCs) are often identical to the pid
    TYPELOOKUP['smb.volume.label.len'] = 'int'  # has value: 00000000
    TYPELOOKUP['smb.volume.serial'] = 'bytes'  # has value: eff27040
    TYPELOOKUP['smb.volume_guid'] = 'chars'  # id, mostly uses utf8-chars, has value: 00000000000000000000000000000000
    TYPELOOKUP['smb.wct'] = 'int'  # has value: 07
    TYPELOOKUP['smb.file_size'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb.access.granted'] = '???'  # has value: 0000
    TYPELOOKUP['smb.open.action'] = '???'  # has value: 0200
    TYPELOOKUP['smb.server_fid'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.open.flags'] = '???'  # has value: 0000
    TYPELOOKUP['smb.access.desired'] = '???'  # has value: 4200
    TYPELOOKUP['smb.open.function'] = '???'  # has value: 1100
    TYPELOOKUP['smb.alloc_size'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.search_id'] = '???'  # has value: 0218
    TYPELOOKUP['smb.end_of_search'] = '???'  # has value: 0000
    TYPELOOKUP['smb.last_name_offset'] = '???'  # has value: 0000
    TYPELOOKUP['smb.next_entry_offset'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.file_index'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.ea.list_length'] = '???'  # has value: 29000000
    TYPELOOKUP['smb.short_file_name_len'] = '???'  # has value: 18
    TYPELOOKUP['smb.short_file'] = '???'  # has value: 54004f0052005400550052007e0031002e00540058005400
    TYPELOOKUP['smb.link_count'] = '???'  # has value: 01000000
    TYPELOOKUP['smb.delete_pending'] = '???'  # has value: 00
    TYPELOOKUP['smb.ea.list_length'] = '???'  # has value: 29000000
    TYPELOOKUP['smb.dir_name'] = '???'  # has value: 5c0074006500730074007300650061007200630068000000
    TYPELOOKUP['smb.create.smb.date'] = '???'  # has value: 1035
    TYPELOOKUP['smb.create.smb.time'] = '???'  # has value: 0074
    TYPELOOKUP['smb.access.smb.date'] = '???'  # has value: b234
    TYPELOOKUP['smb.access.smb.time'] = '???'  # has value: 0074
    TYPELOOKUP['smb.last_write.smb.date'] = '???'  # has value: 5134
    TYPELOOKUP['smb.last_write.smb.time'] = '???'  # has value: 0074
    TYPELOOKUP['smb.data_size'] = '???'  # has value: 07000000
    TYPELOOKUP['smb.maxcount'] = '???'  # has value: 0100
    TYPELOOKUP['smb.resume.key_len'] = '???'  # has value: 0000
    TYPELOOKUP['smb.count'] = '???'  # has value: 0100
    TYPELOOKUP['smb.data_len'] = '???'  # has value: 2b00
    TYPELOOKUP['smb.resume.server.cookie'] = '???'  # has value: 0200000100
    TYPELOOKUP['smb.resume.client.cookie'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.resume.find_id'] = '???'  # has value: ff
    TYPELOOKUP['smb.spi_loi'] = '???'  # has value: 0200
    TYPELOOKUP['smb.ea.flags'] = '???'  # has value: 00
    TYPELOOKUP['smb.ea.name_length'] = '???'  # has value: 05
    TYPELOOKUP['smb.ea.data_length'] = '???'  # has value: 0600
    TYPELOOKUP['smb.ea.name'] = '???'  # has value: 45414f4e4500
    TYPELOOKUP['smb.ea.data'] = '???'  # has value: 56414c554531
    TYPELOOKUP['smb.ea.flags'] = '???'  # has value: 00
    TYPELOOKUP['smb.ea.name_length'] = '???'  # has value: 08
    TYPELOOKUP['smb.ea.data_length'] = '???'  # has value: 0800
    TYPELOOKUP['smb.ea.name'] = '???'  # has value: 5345434f4e44454100
    TYPELOOKUP['smb.ea.data'] = '???'  # has value: 56616c756554776f
    TYPELOOKUP['smb.spi_loi'] = '???'  # has value: f203
    TYPELOOKUP['smb.replace'] = '???'  # has value: 01000000
    TYPELOOKUP['smb.root_dir_handle'] = '???'  # has value: 08400000
    TYPELOOKUP['smb.target_name_len'] = '???'  # has value: 28000000
    TYPELOOKUP[
        'smb.target_name'] = '???'  # has value: 66006e0075006d005f0074006500730074005f006e00650077005f00310038002e00740078007400
    TYPELOOKUP['smb.write.mode'] = '???'  # has value: 0000
    TYPELOOKUP['smb.marked_for_deletion'] = '???'  # has value: 01
    TYPELOOKUP['smb.mode'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.position'] = '???'  # has value: 40e2010000000000
    TYPELOOKUP['smb.disposition.delete_on_close'] = '???'  # has value: 00
    TYPELOOKUP['smb.attribute'] = '???'  # has value: 20000000
    TYPELOOKUP['smb.reparse_tag'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.compressed.file_size'] = '???'  # has value: 0700000000000000
    TYPELOOKUP['smb.compressed.format'] = '???'  # has value: 0000
    TYPELOOKUP['smb.compressed.unit_shift'] = '???'  # has value: 00
    TYPELOOKUP['smb.compressed.chunk_shift'] = '???'  # has value: 00
    TYPELOOKUP['smb.compressed.cluster_shift'] = '???'  # has value: 00
    TYPELOOKUP['smb.stream_name_len'] = '???'  # has value: 0e000000
    TYPELOOKUP['smb.stream_size'] = '???'  # has value: 0700000000000000
    TYPELOOKUP['smb.stream_name'] = '???'  # has value: 3a003a0024004400410054004100
    TYPELOOKUP['smb.alignment'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.quota.soft.default'] = '???'  # has value: ffffffffffffffff
    TYPELOOKUP['smb.quota.hard.default'] = '???'  # has value: ffffffffffffffff
    TYPELOOKUP['smb.quota.flags'] = '???'  # has value: 00
    TYPELOOKUP['smb.device.type'] = '???'  # has value: 07000000
    TYPELOOKUP['smb.device'] = '???'  # has value: 20010000
    TYPELOOKUP['smb.free_alloc_units'] = '???'  # has value: d5c70d0000000000
    TYPELOOKUP['smb.units'] = '???'  # has value: ef9f
    TYPELOOKUP['smb.bpu'] = '???'  # has value: 0002
    TYPELOOKUP['smb.blocksize'] = '???'  # has value: 0002
    TYPELOOKUP['smb.free_units'] = '???'  # has value: 1f37
    TYPELOOKUP['smb.fs_id'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.fs_units'] = '???'  # has value: fffb2700
    TYPELOOKUP['smb.avail.units'] = '???'  # has value: d5c70d00
    TYPELOOKUP['smb.volume.label'] = '???'  # has value: 430044005200490056004500
    TYPELOOKUP['smb.resume'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.create.file_id'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.nt.notify.action'] = '???'  # has value: 02000000
    TYPELOOKUP['smb.response_type'] = '???'  # has value: 01
    TYPELOOKUP['smb.sd.length'] = '???'  # has value: 00000000
    TYPELOOKUP['smb.word_parameters'] = '???'  # has value: 014060005300
    TYPELOOKUP['smb.search_count_max'] = '???'  # has value: 0200

    TYPELOOKUP['smb2.aid'] = '???'  # has value: 1d00040000000000
    TYPELOOKUP['smb2.allocation_size'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.boot_time'] = '???'  # has value: 6e1dcebeca85cc01
    TYPELOOKUP['smb2.buffer_code'] = '???'  # has value: 0900
    TYPELOOKUP['smb2.capabilities'] = '???'  # has value: 01000000
    TYPELOOKUP['smb2.chain_offset'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.channel'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.channel_info_length'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.channel_info_offset'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.channel_sequence'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.class'] = '???'  # has value: 09
    TYPELOOKUP['smb2.close.flags'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.cmd'] = '???'  # has value: 0500
    TYPELOOKUP['smb2.create.action'] = '???'  # has value: 01000000
    TYPELOOKUP['smb2.create.disposition'] = '???'  # has value: 01000000
    TYPELOOKUP['smb2.create.extrainfo'] = '???'  # has value: 2800000010000400000018001000000044486e5100000000000000...
    TYPELOOKUP['smb2.create.oplock'] = '???'  # has value: 09
    TYPELOOKUP['smb2.create.rep_flags'] = '???'  # has value: 09
    TYPELOOKUP['smb2.create.time'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.create_flags'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.credit.charge'] = '???'  # has value: 0100
    TYPELOOKUP['smb2.credits.granted'] = '???'  # has value: 0100
    TYPELOOKUP['smb2.credits.requested'] = '???'  # has value: 0100
    TYPELOOKUP['smb2.current_time'] = '???'  # has value: 1e3c4f571487cc01
    TYPELOOKUP['smb2.data_offset'] = '???'  # has value: 7000
    TYPELOOKUP['smb2.dialect'] = '???'  # has value: 0202
    TYPELOOKUP['smb2.eof'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.error.byte_count'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.error.context_count'] = '???'  # has value: 00
    TYPELOOKUP['smb2.error.data'] = '???'  # has value: 00
    TYPELOOKUP['smb2.error.reserved'] = '???'  # has value: 00
    TYPELOOKUP['smb2.fid'] = '???'  # has value: 25010000000100002d000000ffffffff
    TYPELOOKUP['smb2.file_attribute'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.file_attribute'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.file_index'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.file_index'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.file_info.infolevel'] = '???'  # has value: 00
    TYPELOOKUP['smb2.file_offset'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.file_standard_info'] = '???'  # has value: 001000000000000000000000000000000100000001000000
    TYPELOOKUP['smb2.filename'] = '???'  # has value: 31002e006a0070006700
    TYPELOOKUP['smb2.find.flags'] = '???'  # has value: 00
    TYPELOOKUP['smb2.find.flags'] = '???'  # has value: 00
    TYPELOOKUP['smb2.find.info_blob'] = '???'  # has value: 70000000000000009bda91a66e80cc01a...
    TYPELOOKUP['smb2.find.infolevel'] = '???'  # has value: 25
    TYPELOOKUP['smb2.find.infolevel'] = '???'  # has value: 25
    TYPELOOKUP['smb2.find.pattern'] = '???'  # has value: 2a00
    TYPELOOKUP['smb2.find.pattern'] = '???'  # has value: 2a00
    TYPELOOKUP['smb2.flags'] = '???'  # has value: 03000000
    TYPELOOKUP['smb2.fs_info.infolevel'] = '???'  # has value: 00
    TYPELOOKUP['smb2.getinfo_flags'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.getinfo_flags'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.getinfo_input_offset'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.getinfo_input_offset'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.getinfo_input_size'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.getinfo_input_size'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.getsetinfo_additional'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.getsetinfo_additional'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.header_len'] = '???'  # has value: 4000
    TYPELOOKUP['smb2.impersonation.level'] = '???'  # has value: 02000000
    TYPELOOKUP['smb2.ioctl.enumerate_snapshots.array_size'] = 'int_le'  # has value: 02000000
    TYPELOOKUP['smb2.ioctl.enumerate_snapshots.num_snapshots'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb2.ioctl.enumerate_snapshots.num_snapshots_returned'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb2.ioctl.flags'] = '???'  # has value: 01000000
    TYPELOOKUP['smb2.ioctl.function'] = 'enum'  # has value: a8000900
    TYPELOOKUP['smb2.ioctl.in'] = '???'  # has value: 14020000000000001000000000004d007300460074006500570064007300
    TYPELOOKUP['smb2.ioctl.out'] = '???'  # has value: 050002031000000064000000020000004c00000000000000010000000000...
    TYPELOOKUP['smb2.ioctl.shadow_copy.count'] = 'int_le'  # has value: 02000000
    TYPELOOKUP['smb2.ioctl.shadow_copy.num_labels'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb2.ioctl.shadow_copy.num_volumes'] = 'int_le'  # has value: 00000000
    TYPELOOKUP['smb2.last_access.time'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.last_change.time'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.last_write.time'] = '???'  # has value: 0000000000000000
    TYPELOOKUP['smb2.max_ioctl_in_size'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.max_ioctl_out_size'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.max_read_size'] = '???'  # has value: 00000100
    TYPELOOKUP['smb2.max_response_size'] = '???'  # has value: 50000000
    TYPELOOKUP['smb2.max_response_size'] = '???'  # has value: 58000000
    TYPELOOKUP['smb2.max_trans_size'] = '???'  # has value: 00000100
    TYPELOOKUP['smb2.max_write_size'] = '???'  # has value: 00000100
    TYPELOOKUP['smb2.min_count'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.msg_id'] = '???'  # has value: 3300000000000000
    TYPELOOKUP['smb2.negotiate_context.count'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.notify.flags'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.nt_status'] = '???'  # has value: 03010000
    TYPELOOKUP['smb2.olb.length'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.olb.length'] = '???'  # has value: 40000000
    TYPELOOKUP['smb2.olb.offset'] = '???'  # has value: 7800
    TYPELOOKUP['smb2.olb.offset'] = '???'  # has value: 80000000
    TYPELOOKUP['smb2.output_buffer_len'] = '???'  # has value: 20000000
    TYPELOOKUP['smb2.pid'] = '???'  # has value: fffe0000
    TYPELOOKUP['smb2.pid'] = '???'  # has value: fffe0000
    TYPELOOKUP['smb2.protocol_id'] = '???'  # has value: fe534d42
    TYPELOOKUP['smb2.read_flags'] = '???'  # has value: 00
    TYPELOOKUP['smb2.read_length'] = '???'  # has value: 6b000000
    TYPELOOKUP['smb2.read_padding'] = '???'  # has value: 50
    TYPELOOKUP['smb2.read_remaining'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.remaining_bytes'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.reserved'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.reserved'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.sec_mode'] = '???'  # has value: 01
    TYPELOOKUP['smb2.security_blob'] = '???'  # has value: 606a06062b0601050502a060305ea030302e06092...
    TYPELOOKUP['smb2.server_guid'] = '???'  # has value: ea9ec13c48364748b05d903d9c9e1136
    TYPELOOKUP['smb2.sesid'] = '???'  # has value: 0d00000c00040000
    TYPELOOKUP['smb2.session_flags'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.share_caps'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.share_flags'] = '???'  # has value: 00080000
    TYPELOOKUP['smb2.share_type'] = '???'  # has value: 01
    TYPELOOKUP['smb2.signature'] = '???'  # has value: 00000000000000000000000000000000
    TYPELOOKUP['smb2.tc.flags'] = '???'  # has value: 0000
    TYPELOOKUP['smb2.tid'] = '???'  # has value: 05000000
    TYPELOOKUP['smb2.tid'] = '???'  # has value: 05000000
    TYPELOOKUP['smb2.tree'] = '???'  # has value: 5c005c00460069006c0065007300650072007600650072005c0063006f006d006d...
    TYPELOOKUP['smb2.unknown'] = 'bytes'  # has value: 0716
    TYPELOOKUP['smb2.write.count'] = '???'  # has value: 74000000
    TYPELOOKUP['smb2.write.flags'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.write.remaining'] = '???'  # has value: 00000000
    TYPELOOKUP['smb2.write_length'] = '???'  # has value: 74000000
    TYPELOOKUP['smb2.fsctl.range_offset'] = '???'  # has value: b000000000000000
    TYPELOOKUP['smb2.fsctl.range_length'] = '???'  # has value: 001a000000000000


    # noinspection PyUnusedLocal
    @staticmethod
    def _hookGssapi(value, siblings) -> List[Tuple[str, str]]:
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
    def _hookAppendNetServerEnum2(value, siblings) -> None:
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
        # 'mailslot.name': ParsingConstants226._hookRemoveField,
        # 'mailslot.opcode': ParsingConstants226._hookRemoveField,
        # 'mailslot.priority': ParsingConstants226._hookRemoveField,
        # 'mailslot.class': ParsingConstants226._hookRemoveField,
        # 'mailslot.size': ParsingConstants226._hookRemoveField,
        # 'browser.command': ParsingConstants226._hookRemoveField,
        # 'browser.unused': ParsingConstants226._hookRemoveField,
        # 'browser.response_computer_name': ParsingConstants226._hookRemoveField,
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
    IGNORENONCOVERED = [ 'smb.fid', 'nbss' ]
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

