"""
Dissection Handler Module {orchestrator|validationPipeline} Coordination.

This module provides the central orchestration logic for parsing PCAP files through tshark and converting dissection results into validated message objects within the nemere framework.

Key Responsibilities:
    - Initialize TsharkParser with specimen data (PCAP loader integration)
    - Execute packet-level dissection across entire capture files
    - Apply validation hooks to handle field replacements and post-processing needs
    - Verify protocol stack completeness using FrameInspector coverage checks
    - Generate DissectedMessage objects for each successfully dissected frame

Core Workflow (_dissectTrace):
    1. Load specimens (PCAP data)
    2. Invoke TsharkParser.parse() to process all packets via streaming connection
    3. Suppress warnings for known false positives (e.g., field replacements, overlaps)
    4. Validate dissected frames against protocol stack expectations
    5. Raise DissectionInvalidError when byte coverage mismatches detected

Utility Methods:
    hideWarning(): Filter non-critical tshark warnings (known field replacements, overlaps)
    _dissectTrace(): Main orchestration entry point returning parsed Frame objects

Integration Points:
    - Works with SpecimenLoader for PCAP file ingestion
    - Produces DissectedMessage list consumed by downstream inference modules
    - Reports dissectionRuntime for performance monitoring
    - Handles cleanup via parser termination after completion

See Also:
    nemere.validation.tsharkParser.TsharkParser - Low-level JSON parsing and Frame construction
    nemere.validation.tsharkParser.FrameInspector - Validates protocol stack coverage completeness
    nemere.validation.dissectedMessage.DissectedMessage - Concrete message representation produced
"""

import warnings
from time import time
from typing import List

import IPython

import nemere
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import RAW_LAYER
from nemere.validation import DissectionInvalidError
from nemere.validation.dissection import Field
from nemere.validation.dissectedMessage import DissectedMessage, ParsedMessage
from nemere.validation.parsingConstants import ParsingConstants
from nemere.validation.tsharkParser import TsharkParser, FrameInspector, Frame, DissectionHealed, parsingConstants
from nemere.visualization.bcolors import WARNING, ENDC
from nemere.visualization.coloreDiff import colore_diff


class DissectionHandler:

    _dissected_message_cls = DissectedMessage
    _allow_raw_fallback = True

    def __init__(self, specimens: SpecimenLoader, interactive=False):
        self.interactive = interactive
        self.inspectors = None
        self.dissection_runtime: float | int = -1
        self.frames = None
        self.specimens = specimens
        self._dissect_trace()

    @staticmethod
    def hide_warning(warningMessage: Warning):
        KNOWN_REPLACE_FIELDS = [
            'eth.dst.lg', 'eth.lg', 'eth.dst.ig', 'eth.ig', 'eth.src.lg', 'eth.src.ig',
            'vlan.priority', 'vlan.dei', 'vlan.id',

            'udp.payload', 'ntp.flags.li', 'ntp.flags.vn', 'ntp.flags.mode', 'ip.dsfield.dscp', 'ip.dsfield.ecn',
            'ip.flags', 'ip.flags.rb', 'ip.flags.df', 'ip.flags.mf', 'ip.frag_offset',

            'dhcp.fqdn.mbz', 'dhcp.fqdn.n', 'dhcp.fqdn.e', 'dhcp.fqdn.o', 'dhcp.fqdn.s', 'dhcp.flags.reserved',
            'dhcp.flags.bc',

            'dns.flags.z',
            'dns.flags.authenticated',
            'dns.flags.checkdisable',
            'dns.flags.rcode',
            'dns.flags.response',
            'dns.flags.opcode',
            'dns.flags.authoritative',
            'dns.flags.truncated',
            'dns.flags.recdesired',
            'dns.flags.recavail',
            'dns.flags.z',
            'dns.resp.z.do',
            'dns.resp.z.reserved',
            'dns.nsec3.flags.opt_out',

            'nbns.flags.response',
            'nbns.flags.opcode',
            'nbns.flags.authoritative',
            'nbns.flags.truncated',
            'nbns.flags.recdesired',
            'nbns.flags.recavail',
            'nbns.flags.broadcast',
            'nbns.flags.rcode',
            'nbns.nb_flags.group',
            'nbns.nb_flags.ont',

            'tcp.payload', 'tcp.flags',
            'tcp.flags.res',
            'tcp.flags.ae',
            'tcp.flags.cwr',
            'tcp.flags.ece',
            'tcp.flags.urg',
            'tcp.flags.ack',
            'tcp.flags.push',
            'tcp.flags.reset',
            'tcp.flags.syn',
            'tcp.flags.fin',

            'smb.flags.response',
            'smb.flags.notify',
            'smb.flags.oplock',
            'smb.flags.canon',
            'smb.flags.caseless',
            'smb.flags.receive_buffer',
            'smb.flags.lock',
            'smb.server_cap.raw_mode',
            'smb.server_cap.mpx_mode',
            'smb.server_cap.unicode',
            'smb.server_cap.large_files',
            'smb.server_cap.nt_smbs',
            'smb.server_cap.rpc_remote_apis',
            'smb.server_cap.nt_status',
            'smb.server_cap.level_2_oplocks',
            'smb.server_cap.lock_and_read',
            'smb.server_cap.nt_find',
            'smb.server_cap.dfs',
            'smb.server_cap.infolevel_passthru',
            'smb.server_cap.large_readx',
            'smb.server_cap.large_writex',
            'smb.server_cap.lwio',
            'smb.server_cap.unix',
            'smb.server_cap.compressed_data',
            'smb.server_cap.dynamic_reauth',
            'smb.server_cap.extended_security',
            'smb.flags2.string',
            'smb.flags2.nt_error',
            'smb.flags2.roe',
            'smb.flags2.dfs',
            'smb.flags2.esn',
            'smb.flags2.reparse_path',
            'smb.flags2.long_names_used',
            'smb.flags2.sec_sig_required',
            'smb.flags2.compressed',
            'smb.flags2.sec_sig',
            'smb.flags2.ea',
            'smb.flags2.long_names_allowed',
            'smb.sm.mode',
            'smb.sm.password',
            'smb.sm.signatures',
            'smb.sm.sig_required',
            'smb.sm.mode',
            'smb.sm.password',
            'smb.sm.signatures',
            'smb.sm.sig_required',
            'smb.sm.mode',
            'smb.sm.password',
            'smb.sm.signatures',
            'smb.sm.sig_required',
            'smb.setup.action.guest',
            'smb.connect.support.search',
            'smb.connect.support.dfs',
            'smb.connect.support.cscmask',
            'smb.connect.support.uniqfilename',
            'smb.connect.support.extendedsig',
            'smb.lock.type.large',
            'smb.lock.type.cancel',
            'smb.lock.type.change',
            'smb.lock.type.oplock_release',
            'smb.lock.type.shared',
            'smb.connect.flags.dtid',
            'smb.connect.flags.extendedsig',
            'smb.connect.flags.extendedresp',
            'smb.access.read',
            'smb.access.write',
            'smb.access.append',
            'smb.access.read_ea',
            'smb.access.write_ea',
            'smb.access.execute',
            'smb.access.delete_child',
            'smb.access.read_attributes',
            'smb.access.write_attributes',
            'smb.access.delete',
            'smb.access.read_control',
            'smb.access.write_dac',
            'smb.access.write_owner',
            'smb.access.synchronize',
            'smb.access.system_security',
            'smb.access.maximum_allowed',
            'smb.access.generic_all',
            'smb.access.generic_execute',
            'smb.access.generic_write',
            'smb.access.generic_read',
            'smb.transaction.flags.owt',
            'smb.transaction.flags.dtid',

            'smb.nt.create.oplock',
            'smb.nt.create.batch_oplock',
            'smb.nt.create.dir',
            'smb.nt.create.ext',
            'smb.file_attribute.read_only',
            'smb.file_attribute.hidden',
            'smb.file_attribute.system',
            'smb.file_attribute.volume',
            'smb.file_attribute.directory',
            'smb.file_attribute.archive',
            'smb.file_attribute.device',
            'smb.file_attribute.normal',
            'smb.file_attribute.temporary',
            'smb.file_attribute.sparse',
            'smb.file_attribute.reparse',
            'smb.file_attribute.compressed',
            'smb.file_attribute.offline',
            'smb.file_attribute.not_content_indexed',
            'smb.file_attribute.encrypted',
            'smb.share.access.read',
            'smb.share.access.write',
            'smb.share.access.delete',
            'smb.nt.create_options.directory',
            'smb.nt.create_options.write_through',
            'smb.nt.create_options.sequential_only',
            'smb.nt.create_options.intermediate_buffering',
            'smb.nt.create_options.sync_io_alert',
            'smb.nt.create_options.sync_io_nonalert',
            'smb.nt.create_options.non_directory',
            'smb.nt.create_options.create_tree_connection',
            'smb.nt.create_options.complete_if_oplocked',
            'smb.nt.create_options.no_ea_knowledge',
            'smb.nt.create_options.eight_dot_three_only',
            'smb.nt.create_options.random_access',
            'smb.nt.create_options.delete_on_close',
            'smb.nt.create_options.open_by_fileid',
            'smb.nt.create_options.backup_intent',
            'smb.nt.create_options.no_compression',
            'smb.nt.create_options.reserve_opfilter',
            'smb.nt.create_options.open_reparse_point',
            'smb.nt.create_options.open_no_recall',
            'smb.nt.create_options.open_for_free_space_query',
            'smb.security.flags.context_tracking',
            'smb.security.flags.effective_only',

            'smb2.flags.response',
            'smb2.flags.async',
            'smb2.flags.chained',
            'smb2.flags.signature',
            'smb2.flags.priority_mask',
            'smb2.flags.dfs',
            'smb2.flags.replay',
            'smb2.buffer_code.length',
            'smb2.buffer_code.dynamic',
            'smb2.sec_mode.sign_enabled',
            'smb2.sec_mode.sign_required',
            'smb2.capabilities.dfs',
            'smb2.capabilities.leasing',
            'smb2.capabilities.large_mtu',
            'smb2.capabilities.multi_channel',
            'smb2.capabilities.persistent_handles',
            'smb2.capabilities.directory_leasing',
            'smb2.capabilities.encryption',

            'browser.server_type.workstation',
            'browser.server_type.server',
            'browser.server_type.sql',
            'browser.server_type.domain_controller',
            'browser.server_type.backup_controller',
            'browser.server_type.time',
            'browser.server_type.apple',
            'browser.server_type.novell',
            'browser.server_type.member',
            'browser.server_type.print',
            'browser.server_type.dialin',
            'browser.server_type.xenix',
            'browser.server_type.ntw',
            'browser.server_type.wfw',
            'browser.server_type.nts',
            'browser.server_type.browser.potential',
            'browser.server_type.browser.backup',
            'browser.server_type.browser.master',
            'browser.server_type.browser.domain_master',
            'browser.server_type.osf',
            'browser.server_type.vms',
            'browser.server_type.w95',
            'browser.server_type.dfs',
            'browser.server_type.local',
            'browser.server_type.domainenum',

            'nbdgm.next',
            'nbdgm.first',
            'nbdgm.node_type',

        ]
        # "Replacing 0 by 23 in field ntp.flags.li"
        return (str(warningMessage).startswith("Replacing") and
                any(str(warningMessage).endswith(field) for field in KNOWN_REPLACE_FIELDS))

    def _dissect_trace(self) -> List[Frame]:
        st = time()
        tsharkparser = TsharkParser(self.specimens, self.interactive)
        self.dissection_runtime = time() - st

        # parsingConstants: ParsingConstants = ParsedMessage.getCompatibleConstants()
        with warnings.catch_warnings(
                record=True) as allWarns:  # , category=nemere.validation.tsharkParser.DissectionBroken
            warnings.simplefilter("always")
            tsharkparser.parse()
            self.frames = tsharkparser.frames
            for warn in allWarns:
                # check which warnings should be suppressed
                if isinstance(warn.message, nemere.validation.tsharkParser.DissectionBroken):
                    fieldName = str(warn.message).rsplit(sep=": ", maxsplit=1)[-1][:-1]
                    if fieldName not in parsingConstants.PSEUDOFIELDS and not fieldName.startswith('_ws.'):  # '_ws.expert.'
                        print(warn.message)
                elif not DissectionHandler.hide_warning(warn.message):
                    print(warn.message)
                    
        # validate correct dissection with FrameInspector
        with (warnings.catch_warnings(record=True) as allWarns):
            warnings.simplefilter("always")
            self.inspectors: List[FrameInspector] = [FrameInspector(frame) for frame in self.frames]
            for warn in allWarns:
                overlappingFields = [['udp.payload', 'udp'], ['tcp.payload', 'tcp'], ['eth.fcs', 'eth']]
                knownOverlaps = (f"End of subfield {field} is after layer {layer} end" in str(warn.message)
                                 for field, layer in overlappingFields)
                if any(knownOverlaps):
                    continue
                if isinstance(warn.message, DissectionHealed):
                    continue
                print(f"FrameInspector {WARNING}Warning{ENDC}:", warn.message)

        return self.frames

    def create_dissected_messages(self) -> List[DissectedMessage]:
        """
        Returns a list of dissected message objects representing parsed protocol data from network trace frames.

        Each element in the returned list is an instance containing parsed fields extracted according to
        the configured protocol parsers. The message objects include structured field values with appropriate
        type annotations and may contain additional metadata about parsing status or frame information.

        The order of items follows the sequence of processed input frames, preserving the original capture
        timing relationships between related messages in a single trace session.

        The functions workflow is:
        - Iterate over parsed frames and associated RawMessage objects
        - Construct DissectedMessage instances for each frame at specified layer depth
        - Apply hook transformations to handle fields requiring special processing
        - Validate dissectedBytes match protocolbytes via coloreDiff helper
        - Collect errors in user-friendly format for debugging and adding hitherto unsupported protocols, message types, and fields

        :return:
            List[dissectedMessage]: Collection of parsed message objects where each object represents
            a successfully dissected protocol frame with extracted fields mapped to their logical names
        """
        dissectedMessages = list()
        CONSTANTS_CLASS: ParsingConstants = ParsedMessage.get_compatible_constants()

        with (warnings.catch_warnings(record=True) as allWarns):
            warnings.simplefilter("always")

            for frame, (extracted_message, raw_message) in zip(self.frames, self.specimens.message_pool.items()):
                dissection = type(self)._dissected_message_cls(frame, raw_message, self.specimens.layer)

                # fix broken dissections, e.g., 'dhcp.option.value'
                layercopy = dissection.flattened_layers.copy()
                for field in layercopy:
                    if field.name in CONSTANTS_CLASS.hooks:
                        hook = CONSTANTS_CLASS.hooks[field.name]
                        fieldindex = dissection.flattened_layers.index(field)
                        dissection.flattened_layers.pop(fieldindex)
                        for hookfield in reversed(hook(field)):
                            dissection.flattened_layers.insert(fieldindex, hookfield)

                # Check consistency: dissected fields vs. dissected layer bytes
                dissectedBytes = "".join(field.raw for field in dissection.flattened_layers)
                if not dissectedBytes == dissection.protocolbytes:
                    if self.specimens.layer == RAW_LAYER and type(self)._allow_raw_fallback:
                        # For raw layer, if dissections are incomplete or impossible (e.g. random PCAPs),
                        # fall back to treating the frame as a single raw data field.
                        dissection.flattened_layers = [
                            Field(
                                name='data.data',
                                interpretation=None,
                                subfields=None,
                                supplement=None,
                                raw=frame.raw,
                                offset=0,
                                length=len(frame.raw) // 2,
                                value3=0,
                                value4=0
                            )
                        ]
                        dissectedBytes = dissection.protocolbytes
                    else:
                        # Search for fields healed by hooks:
                        #   filteredMsgs = list(
                        #       filter(lambda d: any(sf.name == 'unknown' for sf in d.flattendLayers), dissectedMessages))

                        errormessage = f"""
The byte values of the dissected frame {frame.number} do not match the raw message.

--- Dissected vs. raw protocol bytes for {dissection.protocolname}:
"""
                        errormessage += "\n---\n".join(colore_diff(dissectedBytes, dissection.protocolbytes))
                        print(errormessage)
                        if self.interactive:
                            IPython.embed()
                        raise DissectionInvalidError(errormessage, offending_frame=frame)

                # Cross-boundary consistency: dissected layer bytes must match the message payload
                # extracted by PCAPImporter/SpecimenLoader (prevents silent layer-selection drift).
                self._validate_extracted_payload(extracted_message, dissection, frame)

                # Contiguous offset partition check: catch overlapping fields, gaps, or wrong lengths.
                expected_offset = dissection.protocollayer.offset
                for field in dissection.flattened_layers:
                    if field.offset != expected_offset or len(field.raw) != field.length * 2:
                        errormessage = (
                            f"Non-contiguous or mismatched field '{field.name}' in frame {frame.number} "
                            f"(protocol '{dissection.protocolname}'): expected offset {expected_offset}, "
                            f"got offset={field.offset}, length={field.length}, raw_bytes={len(field.raw) // 2}."
                        )
                        print(errormessage)
                        if self.interactive:
                            IPython.embed()
                        raise DissectionInvalidError(errormessage, offending_frame=frame)
                    expected_offset += field.length
                expected_end = dissection.protocollayer.offset + len(dissection.protocolbytes) // 2
                if expected_offset != expected_end:
                    errormessage = (
                        f"Flattened fields in frame {frame.number} (protocol '{dissection.protocolname}') "
                        f"end at offset {expected_offset}, expected {expected_end}."
                    )
                    print(errormessage)
                    if self.interactive:
                        IPython.embed()
                    raise DissectionInvalidError(errormessage, offending_frame=frame)

                dissectedMessages.append(dissection)

        return dissectedMessages

    def _validate_extracted_payload(self, extracted_message, dissection: DissectedMessage, frame: Frame) -> None:
        """Verify that ``dissection.protocolbytes`` matches ``extracted_message.data``."""
        expected_hex = extracted_message.data.hex()
        if (
            self.specimens.layer == RAW_LAYER
            and dissection.protocols
            and 'radiotap' in dissection.protocols
            and dissection.protocollayer.offset > 0
        ):
            expected_hex = extracted_message.data[dissection.protocollayer.offset:].hex()
        if dissection.protocolbytes != expected_hex:
            errormessage = (
                f"Extracted message payload ({len(expected_hex) // 2} bytes) does not match "
                f"dissected layer '{dissection.protocolname}' ({len(dissection.protocolbytes) // 2} bytes) "
                f"in frame {frame.number} (layer={self.specimens.layer}, protocols={dissection.protocols}).\n"
                + "\n---\n".join(colore_diff(dissection.protocolbytes, expected_hex))
            )
            print(errormessage)
            if self.interactive:
                IPython.embed()
            raise DissectionInvalidError(errormessage, offending_frame=frame)
