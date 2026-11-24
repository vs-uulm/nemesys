import unittest

from nemere.core.loader import SpecimenLoader
from nemere.core.pcap_importer import TRANSPORT_LAYER
from nemere.validation.dissectionHandler import DissectionHandler


class TestDissectionHandler(unittest.TestCase):
    PCAP = "data/maxdiff-fromOrig/dhcp_SMIA2011101X-filtered_maxdiff-100.pcap"

    def setUp(self):
        specimens = SpecimenLoader(TestDissectionHandler.PCAP, TRANSPORT_LAYER)
        dissectionHandler = DissectionHandler(specimens)
        self.dissectedMessages = dissectionHandler.create_dissected_messages()

        # check that we loaded the right PCAP
        self.assertEqual(self.dissectedMessages[0].frame.metadata['frame.time_epoch'], '1579076045.870289000')

    def test_framebytes_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].message.data.hex(), self.dissectedMessages[0].framebytes)

    def test_protocols_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].protocols, ['raw', 'ip', 'udp', 'dhcp'])

    def test_protocolname_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].protocolname, 'dhcp')

    def test_protocolbytes_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].protocolbytes, '01010600024891400000000000000000000000000000000000000000000c29c7525800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000638253633501013204c0a803550c026274370d011c02030f06770c2c2f1a792aff00000000000000000000000000000000000000000000000000000000000000')

    def test_protocollayer_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].protocollayer.name, self.dissectedMessages[0].protocolname)

    def test_flattendLayers_firstMessage(self):
        self.assertEqual(len(self.dissectedMessages[0].flattened_layers), 42)

    def test_getFieldNames_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].get_field_names(), [
            'dhcp.type',
            'dhcp.hw.type',
            'dhcp.hw.len',
            'dhcp.hops',
            'dhcp.id',
            'dhcp.secs',
            'dhcp.flags',
            'dhcp.ip.client',
            'dhcp.ip.your',
            'dhcp.ip.server',
            'dhcp.ip.relay',
            'dhcp.hw.mac_addr',
            'dhcp.hw.addr_padding',
            'dhcp.server',
            'dhcp.file',
            'dhcp.cookie',
            'dhcp.option.type',
            'dhcp.option.length',
            'dhcp.option.dhcp',
            'dhcp.option.type',
            'dhcp.option.length',
            'dhcp.option.requested_ip_address',
            'dhcp.option.type',
            'dhcp.option.length',
            'dhcp.option.hostname',
            'dhcp.option.type',
            'dhcp.option.length',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.request_list_item',
            'dhcp.option.end',
            'dhcp.option.padding'
        ])

    def test_getFieldSequence_firstMessage(self):
        self.assertEqual(self.dissectedMessages[0].get_field_sequence(), [
            ('dhcp.type', 1),
            ('dhcp.hw.type', 1),
            ('dhcp.hw.len', 1),
            ('dhcp.hops', 1),
            ('dhcp.id', 4),
            ('dhcp.secs', 2),
            ('dhcp.flags', 2),
            ('dhcp.ip.client', 4),
            ('dhcp.ip.your', 4),
            ('dhcp.ip.server', 4),
            ('dhcp.ip.relay', 4),
            ('dhcp.hw.mac_addr', 6),
            ('dhcp.hw.addr_padding', 10),
            ('dhcp.server', 64),
            ('dhcp.file', 128),
            ('dhcp.cookie', 4),
            ('dhcp.option.type', 1),
            ('dhcp.option.length', 1),
            ('dhcp.option.dhcp', 1),
            ('dhcp.option.type', 1),
            ('dhcp.option.length', 1),
            ('dhcp.option.requested_ip_address', 4),
            ('dhcp.option.type', 1),
            ('dhcp.option.length', 1),
            ('dhcp.option.hostname', 2),
            ('dhcp.option.type', 1),
            ('dhcp.option.length', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.request_list_item', 1),
            ('dhcp.option.end', 1),
            ('dhcp.option.padding', 31)
        ])

    def test_getFieldSequence_consistency_firstMessage(self):
        self.assertEqual(
            sum(length for name, length in self.dissectedMessages[0].get_field_sequence()),
            len(self.dissectedMessages[0].protocolbytes) / 2
        )

    def test_getTypeSequence_firstMessage(self):
        self.assertEqual(
            self.dissectedMessages[0].get_type_sequence(),(
                ('flags', 1),
                ('flags', 1),
                ('int', 1),
                ('int', 1),
                ('id', 4),
                ('int_le', 2),
                ('flags', 2),
                ('ipv4', 4),
                ('ipv4', 4),
                ('ipv4', 4),
                ('ipv4', 4),
                ('macaddr', 6),
                ('bytes', 10),
                ('chars', 64),
                ('chars', 128),
                ('id', 4),
                ('enum', 1),
                ('int', 1),
                ('enum', 1),
                ('enum', 1),
                ('int', 1),
                ('ipv4', 4),
                ('enum', 1),
                ('int', 1),
                ('chars', 2),
                ('enum', 1),
                ('int', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('enum', 1),
                ('pad', 31)
            )
        )

    def test_getValuesByName_firstMessage(self):
        self.assertEqual(
            self.dissectedMessages[0].get_values_by_name('dhcp.option.type'),
            ['35', '32', '0c', '37']
        )
        self.dissectedMessages[0].print_unknown_types()


if __name__ == '__main__':
    unittest.main()


