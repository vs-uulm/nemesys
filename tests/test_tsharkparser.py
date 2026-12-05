import unittest
import warnings
from collections import OrderedDict
from unittest.mock import Mock, patch, PropertyMock
from packaging.version import Version

from nemere.validation.tsharkParser import (
    TsharkParser, TsharkOneshot, Frame, Layer, Field, OffsetMap,
    DissectionHealed, DissectionInconclusive, DissectionBroken
)
from nemere.validation import DissectionInvalidError
from nemere.core.message import AbstractMessage
from nemere.core.message import RawMessage

from nemere.core.loader import SpecimenLoader


class TestTsharkParser(unittest.TestCase):
    def setUp(self):
        self.dummy_hex_bytes = "abcdef123456"
        self.dummy_bytes = bytes.fromhex(self.dummy_hex_bytes)
        backtothefuture = 1445428800.0

        # Mock the SpecimenLoader
        self.mock_specimens = Mock(spec=SpecimenLoader)
        self.mock_specimens.pcap_file_name = "mock_trace.pcap"
        self.mock_specimens.message_pool = OrderedDict({
            AbstractMessage(self.dummy_bytes, date=backtothefuture): RawMessage(self.dummy_bytes, date=backtothefuture)
        })

        # Mock the TsharkOneshot
        self.mock_tshark = Mock(spec=TsharkOneshot)
        self.mock_tshark.readfile.return_value = '[{"_source": {"layers": {}}}]'

        type(self.mock_tshark).version = PropertyMock(return_value=Version("4.2.2"))

        # Dummy Frame
        self.dummy_frame = Frame(
            raw=self.dummy_hex_bytes,
            protocol_stack=["eth", "ip", "tcp"],
            metadata={"frame.len": "12", "frame.number": "1", "frame.time_epoch": f"{backtothefuture}"},
            layers=[],
            json=[]
        )

        self.test_nbns_layer = [
            ('nbns.id_raw', ['97b5', 28, 2, 0, 5]),
            ('nbns.id', '0x97b5'),
            ('nbns.flags_raw', ['8500', 30, 2, 0, 5]),
            ('nbns.flags', '0x8500'),
            ('nbns.flags_tree', [
                ('nbns.flags.response_raw', ['1', 30, 2, 32768, 2]),
                ('nbns.flags.response', '1'),
                ('nbns.flags.opcode_raw', ['0', 30, 2, 30720, 5]),
                ('nbns.flags.opcode', '0'),
            ])
        ]

        self.dummy_field_list = [
            Field(name='nbns.id', interpretation='0x97b5', subfields=None, supplement=None, raw='97b5', offset=28, length=2, value3=0, value4=5),
            Field(name='nbns.flags', interpretation='0x8500', subfields=[
                Field(name='nbns.flags.response', interpretation='1', subfields=None, supplement=None, raw='1', offset=30, length=2, value3=32768, value4=2),
                Field(name='nbns.flags.opcode', interpretation='0', subfields=None, supplement=None, raw='0', offset=30, length=2, value3=30720, value4=5)
            ], supplement=None, raw='8500', offset=30, length=2, value3=0, value4=5)]

    @patch('nemere.validation.tsharkParser.TsharkOneshot', autospec=True)
    def test_init(self, MockTsharkOneshot):
        MockTsharkOneshot.return_value = self.mock_tshark
        parser = TsharkParser(self.mock_specimens)

        # Verify initialization
        self.assertEqual(parser.specimens, self.mock_specimens)
        self.assertEqual(parser.tshark, self.mock_tshark)
        self.assertIsInstance(parser.dissectjson, list)

    @patch('nemere.validation.tsharkParser.TsharkOneshot', autospec=True)
    def test_parse_success(self, MockTsharkOneshot):
        MockTsharkOneshot.return_value = self.mock_tshark
        self.mock_tshark.readfile.return_value = '[{"_source": {"layers": {"frame": "frame data"}}}]'
        parser = TsharkParser(self.mock_specimens)

        # Mock parseFrame method
        with patch.object(TsharkParser, 'parse_frame', return_value=self.dummy_frame) as mock_parse_frame:
            parser.parse()

            # Ensure parseFrame was called
            mock_parse_frame.assert_called_once()

            # Check that a frame was added
            self.assertEqual(parser.frames, [self.dummy_frame])

    def test_parse_frame_invalid_json(self):
        invalid_json = [("_source", [('layers', []),], ), ]
        with self.assertRaises(DissectionInvalidError):
            TsharkParser.parse_frame(invalid_json)

    def test_parse_frame_success(self):
        dummy_length = len(self.dummy_hex_bytes) / 2
        valid_json = [("_source", [('layers',
                                    [
                                        ('frame_raw', [self.dummy_hex_bytes, 0, dummy_length, 0, 0]),
                                        ('frame', [
                                            ('frame.protocols', 'raw:ip:udp:nbns'),
                                            ('frame.len', dummy_length),
                                            ('frame.number', '1'),
                                            ('frame.time_epoch', '1445428800.0'),
                                        ],),
                                        ('raw_raw', [self.dummy_hex_bytes, 0, dummy_length, 0, 0]),
                                        ('raw', 'Raw packet data'),
                                        ('ip_raw', [self.dummy_hex_bytes, 0, dummy_length, 0, 0]),
                                        ('ip', "IP packet data"),
                                    ],),],),]
        parsedFrame = TsharkParser.parse_frame(valid_json)
        self.assertIsInstance(parsedFrame, Frame)

    def test_parse_frame_success_tshark_460_format(self):
        """Verify parsing of tshark >= 4.6.0 JSON (6-element *_raw arrays and ISO-8601 frame.time_epoch)."""
        from nemere.validation.parsingConstants import ParsingConstants460

        dummy_length = len(self.dummy_hex_bytes) // 2
        valid_json_460 = [("_source", [('layers',
                                        [
                                            ('frame_raw', [self.dummy_hex_bytes, 0, dummy_length, 0, 1, 0]),
                                            ('frame', [
                                                ('frame.protocols', 'raw:ip:udp:nbns'),
                                                ('frame.len', str(dummy_length)),
                                                ('frame.number', '1'),
                                                ('frame.time_epoch', '2020-01-15T08:14:05.870289000Z'),
                                            ]),
                                            ('raw_raw', [self.dummy_hex_bytes, 0, dummy_length, 0, 1, 0]),
                                            ('raw', 'Raw packet data'),
                                            ('ip_raw', [self.dummy_hex_bytes, 0, dummy_length, 0, 1, None]),
                                            ('ip', "IP packet data"),
                                        ])])]
        parsedFrame = TsharkParser.parse_frame(valid_json_460, ParsingConstants460())
        self.assertIsInstance(parsedFrame, Frame)
        self.assertEqual(len(parsedFrame.layers), 2)
        self.assertEqual(parsedFrame.layers[0].data_source_idx, 0)
        self.assertIsNone(parsedFrame.layers[1].data_source_idx)
        self.assertEqual(parsedFrame.metadata['frame.time_epoch'], '1579076045.870289000')
        self.assertAlmostEqual(parsedFrame.epoch, 1579076045.870289)

    def test_get_element_by_name(self):
        json_data = [("key1", "value1"), ("key2", "value2"), ("key1", "value3")]
        result = TsharkParser._get_element_by_name(json_data, "key1")
        self.assertEqual(result, ["value1", "value3"])

    def test_unwrap_list_of_single_list(self):
        nested_list = [[[[1], [2], [3]]]]
        result = TsharkParser._unwrap_list_of_single_list(nested_list)
        self.assertEqual(result, nested_list[0][0])

    def test_unwrap_list_of_single_list_notapplicable(self):
        nested_list = [[1, 2], [3]]
        result = TsharkParser._unwrap_list_of_single_list(nested_list)
        self.assertEqual(result, nested_list)

    def test_extract_frame_raw_valid(self):
        layers_value = [("frame_raw", ["raw_data"])]
        result = TsharkParser._extract_frame_raw(layers_value)
        self.assertEqual(result, "raw_data")

    def test_extract_frame_raw_invalid(self):
        layers_value = [("frame_raw", [1])]
        with self.assertRaises(DissectionInvalidError):
            TsharkParser._extract_frame_raw(layers_value)

    def test_extract_frame_meta_valid(self):
        layers_value = [("frame", [
            ('frame.protocols', 'raw:ip:udp:nbns'),
            ('frame.len', '2'),
            ('frame.number', '1'),
        ])]
        result = TsharkParser._extract_frame_meta(layers_value)
        self.assertEqual(result, {'frame.protocols': 'raw:ip:udp:nbns', 'frame.len': '2', 'frame.number': '1'})

    def test_extract_frame_meta_invalid(self):
        layers_value = [("noframe", ["frame meta data"])]
        with self.assertRaises(DissectionInvalidError):
            TsharkParser._extract_frame_meta(layers_value)

    def test_extract_protocol_stack(self):
        layers_value = [("frame", ("frame.protocols", "eth:ip:tcp"))]
        result = TsharkParser._extract_protocol_stack(layers_value)
        self.assertEqual(result, ["eth", "ip", "tcp"])

    def test_extract_protocol_stack_invalid(self):
        layers_value = [("frame", ("frame.protocols", []))]
        with self.assertRaises(DissectionInvalidError):
            TsharkParser._extract_protocol_stack(layers_value)

    def test_extract_layers(self):
        layers_value = [("frame_raw", ["raw_data"]), ("ip_raw", ["raw_data"])]
        result = TsharkParser._extract_layers(layers_value)
        self.assertEqual(result, [layers_value[1]])

    def test_isRawFieldWithGreaterOffset(self):
        mock_field_base = ['offset', 20]
        mock_field_greaterOffset = ['offset', 22]
        mock_field_sameOffset = ['offset', 20]

        # case for True
        result = TsharkParser._is_raw_field_with_greater_offset('dummy_raw', mock_field_greaterOffset, mock_field_base)
        self.assertTrue(result)

        # case for False
        result = TsharkParser._is_raw_field_with_greater_offset('dummy_raw', mock_field_sameOffset, mock_field_base)
        self.assertFalse(result)

    def test_groupLayerStructure(self):
        self.assertIsNone(TsharkParser._group_layer_structure(None))

        test_udp_layer = [
            ('udp.srcport_raw', ['0089', 20, 2, 0, 5]),
            ('udp.srcport', '137'),
            ('udp.dstport_raw', ['0089', 22, 2, 0, 5]),
            ('udp.dstport', '137'),
            ('udp.port_raw', ['0089', 20, 2, 0, 5]),
            ('udp.port', '137'),
            ('udp.port_raw', ['0089', 22, 2, 0, 5]),
            ('udp.port', '137'),
            ('udp.length_raw', ['0046', 24, 2, 0, 5]),
            ('udp.length', '70'),
            ('udp.checksum_raw', ['fd08', 26, 2, 0, 5]),
            ('udp.checksum', '0xfd08'),
            ('udp.checksum.status', '2'),
        ]
        reference_udp_output = [
            [('udp.srcport_raw', ['0089', 20, 2, 0, 5]), ('udp.srcport', '137')],
            [('udp.dstport_raw', ['0089', 22, 2, 0, 5]), ('udp.dstport', '137')],
            [('udp.port_raw', ['0089', 20, 2, 0, 5]), ('udp.port', '137')],
            [('udp.port_raw', ['0089', 22, 2, 0, 5]), ('udp.port', '137')],
            [('udp.length_raw', ['0046', 24, 2, 0, 5]), ('udp.length', '70')],
            [('udp.checksum_raw', ['fd08', 26, 2, 0, 5]), ('udp.checksum', '0xfd08')],
            [('udp.checksum.status', '2')]
        ]
        reference_nbns_output = [
            [('nbns.id_raw', ['97b5', 28, 2, 0, 5]), ('nbns.id', '0x97b5')],
            [('nbns.flags_raw', ['8500', 30, 2, 0, 5]),
             ('nbns.flags', '0x8500'),
             ('nbns.flags_tree',
                [('nbns.flags.response_raw', ['1', 30, 2, 32768, 2]),
                 ('nbns.flags.response', '1'),
                 ('nbns.flags.opcode_raw', ['0', 30, 2, 30720, 5]),
                 ('nbns.flags.opcode', '0')])]]

        grouped_udp_layer = TsharkParser._group_layer_structure(test_udp_layer)
        self.assertEqual(grouped_udp_layer, reference_udp_output)

        grouped_nbns_layer = TsharkParser._group_layer_structure(self.test_nbns_layer)
        self.assertEqual(grouped_nbns_layer, reference_nbns_output)

    def test_first_offset_valid_group(self):
        group = [
            ("field1", ["data", 10, "val", "other", "info"]),
            ("field2_raw", ["data", 5, "val", "other", "info"]),
        ]
        result = TsharkParser._first_offset_in_group(group)
        self.assertEqual(result, 5)  # Lowest valid offset is 5

    def test_first_offset_valid_string_offset(self):
        group = [
            ("field1_raw", ["data", "15", "val", "other", "info"]),
        ]
        result = TsharkParser._first_offset_in_group(group)
        self.assertEqual(result, 15)  # Valid offset converted from string

    def test_first_offset_no_group(self):
        group = [
            ("field1", ["data", "not-a-number", "val", "other", "info"]),
        ]
        self.assertIsNone(TsharkParser._first_offset_in_group(group))

    def test_first_offset_invalid_group(self):
        group = [
            ("field1_raw", ["data", "not-a-number", "val", "other", "info"]),
        ]
        with self.assertRaises(ValueError):
            TsharkParser._first_offset_in_group(group)

    def test_first_offset_empty_group(self):
        group = []
        self.assertIsNone(TsharkParser._first_offset_in_group(group))

    def test_field_basename(self):
        name = "dns.qry.name_raw"
        self.assertEqual(TsharkParser._field_basename(name), "dns.qry.name")

        name = "dns.qry.name_tree"
        self.assertEqual(TsharkParser._field_basename(name), "dns.qry.name")

        name = "dns.qry.name"
        self.assertEqual(TsharkParser._field_basename(name), "dns.qry.name")

    def test_parseLayerStructure(self):
        result = TsharkParser._parse_layer_structure(self.test_nbns_layer)
        self.assertEqual(result, self.dummy_field_list)

    def test_isTopLevelProtocolStructure(self):
        layer = [("layer1",), ("layer2",)]
        result = TsharkParser._is_top_level_protocol_structure(layer)
        self.assertTrue(result)

        layer = [("layer1",), (3,)]
        result = TsharkParser._is_top_level_protocol_structure(layer)
        self.assertFalse(result)

    def test_isRecordFieldStructure(self):
        layer = [("layer1", [("sublayer11",)]), ("layer2", [("sublayer21",)])]
        result = TsharkParser._is_record_field_structure(layer)
        self.assertTrue(result)

        layer = [("layer1", [("sublayer11",)]), (3, [])]
        result = TsharkParser._is_record_field_structure(layer)
        self.assertFalse(result)

    def test_isIgnoreField(self):
        self.assertTrue(TsharkParser._is_ignore_field('_ws.expert.'))
        self.assertFalse(TsharkParser._is_ignore_field('ip'))

    def test_constructAndAppendLayer(self):
        fields = []
        TsharkParser._construct_and_append_layer(
            fields, 'dummy.field', ['abcd', 0, 2, 0, 0],
            'dummy interpretation', self.test_nbns_layer, "")

        reference_result = [
            Field(name='dummy.field', raw='abcd', offset=0, length=2, value3=0, value4=0,
                  interpretation='dummy interpretation', subfields=self.dummy_field_list, supplement=None)
        ]
        self.assertEqual(fields, reference_result)

    def test_fix_broken_raw_values(self):
        frame = Frame(
            raw="abcdef",
            protocol_stack=[],
            metadata={"frame.len": "6"},
            layers=[],
            json=[]
        )
        TsharkParser.fix_broken_raw_values(frame)
        # No exception should be raised for empty layers


class TestSuperRaw(unittest.TestCase):
    def setUp(self):
        # Example data setup
        self.frame_with_raw = Frame(
            raw="frame_raw_data",
            protocol_stack=["eth", "ip", "tcp"],
            metadata={"frame.len": "100", "frame.number": "1"},
            layers=[],
            json=[]
        )

        self.frame_without_raw = Frame(
            raw=None,
            protocol_stack=["eth", "ip", "udp"],
            metadata={"frame.len": "150", "frame.number": "2"},
            layers=[],
            json=[]
        )

        self.valid_field_layer = Field(
            name="field1",
            interpretation=None,
            subfields=None,
            supplement=None,
            raw="field_raw_data",
            offset=0,
            length=10,
            value3=3,
            value4=4
        )

        self.invalid_field_layer = Field(
            name="field2",
            interpretation=None,
            subfields=None,
            supplement=None,
            raw=None,
            offset=0,
            length=10,
            value3=3,
            value4=4
        )

        self.valid_subfield = Field(
            name="field3",
            interpretation=None,
            subfields=[self.valid_field_layer],
            supplement=None,
            raw=None,
            offset=0,
            length=10,
            value3=3,
            value4=4
        )
        self.valid_subfield.parent = self.valid_field_layer

        self.valid_layer = Layer(
            name="layer1",
            interpretation=None,
            subfields=None,
            supplement=None
        )

        self.invalid_layer = Layer(
            name="layer2",
            interpretation=None,
            subfields=None,
            supplement=None
        )

    def test_super_raw_with_frame_with_raw(self):
        # Positive test for a valid Frame with raw data
        result = TsharkParser._super_raw(self.frame_with_raw)
        self.assertEqual(result, self.frame_with_raw)

    def test_super_raw_with_frame_without_raw(self):
        # Negative test for a Frame without raw data
        with self.assertRaises(ValueError) as context:
            TsharkParser._super_raw(self.frame_without_raw)
        self.assertIn("No raw value present in frame", str(context.exception))

    def test_super_raw_with_valid_field_layer(self):
        # Positive test for a valid Field Layer with raw data
        result = TsharkParser._super_raw(self.valid_field_layer)
        self.assertEqual(result, self.valid_field_layer)

    def test_super_raw_with_invalid_field_layer(self):
        # Negative test for an invalid Field Layer without raw data
        with self.assertRaises(ValueError) as context:
            TsharkParser._super_raw(self.invalid_field_layer)
        self.assertIn("No raw value found for layer", str(context.exception))

    def test_super_raw_with_valid_layer(self):
        # Positive test for a Layer that recursively contains a valid Field Layer
        result = TsharkParser._super_raw(self.valid_subfield)
        self.assertEqual(result, self.valid_field_layer)

    def test_super_raw_with_invalid_layer(self):
        # Negative test for a Layer that does not contain valid raw data
        with self.assertRaises(ValueError) as context:
            TsharkParser._super_raw(self.invalid_layer)
        self.assertIn("No raw value found for layer", str(context.exception))

    def test_assignParents(self):
        self.valid_subfield.parent = None
        self.frame_with_raw.layers = [self.valid_layer, self.valid_subfield]

        TsharkParser._assign_parents(self.frame_with_raw)
        self.assertEqual(self.valid_layer.parent, self.frame_with_raw)
        self.assertEqual(self.valid_subfield.parent, self.frame_with_raw)
        self.assertEqual(self.valid_field_layer.parent, self.valid_subfield)


class TestOffsetMap(unittest.TestCase):
    def setUp(self):
        self.field1 = Field(
            name="field1", interpretation="Field 1", subfields=None, supplement=None,
            raw="aabbcc", offset=0, length=3, value3=1, value4=2
        )
        self.field2 = Field(
            name="field2", interpretation="Field 2", subfields=None, supplement=None,
            raw="ddeeff", offset=4, length=2, value3=3, value4=4
        )
        self.layer2 = Layer(
            name="dummy", interpretation="Layer 4", subfields=[self.field1, self.field2], supplement=None
        )
        self.field3 = Field(
            name="field2", interpretation="Field 2", subfields=None, supplement=None,
            raw="33", offset=9, length=1, value3=3, value4=4
        )
        self.layer1 = Field(name="eth", offset=0, length=10, raw="aabbccddeeff00112233", value3=0, value4=0,
                            subfields=[self.layer2, self.field3], supplement=None, interpretation="Layer 1")
        self.offsetmap = OffsetMap(self.layer1, [self.field1, self.field2, self.field3, ])

    def test_findContinuousSequences(self):
        sequence = self.offsetmap._find_continuous_sequences()
        self.assertEqual(sequence, [(3, 1), (6, 3)])

    def test_healUncoveredField(self):
        result = self.offsetmap.heal_uncovered_fields()

        self.assertEqual(len(result), 2)

        self.assertEqual(result[0].name, "unknown")
        self.assertEqual(result[0].offset, 3)
        self.assertEqual(result[0].length, 1)
        self.assertEqual(result[0].raw, "dd")

        self.assertEqual(result[1].name, "unknown")
        self.assertEqual(result[1].offset, 6)
        self.assertEqual(result[1].length, 3)
        self.assertEqual(result[1].raw, "001122")

    def test_len(self):
        self.assertEqual(len(self.offsetmap), len(self.offsetmap.offsetmap))

    def test_hasGaps(self):
        self.assertTrue(self.offsetmap.has_gaps())

        dummyfields = self.offsetmap.heal_uncovered_fields()
        for dummy in dummyfields:
            self.offsetmap.remove_offset(dummy)
        # Note: self.offsetmap changed!
        self.assertFalse(self.offsetmap.has_gaps())


class TestDissectionWarnings(unittest.TestCase):
    def test_dissection_healed_warning(self):
        dummy_field = Field(
            interpretation=None, subfields=None, supplement=None,
            name="unknown", offset=1, length=1, raw="ab", value3=0, value4=0
        )
        warn = DissectionHealed("Healed gaps in test_layer by adding 1 dummy fields.", layer_name="test_layer", dummy_fields=[dummy_field])
        self.assertIsInstance(warn, UserWarning)
        self.assertEqual(warn.layer_name, "test_layer")
        self.assertEqual(len(warn.dummy_fields), 1)
        self.assertEqual(warn.dummy_fields[0].name, "unknown")


if __name__ == '__main__':
    unittest.main()
