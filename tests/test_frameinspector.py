import unittest
from nemere.validation.tsharkParser import FrameInspector, Frame, Layer, Field, DissectionInconclusive


class TestFrameInspector(unittest.TestCase):

    def setUp(self):
        # Create dummy fields and layers for testing
        self.frame_length = 11
        self.field1 = Field(
            name="field1", interpretation="Field 1", subfields=None, supplement=None,
            raw="aabbcc", offset=0, length=3, value3=1, value4=2
        )
        self.field2 = Field(
            name="field2", interpretation="Field 2", subfields=None, supplement=None,
            raw="ddeeff", offset=3, length=3, value3=3, value4=4
        )
        self.layer4 = Layer(
            name="dummy", interpretation="Layer 4", subfields=[self.field1, self.field2], supplement=None
        )
        self.layer1 = Field(name="eth", offset=0, length=6, raw="aabbccddeeff", value3=0, value4=0,
                            subfields=[self.layer4], supplement=None, interpretation="Layer 1")
        self.layer2 = Field(name="ip", offset=6, length=4, raw="01020304", value3=0, value4=0,
                            subfields=[], supplement=None, interpretation="Layer 2")
        self.layer3 = Field(name="tcp", offset=10, length=1, raw="00", value3=0, value4=0,
                            subfields=[], supplement=None, interpretation="Layer 3")
        self.frame = Frame(
            raw="aabbccddeeff0102030400",
            protocol_stack=["eth", "ip", "tcp"],
            metadata={"frame.len": str(self.frame_length), "frame.number": "1"},
            layers=[self.layer1, self.layer2, self.layer3],
            json=[]
        )

        self.inspector = FrameInspector(self.frame)

    def test_validate_stack(self):
        self.assertTrue(self.inspector.validate_stack())

        # Invalid case
        self.layer1.name = "wrong_layer"
        self.assertFalse(self.inspector.validate_stack())

    def test_protocol_map(self):
        self.assertEqual(self.inspector.protocol_map(0), [self.layer1])
        self.assertEqual(self.inspector.protocol_map(9), [self.layer2])
        self.assertEqual(self.inspector.protocol_map(10), [self.layer3])
        self.assertEqual(self.inspector.protocol_map(self.frame_length), [])

    def test_field_map(self):
        self.assertEqual(self.inspector.field_map(2), [self.layer1, self.field1])
        self.assertEqual(self.inspector.field_map(8), [self.layer2])
        self.assertEqual(self.inspector.field_map(self.frame_length), [])  # Out-of-bounds

    def test_frame_map(self):
        # Check frame map contains the correct number of entries
        frame_map = self.inspector.frame_map()
        self.assertEqual(len(frame_map), self.frame_length)

    def test_layer_coverage(self):
        self.assertTrue(self.inspector._validate_layers_coverage())

        # Mismatched layer coverage
        self.layer2.length = 3
        with self.assertRaises(ValueError):
            self.inspector._validate_layers_coverage()
        self.layer2.offset = 7
        with self.assertRaises(ValueError):
            self.inspector._validate_layers_coverage()
        self.layer2.length = 4
        self.layer2.offset = 6
        self.layer3.offset = 9
        with self.assertRaises(ValueError):
            self.inspector._validate_layers_coverage()

        # Mismatched frame coverage
        self.frame.metadata["frame.len"] = 5
        with self.assertRaises(AttributeError):
            self.inspector._validate_layers_coverage()
        self.frame.metadata["frame.len"] = '5'
        with self.assertRaises(ValueError):
            self.inspector._validate_layers_coverage()

    def test_firstNodeField(self):
        result = FrameInspector._first_node_field(self.layer1)
        self.assertEqual(result, self.layer1)

        result = FrameInspector._first_node_field(self.layer4)
        self.assertEqual(result, self.field1)

        result = FrameInspector._first_node_field(self.layer4, True)
        self.assertEqual(result, self.field2)

        layer5 = Layer(name="dummy2", interpretation="Layer 5", subfields=[self.layer4], supplement=None)

        result = FrameInspector._first_node_field(layer5)
        self.assertEqual(result, self.field1)

        result = FrameInspector._first_node_field(layer5, True)
        self.assertEqual(result, self.field2)

    def test_validateLayerScope(self):
        self.assertTrue(FrameInspector._validate_layer_scope(self.layer1))

        # Mismatched layer coverage
        with self.assertWarns(UserWarning) as warning:
            FrameInspector._validate_layer_scope(self.layer2)
        self.assertEqual(str(warning.warning), "ip has no subfields")

        self.layer1.offset = 2
        with self.assertWarns(SyntaxWarning) as warning:
            result = FrameInspector._validate_layer_scope(self.layer1)
        self.assertFalse(result)
        self.assertEqual(str(warning.warning), "Start of subfield field1 is before layer eth start")
        self.layer1.offset = 0

        self.layer1.length = 5
        with self.assertWarns(SyntaxWarning) as warning:
            result = FrameInspector._validate_layer_scope(self.layer1)
        self.assertFalse(result)
        self.assertEqual(str(warning.warning), "End of subfield field2 is after layer eth end")
        self.layer1.length = 6

        # self.layer2.offset = 6
        # self.layer3.offset = 9
        # with self.assertRaises(ValueError):
        #     self.inspector._validateLayerScope(self.layer3)

    def test_validate_flattened_frame(self):
        self.assertTrue(self.inspector._validate_flattened_frame())

        self.field1.length = 2
        with self.assertWarns(DissectionInconclusive):
            self.inspector._validate_flattened_frame()
        self.field1.length = 3

        self.layer2.length = 2
        with self.assertRaises(ValueError):
            self.inspector._validate_flattened_frame()

        self.layer2.offset = 7
        self.layer2.length = 3
        with self.assertRaises(ValueError):
            self.inspector._validate_flattened_frame()
        self.layer2.offset = 6
        self.layer2.length = 4

        faillayer = Layer(name="dummy", interpretation="Layer 4", subfields=None, supplement=None)
        failframe = Frame(
            raw="aabbccddeeff0102030400",
            protocol_stack=["eth", "ip", "tcp"],
            metadata={"frame.len": str(self.frame_length), "frame.number": "1"},
            layers=[faillayer],
            json=[]
        )
        failframe.protocol_stack = [faillayer.name]
        failframe.metadata["frame.len"] = "0"
        with self.assertRaises(AttributeError):
            failinspector = FrameInspector(failframe)
            with self.assertRaises(ValueError):
                failinspector._validate_flattened_frame()

    def test_validate_raw_values(self):
        # Validate raw values match
        self.assertTrue(self.inspector.validate_raw_values())

        # Mismatched raw values
        self.frame.raw = "incorrect"
        self.assertFalse(self.inspector.validate_raw_values())

    def test_assembled_raw_values(self):
        assembled = self.inspector.assembled_raw_values()
        self.assertEqual("".join(assembled), "aabbccddeeff0102030400")

    def test_flattened_field_list(self):
        flattened = self.inspector.flattened_field_list()
        self.assertTrue(("field2", 3, 3) in flattened)

    def test_fullFieldList(self):
        reference = [
            ('eth', 0, 6),
            ('field1', 0, 3),
            ('field2', 3, 3),
            ('ip', 6, 4),
            ('tcp', 10, 1)
        ]
        fullFieldList = self.inspector.full_field_list()
        self.assertEqual(fullFieldList, reference)

    def test_layerOffsets(self):
        reference = [('eth', 0, 6), ('ip', 6, 4), ('tcp', 10, 1)]
        layerOffsets = self.inspector.layer_offsets()
        self.assertEqual(layerOffsets, reference)

    def test_inspect_uncovered_offsets(self):
        self.field1.length = 2
        uncovered = list(self.inspector.inspect_uncovered_offsets())
        self.field1.length = 3

        self.assertEqual(uncovered, [(1, 2, 'field1', 'field2')])



