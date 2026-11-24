import unittest
from nemere.validation.tsharkParser import Frame, Layer, Field

class TestFrame(unittest.TestCase):

    def setUp(self):
        self.layer1 = Layer(name="eth", interpretation=None, subfields=[], supplement=None)
        self.layer2 = Layer(name="ip", interpretation=None, subfields=[], supplement=None)
        self.field = Field(name="src", offset=0, length=1, raw="01", value3=0, value4=0, subfields=[], supplement=None, interpretation="")
        self.layer1.subfields.append(self.field)
        self.frame = Frame(
            raw="01020304",
            protocol_stack=["eth", "ip", "tcp"],
            metadata={"frame.len": "6", "frame.number": "1"},
            layers=[self.layer1, self.layer2],
            json=[]
        )

    def test_frame_properties(self):
        self.assertEqual(self.frame.length, 6)
        self.assertEqual(self.frame.number, 1)
        self.assertEqual(self.frame.protocols, ["eth", "ip", "tcp"])

    def test_frame_length_invalid(self):
        self.frame.metadata['frame.len'] = "invalid"
        with self.assertRaises(ValueError):
            _ = self.frame.length

    def test_protocols_filtering(self):
        self.frame.protocol_stack.append("ethertype")
        self.assertEqual(self.frame.protocols, ["eth", "ip", "tcp"])

    def test_walk_empty_layers(self):
        layer = Layer(name="layer1", interpretation=None, subfields=None, supplement=None)
        frame = Frame(
            raw="abcdef",
            protocol_stack=[],
            metadata={},
            layers=[layer],
            json=[]
        )
        result = list(frame.walk_layers())
        self.assertEqual(result, [])

    def test_walk_layers(self):
        walked_fields = list(self.frame.walk_layers())
        self.assertEqual(len(walked_fields), 1)
        self.assertEqual(walked_fields[0].name, "src")

    def test_get_fields_by_name(self):
        fields = self.frame.get_fields_by_name("src")
        self.assertEqual(len(fields), 1)
        self.assertEqual(fields[0].name, "src")

    def test_get_fields_by_offset(self):
        fields = self.frame.get_fields_by_offset(0)
        self.assertEqual(len(fields), 1)
        self.assertEqual(fields[0].name, "src")

    def test_flatten_layers(self):
        # Create dummy fields and layers for testing
        frame_length = 11
        field1 = Field(
            name="field1", interpretation="Field 1", subfields=None, supplement=None,
            raw="aabbcc", offset=0, length=3, value3=1, value4=2
        )
        field2 = Field(
            name="field2", interpretation="Field 2", subfields=None, supplement=None,
            raw="ddeeff", offset=3, length=3, value3=3, value4=4
        )
        layer4 = Layer(
            name="dummy", interpretation="Layer 4", subfields=[field1, field2], supplement=None
        )
        layer1 = Field(name="eth", offset=0, length=6, raw="aabbccddeeff", value3=0, value4=0,
                            subfields=[layer4], supplement=None, interpretation="Layer 1")
        layer2 = Field(name="ip", offset=6, length=4, raw="01020304", value3=0, value4=0,
                            subfields=[], supplement=None, interpretation="Layer 2")
        layer3 = Field(name="tcp", offset=10, length=1, raw="00", value3=0, value4=0,
                            subfields=[], supplement=None, interpretation="Layer 3")
        frame = Frame(
            raw="aabbccddeeff0102030400",
            protocol_stack=["eth", "ip", "tcp"],
            metadata={"frame.len": str(frame_length), "frame.number": "1"},
            layers=[layer2, layer3],
            json=[]
        )

        flattened = list(frame.flatten_layers())
        self.assertEqual(flattened, [layer2, layer3])
        frame.layers.insert(0, layer1)

        flattened = list(frame.flatten_layers())
        self.assertEqual(flattened, [field1, field2, layer2, layer3])

if __name__ == '__main__':
    unittest.main()
