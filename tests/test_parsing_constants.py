import unittest
from packaging.version import Version

from nemere.validation.parsingConstants import (
    ParsingConstants,
    ParsingConstants226,
    ParsingConstants263,
    ParsingConstants325,
    ParsingConstants422,
    ParsingConstants440,
    ParsingConstants460,
)


class DummyBaseConstants(ParsingConstants):
    COMPATIBLE_TO = Version('1.0.0')
    TYPELOOKUP = {'base_field': 'int', 'override_field': 'base'}
    IGNORE_FIELDS = ['base_ignore']


class DummyChildConstants(DummyBaseConstants):
    COMPATIBLE_TO = Version('2.0.0')
    TYPELOOKUP = {'child_field': 'chars', 'override_field': 'child'}
    IGNORE_FIELDS = ['child_ignore']


class TestParsingConstantsAttributeCollection(unittest.TestCase):
    """Unit tests for ParsingConstants._collect_attribute aggregation mechanism."""

    def test_collect_attribute_dict_mro(self):
        """Verify dictionary aggregation over MRO merges items correctly."""
        collected = DummyChildConstants._collect_attribute('TYPELOOKUP')
        self.assertIn('delimiter', collected)  # from root ParsingConstants
        self.assertEqual(collected['base_field'], 'int')
        self.assertEqual(collected['child_field'], 'chars')
        self.assertEqual(collected['override_field'], 'child')

    def test_collect_attribute_list_mro(self):
        """Verify list aggregation over MRO concatenates items in parent-to-child order."""
        collected = DummyChildConstants._collect_attribute('IGNORE_FIELDS')
        self.assertIn('base_ignore', collected)
        self.assertIn('child_ignore', collected)
        self.assertLess(collected.index('base_ignore'), collected.index('child_ignore'))

    def test_collect_attribute_invalid_name(self):
        """Verify ValueError is raised when querying a non-existent attribute."""
        with self.assertRaises(ValueError):
            DummyChildConstants._collect_attribute('NON_EXISTENT_ATTRIBUTE')

    def test_collect_attribute_custom_subclasses(self):
        """Verify custom subclasses collect attributes accurately."""
        class CustomConstants(ParsingConstants):
            COMPATIBLE_TO = Version('3.0.0')
            TYPELOOKUP = {'custom_key': 'custom_val'}
            RECORD_STRUCTURE = ['custom_rec']

        collected_dict = CustomConstants._collect_attribute('TYPELOOKUP')
        collected_list = CustomConstants._collect_attribute('RECORD_STRUCTURE')
        self.assertEqual(collected_dict.get('custom_key'), 'custom_val')
        self.assertIn('custom_rec', collected_list)

    def test_collect_attribute_parsing_constants_325(self):
        """
        Verify ParsingConstants325._collect_attribute collects all attributes
        as previously validated in doctests.
        """
        list_attributes = [
            "IGNORE_FIELDS",
            "EXCLUDE_SUB_FIELDS",
            "INCLUDE_SUBFIELDS",
            "INCLUDE_SUBFIELDS_RE",
            "RECORD_STRUCTURE",
        ]
        dict_attributes = [
            "TYPELOOKUP",
            "prehooks",
            "posthooks",
            "hooks",
        ]
        for attr in list_attributes:
            collected = ParsingConstants325._collect_attribute(attr)
            self.assertIsInstance(collected, list)

        for attr in dict_attributes:
            collected = ParsingConstants325._collect_attribute(attr)
            self.assertIsInstance(collected, dict)

        # TYPELOOKUP should contain base delimiter definition from root ParsingConstants
        typelookup = ParsingConstants325._collect_attribute("TYPELOOKUP")
        self.assertIn('delimiter', typelookup)


class TestParsingConstantsSubclassesAndCompatibility(unittest.TestCase):
    """Unit tests for subclass discovery and version compatibility."""

    def test_get_all_subclasses(self):
        """Verify getAllSubclasses retrieves core versioned subclasses excluding protocol modules."""
        subclasses = ParsingConstants.get_all_subclasses()
        self.assertIn(ParsingConstants226, subclasses)
        self.assertIn(ParsingConstants263, subclasses)
        self.assertIn(ParsingConstants325, subclasses)
        self.assertIn(ParsingConstants422, subclasses)
        self.assertIn(ParsingConstants440, subclasses)
        self.assertIn(ParsingConstants460, subclasses)
        for sc in subclasses:
            self.assertNotIn('.protocols.', sc.__module__)

    def test_get_compatible_constants(self):
        """Verify getCompatibleConstants returns the appropriate class for given versions."""
        c226 = ParsingConstants.get_compatible_constants(Version('2.2.6'))
        self.assertEqual(c226.__class__, ParsingConstants226)

        c263 = ParsingConstants.get_compatible_constants(Version('2.6.4'))
        self.assertEqual(c263.__class__, ParsingConstants263)

        c325 = ParsingConstants.get_compatible_constants(Version('3.2.5'))
        self.assertEqual(c325.__class__, ParsingConstants325)

        c422 = ParsingConstants.get_compatible_constants(Version('4.2.2'))
        self.assertEqual(c422.__class__, ParsingConstants422)

        # Minor versions between 4.2.2 and 4.4.0 must not prematurely select 4.4.0/4.6.0
        c425 = ParsingConstants.get_compatible_constants(Version('4.2.5'))
        self.assertEqual(c425.__class__, ParsingConstants422)

        # 4.4.x selects ParsingConstants440 (not 4.6.0 breaking changes)
        c440 = ParsingConstants.get_compatible_constants(Version('4.4.0'))
        self.assertEqual(c440.__class__, ParsingConstants440)
        c448 = ParsingConstants.get_compatible_constants(Version('4.4.8'))
        self.assertEqual(c448.__class__, ParsingConstants440)

        # 4.6.0+ selects ParsingConstants460
        c460 = ParsingConstants.get_compatible_constants(Version('4.6.0'))
        self.assertEqual(c460.__class__, ParsingConstants460)
        c464 = ParsingConstants.get_compatible_constants(Version('4.6.4'))
        self.assertEqual(c464.__class__, ParsingConstants460)

        # Fallback to latest version
        c_future = ParsingConstants.get_compatible_constants(Version('99.9.9'))
        self.assertEqual(c_future.__class__, ParsingConstants460)

    def test_460_json_schema_helpers(self):
        """Verify 4.6.0 JSON schema helpers for 6-element *_raw arrays and ISO-8601 timestamps."""
        self.assertTrue(ParsingConstants422.is_raw_field_value(['abcd', 0, 2, 0, 5]))
        self.assertFalse(ParsingConstants422.is_raw_field_value(['abcd', 0, 2, 0, 5, 0]))
        self.assertTrue(ParsingConstants460.is_raw_field_value(['abcd', 0, 2, 0, 5]))
        self.assertTrue(ParsingConstants460.is_raw_field_value(['abcd', 0, 2, 0, 5, 0]))
        self.assertTrue(ParsingConstants460.is_raw_field_value(['abcd', 0, 2, 0, 5, None]))

        self.assertEqual(
            ParsingConstants460.normalize_time_epoch('2020-01-15T08:14:05.870289000Z'),
            '1579076045.870289000',
        )
        self.assertEqual(
            ParsingConstants460.normalize_time_epoch('1579076045.870289000'),
            '1579076045.870289000',
        )
        self.assertAlmostEqual(
            ParsingConstants460.parse_time_epoch('2020-01-15T08:14:05.870289000Z'),
            1579076045.870289,
        )


class TestParsingConstantsProtocolIntegration(unittest.TestCase):
    """Integration tests verifying attributes collected from protocol-specific classes."""

    def test_protocol_discovery(self):
        """Verify dynamic discovery of protocol classes for various versions."""
        protocols_226 = list(ParsingConstants.protocols(Version('2.2.6')))
        proto_names_226 = [p.__name__ for p in protocols_226]
        self.assertIn('DHCP', proto_names_226)
        self.assertIn('DNS', proto_names_226)
        self.assertIn('NTP', proto_names_226)
        self.assertIn('NBNS', proto_names_226)
        self.assertIn('IRC', proto_names_226)
        self.assertIn('SMTP', proto_names_226)
        self.assertIn('SMB', proto_names_226)

        protocols_325 = list(ParsingConstants.protocols(Version('3.2.5')))
        proto_names_325 = [p.__name__ for p in protocols_325]
        self.assertIn('DHCP325', proto_names_325)
        self.assertIn('DNS325', proto_names_325)
        self.assertIn('SMB325', proto_names_325)
        self.assertIn('NTP325', proto_names_325)
        self.assertIn('NBNS325', proto_names_325)
        self.assertIn('IRC325', proto_names_325)
        self.assertIn('SMTP325', proto_names_325)

        protocols_422 = list(ParsingConstants.protocols(Version('4.2.2')))
        proto_names_422 = [p.__name__ for p in protocols_422]
        self.assertIn('DHCP422', proto_names_422)
        self.assertIn('DNS422', proto_names_422)
        self.assertIn('NTP422', proto_names_422)
        self.assertIn('NBNS422', proto_names_422)
        self.assertIn('IRC422', proto_names_422)
        self.assertIn('SMTP422', proto_names_422)

    def test_instance_typelookup_aggregation(self):
        """Verify TYPELOOKUP aggregates generic and protocol-specific definitions."""
        pc226 = ParsingConstants226()
        self.assertEqual(pc226.TYPELOOKUP['delimiter'], 'chars')
        self.assertEqual(pc226.TYPELOOKUP['bootp.id'], 'id')
        self.assertEqual(pc226.TYPELOOKUP['ntp.flags'], 'flags')
        self.assertEqual(pc226.TYPELOOKUP['nbns.id'], 'id')

        pc422 = ParsingConstants422()
        self.assertEqual(pc422.TYPELOOKUP['dhcp.id'], 'id')
        self.assertEqual(pc422.TYPELOOKUP['dns.id'], 'id')
        self.assertEqual(pc422.TYPELOOKUP['wlan.ssid'], 'chars')

    def test_instance_dissection_attributes_aggregation(self):
        """Verify modern dissection attributes are aggregated from protocol classes."""
        pc422 = ParsingConstants422()
        self.assertIn('dns', pc422.KNOWNNONCOVERED)
        self.assertIn('nbss', pc422.FLATTEN_SUBFIELDS_WITH_GAPS)
        self.assertIn('ethertype', pc422.IGNORE_IN_PROTOCOL_STACK)
        self.assertIn('data', pc422.IGNORE_IN_PROTOCOL_STACK)

    def test_instance_legacy_attributes_aggregation(self):
        """Verify legacy parser attributes are aggregated from protocol classes."""
        pc226 = ParsingConstants226()
        self.assertIn('bootp.option.type_raw', pc226.IGNORE_FIELDS)
        self.assertIn('smb.max_raw', pc226.IGNORE_FIELDS)
        self.assertIn('bootp.flags_tree', pc226.EXCLUDE_SUB_FIELDS)
        self.assertIn('SMB Header', pc226.INCLUDE_SUBFIELDS)
        self.assertIn('bootp.option.type_raw', pc226.prehooks)

    def test_instance_message_type_ids_aggregation(self):
        """Verify MESSAGE_TYPE_IDS aggregates protocol-specific message identifiers."""
        pc226 = ParsingConstants226()
        self.assertIn('bootp', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('dns', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('ntp', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('nbss', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('bootp.option.dhcp', pc226.MESSAGE_TYPE_IDS.NAMED_TYPES)
        self.assertIn('dns.flags', pc226.MESSAGE_TYPE_IDS.NAMED_TYPES)
        self.assertIn('smb.cmd', pc226.MESSAGE_TYPE_IDS.NAMED_TYPES)
