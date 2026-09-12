"""
Unit tests for ParsingConstants and protocol-specific constant aggregation.
"""

import unittest
from packaging.version import Version

from nemere.validation.parsingConstants import (
    ParsingConstants,
    ParsingConstants226,
    ParsingConstants263,
    ParsingConstants325,
    ParsingConstants422,
    MessageTypeIdentifiers,
)


class TestParsingConstantsAttributeCollection(unittest.TestCase):
    """
    Tests for the _collect_attribute class method across inheritance hierarchies.
    """

    def test_collect_attribute_invalid_name(self):
        """Verify requesting a non-existent attribute raises ValueError."""
        with self.assertRaises(ValueError):
            ParsingConstants._collect_attribute("NON_EXISTENT_ATTRIBUTE")

    def test_collect_attribute_list_mro(self):
        """Verify list attributes are aggregated across the MRO hierarchy."""
        # ParsingConstants422 adds 'data' to IGNORE_WHEN_FLATTENING
        flatten_422 = ParsingConstants422._collect_attribute("IGNORE_WHEN_FLATTENING")
        self.assertIn('data', flatten_422)

        # ParsingConstants325 does not have 'data' in its own IGNORE_WHEN_FLATTENING
        flatten_325 = ParsingConstants325._collect_attribute("IGNORE_WHEN_FLATTENING")
        self.assertNotIn('data', flatten_325)

        # Check EXCLUDE_SUB_FIELDS on 422 has 'Timestamps'
        exclude_422 = ParsingConstants422._collect_attribute("EXCLUDE_SUB_FIELDS")
        self.assertIn('Timestamps', exclude_422)

    def test_collect_attribute_dict_mro(self):
        """Verify dictionary attributes are merged across the MRO hierarchy."""
        typelookup_base = ParsingConstants._collect_attribute("TYPELOOKUP")
        self.assertIn('delimiter', typelookup_base)
        self.assertIn('data.data', typelookup_base)
        self.assertIn('unknown', typelookup_base)

        typelookup_422 = ParsingConstants422._collect_attribute("TYPELOOKUP")
        self.assertIn('delimiter', typelookup_422)
        self.assertIn('data.data', typelookup_422)

    def test_collect_attribute_custom_subclasses(self):
        """Test _collect_attribute with custom class hierarchy."""
        class BaseDummy(ParsingConstants):
            CUSTOM_LIST = ['base_item']
            CUSTOM_DICT = {'key1': 'base_val', 'shared': 'base_shared'}

        class ChildDummy(BaseDummy):
            CUSTOM_LIST = ['child_item']
            CUSTOM_DICT = {'key2': 'child_val', 'shared': 'child_shared'}

        collected_list = ChildDummy._collect_attribute("CUSTOM_LIST")
        self.assertIn('base_item', collected_list)
        self.assertIn('child_item', collected_list)

        collected_dict = ChildDummy._collect_attribute("CUSTOM_DICT")
        self.assertEqual(collected_dict['key1'], 'base_val')
        self.assertEqual(collected_dict['key2'], 'child_val')
        # Subclass overrides superclass in dictionary merge
        self.assertEqual(collected_dict['shared'], 'child_shared')


class TestParsingConstantsProtocolIntegration(unittest.TestCase):
    """
    Tests verifying that ParsingConstants instances properly discover, aggregate,
    and incorporate protocol-specific constants from nemere.validation.protocols.*.
    """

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
        self.assertIn('SMB226', proto_names_226)

        protocols_325 = list(ParsingConstants.protocols(Version('3.2.5')))
        proto_names_325 = [p.__name__ for p in protocols_325]
        self.assertIn('DHCP325', proto_names_325)
        self.assertIn('DNS325', proto_names_325)
        self.assertIn('SMB', proto_names_325)
        self.assertIn('NTP325', proto_names_325)
        self.assertIn('NBNS325', proto_names_325)
        self.assertIn('IRC325', proto_names_325)
        self.assertIn('SMTP325', proto_names_325)

        protocols_422 = list(ParsingConstants.protocols(Version('4.2.2')))
        proto_names_422 = [p.__name__ for p in protocols_422]
        self.assertIn('DHCP422', proto_names_422)
        self.assertIn('DNS422', proto_names_422)
        self.assertIn('SMB422', proto_names_422)
        self.assertIn('NTP422', proto_names_422)
        self.assertIn('NBNS422', proto_names_422)
        self.assertIn('IRC422', proto_names_422)
        self.assertIn('SMTP422', proto_names_422)

    def test_instance_typelookup_aggregation(self):
        """Verify TYPELOOKUP aggregates generic and protocol-specific definitions."""
        pc226 = ParsingConstants226()
        self.assertEqual(pc226.TYPELOOKUP['delimiter'], 'chars')
        self.assertEqual(pc226.TYPELOOKUP['bootp.type'], 'flags')
        self.assertEqual(pc226.TYPELOOKUP['ntp.flags'], 'flags')
        self.assertEqual(pc226.TYPELOOKUP['nbns.id'], 'id')
        self.assertEqual(pc226.TYPELOOKUP['irc.request.command'], 'chars')
        self.assertEqual(pc226.TYPELOOKUP['smtp.req.command'], 'chars')

        pc325 = ParsingConstants325()
        self.assertEqual(pc325.TYPELOOKUP['dhcp.type'], 'flags')
        self.assertEqual(pc325.TYPELOOKUP['dhcp.option.type'], 'enum')
        self.assertEqual(pc325.TYPELOOKUP['ntp.flags'], 'flags')
        self.assertEqual(pc325.TYPELOOKUP['nbns.id'], 'id')
        self.assertEqual(pc325.TYPELOOKUP['irc.request.command'], 'chars')
        self.assertEqual(pc325.TYPELOOKUP['smtp.req.command'], 'chars')
        self.assertEqual(pc325.TYPELOOKUP['ip.src'], 'addr')

        pc422 = ParsingConstants422()
        self.assertEqual(pc422.TYPELOOKUP['dhcp.type'], 'flags')
        self.assertEqual(pc422.TYPELOOKUP['ntp.flags'], 'flags')

    def test_instance_message_type_ids_aggregation(self):
        """Verify MESSAGE_TYPE_IDS aggregates protocol message type discriminators."""
        pc226 = ParsingConstants226()
        self.assertIn('dns', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('bootp', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('ntp', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('nbns', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('nbss', pc226.MESSAGE_TYPE_IDS.FOR_PROTCOL)

        pc325 = ParsingConstants325()
        self.assertIn('dhcp', pc325.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('dns', pc325.MESSAGE_TYPE_IDS.FOR_PROTCOL)
        self.assertIn('nbss', pc325.MESSAGE_TYPE_IDS.FOR_PROTCOL)

    def test_instance_legacy_attributes_aggregation(self):
        """
        Verify legacy filtering attributes (IGNORE_FIELDS, EXCLUDE_SUB_FIELDS,
        INCLUDE_SUBFIELDS, RECORD_STRUCTURE, prehooks, posthooks) are aggregated from protocols.
        """
        pc226 = ParsingConstants226()
        self.assertIn('smb.max_raw', pc226.IGNORE_FIELDS)
        self.assertIn('bootp.option.type_raw', pc226.IGNORE_FIELDS)
        self.assertIn('smb.flags_tree', pc226.EXCLUDE_SUB_FIELDS)

        pc325 = ParsingConstants325()

        # IGNORE_FIELDS
        self.assertIn('dhcp.option.type_raw', pc325.IGNORE_FIELDS)
        self.assertIn('dhcp.option.value_raw', pc325.IGNORE_FIELDS)
        self.assertIn('dns.qry.name.len_raw', pc325.IGNORE_FIELDS)
        self.assertIn('irc.response_raw', pc325.IGNORE_FIELDS)
        self.assertIn('smtp.command_line_raw', pc325.IGNORE_FIELDS)
        self.assertIn('icmp.ident_le_raw', pc325.IGNORE_FIELDS)

        # EXCLUDE_SUB_FIELDS
        self.assertIn('dhcp.flags_tree', pc325.EXCLUDE_SUB_FIELDS)
        self.assertIn('dhcp.secs_tree', pc325.EXCLUDE_SUB_FIELDS)
        self.assertIn('dns.flags_tree', pc325.EXCLUDE_SUB_FIELDS)
        self.assertIn('ntp.flags_tree', pc325.EXCLUDE_SUB_FIELDS)
        self.assertIn('nbns.flags_tree', pc325.EXCLUDE_SUB_FIELDS)

        # INCLUDE_SUBFIELDS
        self.assertIn('dhcp.option.type_tree', pc325.INCLUDE_SUBFIELDS)
        self.assertIn('bootp.option.type_tree', pc325.INCLUDE_SUBFIELDS)
        self.assertIn('SMB Header', pc325.INCLUDE_SUBFIELDS)
        self.assertIn('irc.request_tree', pc325.INCLUDE_SUBFIELDS)

        # RECORD_STRUCTURE
        self.assertIn('Queries', pc325.RECORD_STRUCTURE)
        self.assertIn('Answers', pc325.RECORD_STRUCTURE)
        self.assertIn('Authoritative nameservers', pc325.RECORD_STRUCTURE)

        # prehooks & posthooks
        self.assertIn('dhcp.option.type_raw', pc325.prehooks)
        self.assertIn('bootp.option.type_raw', pc325.prehooks)
        self.assertIn('nbns.session_data_packet_size', pc325.posthooks)

    def test_instance_dissection_attributes_aggregation(self):
        """Verify dissection attributes used in the modern pipeline are aggregated from protocols."""
        pc325 = ParsingConstants325()
        self.assertIn('dhcp.option.type', pc325.hooks)

        pc422 = ParsingConstants422()
        self.assertIn('dhcp.secs_le', pc422.PSEUDOFIELDS)
        self.assertIn('data', pc422.IGNORE_WHEN_FLATTENING)
        self.assertIn('data', pc422.IGNORE_IN_PROTOCOL_STACK)
        self.assertIn('_ws.expert.message', pc422.INCOMPLETEFIELDS)
        self.assertIn('dhcp.secs_le', pc422.INCOMPLETEFIELDS)
        self.assertIn('dhcp.option.type', pc422.IGNORENONCOVERED)


class TestParsingConstantsSubclassesAndCompatibility(unittest.TestCase):
    """
    Tests for subclass lookup and version compatibility resolution.
    """

    def test_get_all_subclasses(self):
        """Verify getAllSubclasses returns only version hierarchy classes, not protocol modules."""
        subclasses = ParsingConstants.getAllSubclasses()
        subclass_names = [cls.__name__ for cls in subclasses]
        self.assertIn('ParsingConstants226', subclass_names)
        self.assertIn('ParsingConstants263', subclass_names)
        self.assertIn('ParsingConstants325', subclass_names)
        self.assertIn('ParsingConstants422', subclass_names)

        for cls in subclasses:
            self.assertNotIn('.protocols.', cls.__module__)

    def test_get_compatible_constants(self):
        """Verify getCompatibleConstants returns the proper version class instance."""
        pc_226 = ParsingConstants.getCompatibleConstants(Version("2.2.6"))
        self.assertIsInstance(pc_226, ParsingConstants226)

        pc_263 = ParsingConstants.getCompatibleConstants(Version("2.6.4"))
        self.assertIsInstance(pc_263, ParsingConstants263)

        pc_325 = ParsingConstants.getCompatibleConstants(Version("3.2.5"))
        self.assertIsInstance(pc_325, ParsingConstants325)

        pc_422 = ParsingConstants.getCompatibleConstants(Version("4.2.2"))
        self.assertIsInstance(pc_422, ParsingConstants422)

        pc_future = ParsingConstants.getCompatibleConstants(Version("5.0.0"))
        self.assertIsInstance(pc_future, ParsingConstants422)


if __name__ == '__main__':
    unittest.main()
