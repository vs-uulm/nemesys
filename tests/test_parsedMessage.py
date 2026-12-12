import unittest

from nemere.validation import DissectionInvalidError
from nemere.validation.parsedMessage import ParsedMessage
from nemere.core.pcapImporter import RAW_LAYER, LINK_LAYER, NETWORK_LAYER, TRANSPORT_LAYER, TOP_LAYER


class MockParsedMessage(ParsedMessage):
    """
    Concrete implementation of ParsedMessage for testing _absoluteLayerNumber.
    Since ParsedMessage is an ABC with abstract methods, we provide minimal implementations.
    """

    def get_field_names(self) -> list[str]:
        return []

    def get_field_sequence(self) -> list[tuple[str, int]]:
        return []

    def get_type_sequence(self) -> tuple[tuple[str, int], ...]:
        return ()

    def get_values_by_name(self, fieldname: str) -> list[str]:
        return []

    def print_unknown_types(self) -> None:
        pass

    def get_unknown_type_fields(self) -> list:
        return []


class TestAbsoluteLayerNumber(unittest.TestCase):
    """Tests for the _absoluteLayerNumber property based on semantic OSI layer numbering."""

    def setUp(self):
        """Set up test fixtures with mock protocols."""
        protocols_empty                         = []
        protocols_with_radiotap                 = ['radiotap', 'ethertype', 'vlan', 'icmp']
        protocols_with_radiotap_and_ethertype   = ['radiotap', 'ethertype', 'ip']
        protocols_radiotap_ethertype_vlan       = ['radiotap', 'ethertype', 'vlan', 'ethertype', 'ip']
        protocols_without_vlan                  = ['radiotap', 'ethertype', 'icmp']
        protocols_radiotap_ethertype_vlan_icmp  = ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp']
        protocols_with_ethertype_only           = ['ethertype', 'ip', 'icmp']
        protocols_with_vlan_only                = ['ethertype', 'vlan']
        protocols_ethertype_and_vlan            = ['ethertype', 'vlan', 'ip']
        protocols_ethertype_vlan_and_ethertype  = ['ethertype', 'vlan', 'ethertype']
        protocols_ethertype_vlan_and_icmp       = ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp']
        protocols_vlan_without_ethertype_icmp   = ['eth', 'vlan', 'icmp']
        protocols_vlan_without_ethertype_ip     = ['eth', 'vlan', 'ip']
        protocols_full_stack_custom_udp         = ['eth', 'ip', 'udp', 'custom_udp']

        def create_message(protocols: list[str], layernumber: int) -> MockParsedMessage:
            msg = MockParsedMessage.__new__(MockParsedMessage)
            msg.protocols = protocols
            msg.layernumber = layernumber
            return msg

        self.msg_empty_negative = create_message(protocols_empty, TOP_LAYER)
        self.msg_empty_raw = create_message(protocols_empty, RAW_LAYER)
        self.msg_radiotap_negative = create_message(protocols_with_radiotap, TOP_LAYER)
        self.msg_radiotap_raw = create_message(protocols_with_radiotap, RAW_LAYER)
        self.msg_radiotap_l3_missing = create_message(protocols_with_radiotap, NETWORK_LAYER)
        self.msg_radiotap_l4 = create_message(protocols_with_radiotap, TRANSPORT_LAYER)
        self.msg_ethertype_raw = create_message(protocols_with_ethertype_only, RAW_LAYER)
        self.msg_ethertype_l3 = create_message(protocols_with_ethertype_only, NETWORK_LAYER)
        self.msg_ethertype_l4 = create_message(protocols_with_ethertype_only, TRANSPORT_LAYER)
        self.msg_radiotap_ip_raw = create_message(protocols_with_radiotap_and_ethertype, RAW_LAYER)
        self.msg_radiotap_ip_l3 = create_message(protocols_with_radiotap_and_ethertype, NETWORK_LAYER)
        self.msg_ethertype_vlan_ip_l3 = create_message(protocols_ethertype_and_vlan, NETWORK_LAYER)
        self.msg_ethertype_vlan_missing_l2 = create_message(protocols_ethertype_vlan_and_ethertype, LINK_LAYER)
        self.msg_radiotap_vlan_ip_l3 = create_message(protocols_radiotap_ethertype_vlan, NETWORK_LAYER)
        self.msg_eth_vlan_icmp_l2 = create_message(protocols_ethertype_vlan_and_icmp, LINK_LAYER)
        self.msg_eth_vlan_icmp_l3 = create_message(protocols_ethertype_vlan_and_icmp, NETWORK_LAYER)
        self.msg_eth_vlan_icmp_l4 = create_message(protocols_ethertype_vlan_and_icmp, TRANSPORT_LAYER)
        self.msg_vlan_no_ethertype_icmp_l1 = create_message(protocols_vlan_without_ethertype_icmp, RAW_LAYER)
        self.msg_vlan_no_ethertype_icmp_l2 = create_message(protocols_vlan_without_ethertype_icmp, LINK_LAYER)
        self.msg_vlan_no_ethertype_icmp_l4 = create_message(protocols_vlan_without_ethertype_icmp, TRANSPORT_LAYER)
        self.msg_vlan_no_ethertype_ip_l1 = create_message(protocols_vlan_without_ethertype_ip, RAW_LAYER)
        self.msg_vlan_no_ethertype_ip_l2 = create_message(protocols_vlan_without_ethertype_ip, LINK_LAYER)
        self.msg_vlan_no_ethertype_ip_l3 = create_message(protocols_vlan_without_ethertype_ip, NETWORK_LAYER)
        self.msg_radiotap_eth_vlan_icmp_l1 = create_message(protocols_radiotap_ethertype_vlan_icmp, RAW_LAYER)
        self.msg_radiotap_eth_vlan_icmp_l2 = create_message(protocols_radiotap_ethertype_vlan_icmp, LINK_LAYER)
        self.msg_radiotap_eth_vlan_icmp_l4 = create_message(protocols_radiotap_ethertype_vlan_icmp, TRANSPORT_LAYER)
        self.msg_custom_udp_l5 = create_message(protocols_full_stack_custom_udp, 5)

    def test_absolute_layer_negative_no_protocols(self):
        """Test TOP_LAYER (-1) with empty protocols list raises DissectionInvalidError."""
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_empty_negative._absolute_layer_number

    def test_absolute_layer_negative_with_protocols(self):
        """Test TOP_LAYER (-1) without L2/L3/L4 headers falls back to raw payload skipping radiotap/vlan/ethertype."""
        # ['radiotap', 'ethertype', 'vlan', 'icmp'] -> raw index 1, skip ethertype & vlan -> index 3 ('icmp')
        self.assertEqual(3, self.msg_radiotap_negative._absolute_layer_number)

    def test_absolute_layer_negative_multilayer_l5_selects_transport_payload(self):
        """Test TOP_LAYER (-1) selects payload of L4 (not innermost L7) for multi-layer L5+ stacks."""
        for protocols, expected in [
            (['raw', 'ip', 'tcp', 'nbss', 'smb'], 3),
            (['eth', 'ip', 'tcp', 'tpkt', 'cotp', 's7comm'], 3),
            (['eth', 'ip', 'udp', 'dns'], 3),
            (['eth', 'ethertype', 'vlan', 'ethertype', 'ip', 'tcp', 'nbss', 'smb'], 6),
            (['raw', 'ip', 'udp', 'vxlan', 'eth', 'ip', 'udp', 'ntp'], 7),
        ]:
            msg = MockParsedMessage.__new__(MockParsedMessage)
            msg.protocols = protocols
            msg.layernumber = TOP_LAYER
            self.assertEqual(expected, msg._absolute_layer_number, msg=f"protocols={protocols}")

    def test_absolute_layer_negative_falls_back_to_l3_l2_and_raw(self):
        """Test TOP_LAYER (-1) falls back from L4 to L3 (ICMP), L2 (ARP), and L1 (raw) matching PCAPImporter."""
        for protocols, expected in [
            (['eth', 'ip', 'icmp'], 2),
            (['eth', 'ipv6', 'icmpv6'], 2),
            (['eth', 'arp'], 1),
            (['eth', 'ethertype', 'vlan', 'ethertype', 'arp'], 4),
            (['radiotap', 'wlan', 'wlan.mgt'], 2),
            (['raw', 'ari'], 0),
        ]:
            msg = MockParsedMessage.__new__(MockParsedMessage)
            msg.protocols = protocols
            msg.layernumber = TOP_LAYER
            self.assertEqual(expected, msg._absolute_layer_number, msg=f"protocols={protocols}")

    def test_absolute_layer_negative_without_payload_raises(self):
        """Test TOP_LAYER (-1) raises DissectionInvalidError when highest encapsulation layer has no payload."""
        for protocols in [
            ['eth', 'ip', 'tcp'],
            ['eth', 'ip', 'udp'],
            ['eth', 'ip'],
            ['eth'],
            ['eth', 'vlan'],
        ]:
            msg = MockParsedMessage.__new__(MockParsedMessage)
            msg.protocols = protocols
            msg.layernumber = TOP_LAYER
            with self.assertRaises(DissectionInvalidError, msg=f"protocols={protocols}"):
                _ = msg._absolute_layer_number

    def test_absolute_layer_trailing_skip_layer_raises_dissection_invalid(self):
        """Test trailing SKIP_LAYERS (e.g., ['eth', 'vlan']) raises DissectionInvalidError instead of IndexError."""
        msg = MockParsedMessage.__new__(MockParsedMessage)
        msg.protocols = ['eth', 'vlan']
        msg.layernumber = LINK_LAYER
        with self.assertRaises(DissectionInvalidError):
            _ = msg._absolute_layer_number

    def test_absolute_layer_1_without_radiotap(self):
        """Test layernumber=1 without radiotap returns 0."""
        self.assertEqual(0, self.msg_ethertype_raw._absolute_layer_number)

    def test_absolute_layer_1_with_radiotap(self):
        """Test layernumber=1 with radiotap returns index of radiotap + 1."""
        # ['radiotap', 'ethertype', 'ip'] -> index 0 + 1 = 1
        self.assertEqual(1, self.msg_radiotap_ip_raw._absolute_layer_number)

    def test_absolute_layer_missing_layer_raises_dissection_invalid(self):
        """Test requesting a layer not present in protocol stack raises DissectionInvalidError."""
        # ['radiotap', 'ethertype', 'vlan', 'icmp'] has no L3 (ip/ipv6/arp)
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_radiotap_l3_missing._absolute_layer_number

    def test_absolute_layer_l3_lookup(self):
        """Test semantic lookup of layer 3 (ip)."""
        # ['radiotap', 'ethertype', 'ip'] -> no payload of 'ip'
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_radiotap_ip_l3._absolute_layer_number

    def test_absolute_layer_l3_with_vlan(self):
        """Test semantic lookup of layer 3 across vlan tag."""
        # ['ethertype', 'vlan', 'ip'] -> 'ip' has no payload
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_ethertype_vlan_ip_l3._absolute_layer_number

    def test_absolute_layer_missing_l2_raises(self):
        """Test missing layer 2 (eth/wlan) raises DissectionInvalidError."""
        # ['ethertype', 'vlan', 'ethertype'] has no eth/wlan
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_ethertype_vlan_missing_l2._absolute_layer_number

    def test_absolute_layer_l3_with_radiotap_and_vlan(self):
        """Test semantic lookup of layer 3 in stack with radiotap and vlan."""
        # ['radiotap', 'ethertype', 'vlan', 'ethertype', 'ip'] -> not payload of 'ip'
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_radiotap_vlan_ip_l3._absolute_layer_number

    def test_absolute_layer_empty_stack_raw(self):
        """Test boundary condition: empty stack with raw frame request."""
        self.assertEqual(0, self.msg_empty_raw._absolute_layer_number)

    def test_absolute_layer_l2_lookup(self):
        """Test semantic lookup of layer 2 (eth)."""
        # ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp'] -> payload of l2 is 'icmp' at index 4
        self.assertEqual(4, self.msg_eth_vlan_icmp_l2._absolute_layer_number)

    def test_absolute_layer_l3_missing_in_eth_vlan_icmp(self):
        """Test layer 3 lookup when L3 is missing raises DissectionInvalidError."""
        # ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp'] -> no ip/ipv6/arp
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_eth_vlan_icmp_l3._absolute_layer_number

    def test_absolute_layer_l4_lookup(self):
        """Test semantic lookup of layer 4 (icmp)."""
        # ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp'] -> 'icmp' has no payload
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_eth_vlan_icmp_l4._absolute_layer_number

    def test_absolute_layer_l1_in_vlan_without_ethertype(self):
        """Test layer 1 in stack without radiotap."""
        # ['eth', 'vlan', 'icmp'] -> index 0
        self.assertEqual(0, self.msg_vlan_no_ethertype_icmp_l1._absolute_layer_number)

    def test_absolute_layer_l2_in_vlan_without_ethertype(self):
        """Test layer 2 (eth) in stack with vlan."""
        # ['eth', 'vlan', 'icmp'] -> payload of 'eth' is at index 2
        self.assertEqual(2, self.msg_vlan_no_ethertype_icmp_l2._absolute_layer_number)

    def test_absolute_layer_l3_in_vlan_without_ethertype(self):
        """Test layer 3 (ip) in stack with vlan."""
        # ['eth', 'vlan', 'ip'] -> payload of 'ip' does not exist
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_vlan_no_ethertype_ip_l3._absolute_layer_number

    def test_absolute_layer_l1_radiotap_eth_vlan_icmp(self):
        """Test layer 1 with radiotap."""
        # ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp'] -> radiotap index + 1 = 1
        self.assertEqual(1, self.msg_radiotap_eth_vlan_icmp_l1._absolute_layer_number)

    def test_absolute_layer_l2_radiotap_eth_vlan_icmp(self):
        """Test layer 2 (eth) with radiotap."""
        # ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp'] -> payload of 'eth' is 'icmp' at index 4
        self.assertEqual(4, self.msg_radiotap_eth_vlan_icmp_l2._absolute_layer_number)

    def test_absolute_layer_l4_radiotap_eth_vlan_icmp(self):
        """Test layer 4 (icmp) with radiotap."""
        # ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp'] -> 'icmp' has no payload
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_radiotap_eth_vlan_icmp_l4._absolute_layer_number

    def test_absolute_layer_above_4_application_payload(self):
        """Test layer 5 (application layer above L4)."""
        # ['eth', 'ip', 'udp', 'custom_udp'] -> L4 is 'udp' at index 2, L5 is index 2 + (5 - 4) = 3
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_custom_udp_l5._absolute_layer_number

    def test_absolute_layer_0_invalid_raises_value_error(self):
        """Test requesting layernumber=0 raises ValueError."""
        msg = MockParsedMessage.__new__(MockParsedMessage)
        msg.protocols = ['eth', 'ip', 'udp']
        msg.layernumber = 0
        with self.assertRaises(ValueError):
            _ = msg._absolute_layer_number


if __name__ == '__main__':
    unittest.main()
