import unittest

from nemere.validation import DissectionInvalidError
from nemere.validation.parsedMessage import ParsedMessage


class MockParsedMessage(ParsedMessage):
    """
    Concrete implementation of ParsedMessage for testing _absoluteLayerNumber.
    Since ParsedMessage is an ABC with abstract methods, we provide minimal implementations.
    """

    def getFieldNames(self) -> list[str]:
        return []

    def getFieldSequence(self) -> list[tuple[str, int]]:
        return []

    def getTypeSequence(self) -> tuple[tuple[str, int], ...]:
        return ()

    def getValuesByName(self, fieldname: str) -> list[str]:
        return []

    def printUnknownTypes(self) -> None:
        pass

    def getUnknownTypeFields(self) -> list:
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

        self.msg_empty_negative = create_message(protocols_empty, -1)
        self.msg_empty_raw = create_message(protocols_empty, 1)
        self.msg_radiotap_negative = create_message(protocols_with_radiotap, -1)
        self.msg_radiotap_raw = create_message(protocols_with_radiotap, 1)
        self.msg_radiotap_l3_missing = create_message(protocols_with_radiotap, 3)
        self.msg_radiotap_l4 = create_message(protocols_with_radiotap, 4)
        self.msg_ethertype_raw = create_message(protocols_with_ethertype_only, 1)
        self.msg_ethertype_l3 = create_message(protocols_with_ethertype_only, 3)
        self.msg_ethertype_l4 = create_message(protocols_with_ethertype_only, 4)
        self.msg_radiotap_ip_raw = create_message(protocols_with_radiotap_and_ethertype, 1)
        self.msg_radiotap_ip_l3 = create_message(protocols_with_radiotap_and_ethertype, 3)
        self.msg_ethertype_vlan_ip_l3 = create_message(protocols_ethertype_and_vlan, 3)
        self.msg_ethertype_vlan_missing_l2 = create_message(protocols_ethertype_vlan_and_ethertype, 2)
        self.msg_radiotap_vlan_ip_l3 = create_message(protocols_radiotap_ethertype_vlan, 3)
        self.msg_eth_vlan_icmp_l2 = create_message(protocols_ethertype_vlan_and_icmp, 2)
        self.msg_eth_vlan_icmp_l3 = create_message(protocols_ethertype_vlan_and_icmp, 3)
        self.msg_eth_vlan_icmp_l4 = create_message(protocols_ethertype_vlan_and_icmp, 4)
        self.msg_vlan_no_ethertype_icmp_l1 = create_message(protocols_vlan_without_ethertype_icmp, 1)
        self.msg_vlan_no_ethertype_icmp_l2 = create_message(protocols_vlan_without_ethertype_icmp, 2)
        self.msg_vlan_no_ethertype_icmp_l4 = create_message(protocols_vlan_without_ethertype_icmp, 4)
        self.msg_vlan_no_ethertype_ip_l1 = create_message(protocols_vlan_without_ethertype_ip, 1)
        self.msg_vlan_no_ethertype_ip_l2 = create_message(protocols_vlan_without_ethertype_ip, 2)
        self.msg_vlan_no_ethertype_ip_l3 = create_message(protocols_vlan_without_ethertype_ip, 3)
        self.msg_radiotap_eth_vlan_icmp_l1 = create_message(protocols_radiotap_ethertype_vlan_icmp, 1)
        self.msg_radiotap_eth_vlan_icmp_l2 = create_message(protocols_radiotap_ethertype_vlan_icmp, 2)
        self.msg_radiotap_eth_vlan_icmp_l4 = create_message(protocols_radiotap_ethertype_vlan_icmp, 4)
        self.msg_custom_udp_l5 = create_message(protocols_full_stack_custom_udp, 5)

    def test_absolute_layer_negative_no_protocols(self):
        """Test negative layernumber with empty protocols list returns -1."""
        self.assertEqual(-1, self.msg_empty_negative._absoluteLayerNumber)

    def test_absolute_layer_negative_with_protocols(self):
        """Test negative layernumber returns topmost layer index."""
        # ['radiotap', 'ethertype', 'vlan', 'icmp'] -> index 3
        self.assertEqual(3, self.msg_radiotap_negative._absoluteLayerNumber)

    def test_absolute_layer_1_without_radiotap(self):
        """Test layernumber=1 without radiotap returns 0."""
        self.assertEqual(0, self.msg_ethertype_raw._absoluteLayerNumber)

    def test_absolute_layer_1_with_radiotap(self):
        """Test layernumber=1 with radiotap returns index of radiotap + 1."""
        # ['radiotap', 'ethertype', 'ip'] -> index 0 + 1 = 1
        self.assertEqual(1, self.msg_radiotap_ip_raw._absoluteLayerNumber)

    def test_absolute_layer_missing_layer_raises_dissection_invalid(self):
        """Test requesting a layer not present in protocol stack raises DissectionInvalidError."""
        # ['radiotap', 'ethertype', 'vlan', 'icmp'] has no L3 (ip/ipv6/arp)
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_radiotap_l3_missing._absoluteLayerNumber

    def test_absolute_layer_l3_lookup(self):
        """Test semantic lookup of layer 3 (ip)."""
        # ['radiotap', 'ethertype', 'ip'] -> 'ip' is at index 2
        self.assertEqual(2, self.msg_radiotap_ip_l3._absoluteLayerNumber)

    def test_absolute_layer_l3_with_vlan(self):
        """Test semantic lookup of layer 3 across vlan tag."""
        # ['ethertype', 'vlan', 'ip'] -> 'ip' is at index 2
        self.assertEqual(2, self.msg_ethertype_vlan_ip_l3._absoluteLayerNumber)

    def test_absolute_layer_missing_l2_raises(self):
        """Test missing layer 2 (eth/wlan) raises DissectionInvalidError."""
        # ['ethertype', 'vlan', 'ethertype'] has no eth/wlan
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_ethertype_vlan_missing_l2._absoluteLayerNumber

    def test_absolute_layer_l3_with_radiotap_and_vlan(self):
        """Test semantic lookup of layer 3 in stack with radiotap and vlan."""
        # ['radiotap', 'ethertype', 'vlan', 'ethertype', 'ip'] -> 'ip' is at index 4
        self.assertEqual(4, self.msg_radiotap_vlan_ip_l3._absoluteLayerNumber)

    def test_absolute_layer_empty_stack_raw(self):
        """Test boundary condition: empty stack with raw frame request."""
        self.assertEqual(0, self.msg_empty_raw._absoluteLayerNumber)

    def test_absolute_layer_l2_lookup(self):
        """Test semantic lookup of layer 2 (eth)."""
        # ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp'] -> 'eth' is at index 0
        self.assertEqual(0, self.msg_eth_vlan_icmp_l2._absoluteLayerNumber)

    def test_absolute_layer_l3_missing_in_eth_vlan_icmp(self):
        """Test layer 3 lookup when L3 is missing raises DissectionInvalidError."""
        # ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp'] -> no ip/ipv6/arp
        with self.assertRaises(DissectionInvalidError):
            _ = self.msg_eth_vlan_icmp_l3._absoluteLayerNumber

    def test_absolute_layer_l4_lookup(self):
        """Test semantic lookup of layer 4 (icmp)."""
        # ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp'] -> 'icmp' is at index 4
        self.assertEqual(4, self.msg_eth_vlan_icmp_l4._absoluteLayerNumber)

    def test_absolute_layer_l1_in_vlan_without_ethertype(self):
        """Test layer 1 in stack without radiotap."""
        # ['eth', 'vlan', 'icmp'] -> index 0
        self.assertEqual(0, self.msg_vlan_no_ethertype_icmp_l1._absoluteLayerNumber)

    def test_absolute_layer_l2_in_vlan_without_ethertype(self):
        """Test layer 2 (eth) in stack with vlan."""
        # ['eth', 'vlan', 'icmp'] -> 'eth' is at index 0
        self.assertEqual(0, self.msg_vlan_no_ethertype_icmp_l2._absoluteLayerNumber)

    def test_absolute_layer_l3_in_vlan_without_ethertype(self):
        """Test layer 3 (ip) in stack with vlan."""
        # ['eth', 'vlan', 'ip'] -> 'ip' is at index 2
        self.assertEqual(2, self.msg_vlan_no_ethertype_ip_l3._absoluteLayerNumber)

    def test_absolute_layer_l1_radiotap_eth_vlan_icmp(self):
        """Test layer 1 with radiotap."""
        # ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp'] -> radiotap index + 1 = 1
        self.assertEqual(1, self.msg_radiotap_eth_vlan_icmp_l1._absoluteLayerNumber)

    def test_absolute_layer_l2_radiotap_eth_vlan_icmp(self):
        """Test layer 2 (eth) with radiotap."""
        # ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp'] -> 'eth' is at index 1
        self.assertEqual(1, self.msg_radiotap_eth_vlan_icmp_l2._absoluteLayerNumber)

    def test_absolute_layer_l4_radiotap_eth_vlan_icmp(self):
        """Test layer 4 (icmp) with radiotap."""
        # ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp'] -> 'icmp' is at index 4
        self.assertEqual(4, self.msg_radiotap_eth_vlan_icmp_l4._absoluteLayerNumber)

    def test_absolute_layer_above_4_application_payload(self):
        """Test layer 5 (application layer above L4)."""
        # ['eth', 'ip', 'udp', 'custom_udp'] -> L4 is 'udp' at index 2, L5 is index 2 + (5 - 4) = 3
        self.assertEqual(3, self.msg_custom_udp_l5._absoluteLayerNumber)

    def test_absolute_layer_0_invalid_raises_value_error(self):
        """Test requesting layernumber=0 raises ValueError."""
        msg = MockParsedMessage.__new__(MockParsedMessage)
        msg.protocols = ['eth', 'ip', 'udp']
        msg.layernumber = 0
        with self.assertRaises(ValueError):
            _ = msg._absoluteLayerNumber


if __name__ == '__main__':
    unittest.main()
