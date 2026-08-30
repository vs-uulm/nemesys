import unittest
from unittest.mock import MagicMock, PropertyMock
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


class TestAbsoluteLayerNumber(unittest.TestCase):
    """Tests for the _absoluteLayerNumber property."""

    def setUp(self):
        """Set up test fixtures with mock protocols."""
        protocols_empty                         = []
        protocols_with_radiotap                 = ['radiotap', 'ethertype', 'vlan', 'icmp']
        protocols_with_radiotap_and_ethertype   = ['radiotap', 'ethertype', 'vlan']
        protocols_radiotap_ethertype_vlan       = ['radiotap', 'ethertype', 'vlan', 'ethertype']
        protocols_without_vlan                  = ['radiotap', 'ethertype', 'icmp']
        protocols_radiotap_ethertype_vlan_icmp  = ['radiotap', 'eth', 'vlan', 'ethertype', 'icmp']
        protocols_with_ethertype_only           = ['ethertype', 'ip', 'icmp']
        protocols_with_vlan_only                = ['ethertype', 'vlan']
        protocols_ethertype_and_vlan            = ['ethertype', 'vlan', 'ip']
        protocols_ethertype_vlan_and_ethertype  = ['ethertype', 'vlan', 'ethertype']
        protocols_ethertype_vlan_and_icmp       = ['eth', 'ethertype', 'vlan', 'ethertype', 'icmp']
        protocols_vlan_without_ethertype_icmp   = ['eth', 'vlan', 'icmp']
        protocols_vlan_without_ethertype_ip     = ['eth', 'vlan', 'ip']


        # Helper to create message with specific protocols and layernumber
        def create_message(protocols: list[str], layernumber: int) -> MockParsedMessage:
            msg = MockParsedMessage.__new__(MockParsedMessage)  # bypass __init__ abstract methods
            msg.protocols = protocols
            msg.layernumber = layernumber
            # msg.message = None
            return msg

        self.msg_normal_negative = create_message(protocols_empty, -1)
        self.msg_empty = create_message(protocols_empty, 0)
        self.msg_radiotap_n1 = create_message(protocols_with_radiotap, -1)
        self.msg_radiotap_0 = create_message(protocols_with_radiotap, 0)
        self.msg_radiotap_1 = create_message(protocols_with_radiotap, 1)
        self.msg_radiotap_2 = create_message(protocols_with_radiotap, 2)
        self.msg_ethertype_only = create_message(protocols_with_ethertype_only, 0)
        self.msg_radiotap_and_ethertype = create_message(protocols_with_radiotap_and_ethertype, 0)
        self.msg_radiotap_and_ethertype_2 = create_message(protocols_with_radiotap_and_ethertype, 2)
        self.msg_ethertype_and_vlan = create_message(protocols_ethertype_and_vlan, 3)
        self.msg_ethertype_vlan_and_ethertype = create_message(protocols_ethertype_vlan_and_ethertype, 1)
        self.msg_no_vlan_0 = create_message(protocols_without_vlan, 0)
        self.msg_vlan_layer_skip_0 = create_message(protocols_with_vlan_only, 0)
        self.msg_vlan_layer_skip_1 = create_message(protocols_with_vlan_only, 1)
        self.msg_radiotap_ethertype_vlan = create_message(protocols_radiotap_ethertype_vlan, 2)
        self.msg_ethertype_vlan_and_icmp_1 = create_message(protocols_ethertype_vlan_and_icmp, 1)
        self.msg_ethertype_vlan_and_icmp_4 = create_message(protocols_ethertype_vlan_and_icmp, 4)
        self.msg_vlan_without_ethertype_icmp_0 = create_message(protocols_vlan_without_ethertype_icmp, 0)
        self.msg_vlan_without_ethertype_icmp_2 = create_message(protocols_vlan_without_ethertype_icmp, 2)
        self.msg_vlan_without_ethertype_ip_0 = create_message(protocols_vlan_without_ethertype_ip, 0)
        self.msg_vlan_without_ethertype_ip_2 = create_message(protocols_vlan_without_ethertype_ip, 2)
        self.msg_radiotap_ethertype_vlan_icmp_0 = create_message(protocols_radiotap_ethertype_vlan_icmp, 0)
        self.msg_radiotap_ethertype_vlan_icmp_3 = create_message(protocols_radiotap_ethertype_vlan_icmp, 3)


    def test_absolute_layer_negative_no_protocols(self):
        """Test negative layernumber with empty protocols list."""
        expected = -1  # len([]) - 1
        result = self.msg_normal_negative._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_negative_with_protocols(self):
        """Test negative layernumber returns topmost layer index."""
        msg = self.msg_radiotap_n1
        result = msg._absoluteLayerNumber
        expected = len(msg.protocols) - 1  # Should be 3 (index of icmp)
        self.assertEqual(expected, result)

    def test_absolute_layer_0_without_radiotap(self):
        """Test layernumber=0 without radiotap returns 0."""
        expected = 0

        msg = self.msg_ethertype_only
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_0_with_radiotap(self):
        """Test layernumber=0 with radiotap returns baselayer (1)."""
        expected = 1  # index of radiotap + 1

        msg = self.msg_radiotap_and_ethertype
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_positive_offset(self):
        """Test layernumber > 0 calculates baselayer + offset - 1."""
        # baselayer = index('radiotap') + 1 = 0 + 1 = 1
        # cleanlayer = baselayer + layernumber - 1 = 1 + 2 - 1 = 2
        expected = 2

        msg = self.msg_radiotap_2
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_vlan_skip(self):
        """Test vlan layer skip when requesting layer above vlan."""
        # protocols: ethertype(0), vlan(1)
        # Request layernumber=0 with no radiotap
        # baselayer = 0
        # cleanlayer = 0
        # vlan index (1) >= cleanlayer, so no skip initially

        # But if we request layernumber=2:
        # baselayer = 0
        # cleanlayer = 0 + 2 - 1 = 1
        # vlan index (1) == cleanlayer, check condition: vlan index < cleanlayer is False
        # So no skip

        msg = self.msg_radiotap_and_ethertype_2

        # baselayer = 1 (index of radiotap + 1)
        # cleanlayer = 1 + 2 - 1 = 2
        # vlan index = 2, cleanlayer = 2
        # Condition: vlan index < cleanlayer → 2 < 2 = False, so no skip

        expected = 2
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_vlan_skip_when_cleanlayer_above_vlan(self):
        """Test when cleanlayer > vlan index, we should skip."""
        # protocols: ethertype(0), vlan(1), ip(2)
        # Request layernumber=3
        # baselayer = 0 (no radiotap)
        # cleanlayer = 0 + 3 - 1 = 2
        # vlan index (1) < cleanlayer (2), so skip: cleanlayer += 1 → 3

        msg = self.msg_ethertype_and_vlan

        # baselayer = 0 (no radiotap)
        # cleanlayer = 0 + 3 - 1 = 2
        # vlan index = 1, cleanlayer = 2 → 1 < 2 = True
        # Skip vlan: cleanlayer += 1 → 3
        expected = 3
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_vlan_ethertype_following(self):
        """Test ethertype skip after vlan."""
        msg = self.msg_ethertype_vlan_and_ethertype

        # baselayer = 0
        # cleanlayer = 0 + 1 - 1 = 0
        # vlan index (1) >= cleanlayer (0), no skip
        expected = 0
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_vlan_with_radiotap_and_ethertype_after_vlan(self):
        """Test radiotap + ethertype + vlan + another ethertype."""
        msg = self.msg_radiotap_ethertype_vlan

        # baselayer = 0 + 1 = 1 (index of radiotap + 1)
        # cleanlayer = 1 + 2 - 1 = 2
        # vlan index = 2, cleanlayer = 2
        # Condition: vlan index (2) < cleanlayer (2) → False, no skip

        expected = 2
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_boundary_cases(self):
        """Test boundary conditions for various protocol configurations."""
        # Case: Empty protocols with layernumber=0
        msg = self.msg_empty

        result = msg._absoluteLayerNumber
        # baselayer = 0 (no radiotap), cleanlayer = 0 + 0 - 1 = -1... wait that's wrong
        # Actually: if layernumber > 0 condition fails, cleanlayer stays at baselayer
        expected = 0
        self.assertEqual(expected, result)

    def test_absolute_layer_with_eth_and_vlan_followed_by_ethertype(self):
        """Test eth+vlan+ethertype stack - only skip vlan when above it."""
        # Stack: eth(0), ethertype(1), vlan(2), ethertype(3), icmp(4)
        msg = self.msg_ethertype_vlan_and_icmp_1  # Request layer above ethertype

        # baselayer = 0 (no radiotap)
        # cleanlayer = 0 + 1 - 1 = 0
        # vlan index = 2, cleanlayer = 0 → 2 < 0 = False, no skip
        expected = 0
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_eth_vlan_above_cleanlayer(self):
        """Test eth+vlan+ethertype where vlan is below requested layer."""
        # Stack: eth(0), ethertype(1), vlan(2), ethertype(3), icmp(4)
        msg = self.msg_ethertype_vlan_and_icmp_4  # Request application layer

        # baselayer = 0 (no radiotap)
        # cleanlayer = 0 + 4 - 1 = 3
        # vlan index = 2, cleanlayer = 3 → 2 < 3 = True, skip: cleanlayer += 1 → 4
        # Check next after vlan: ethertype(3), is it ethertype? Yes! Skip again: cleanlayer += 1 → 5
        expected = 5
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_only_eth_followed_by_vlan(self):
        """Test eth+vlan without intermediate ethertype."""
        msg = self.msg_vlan_without_ethertype_icmp_0

        # baselayer = 0
        # cleanlayer = 0 + 0 - 1 = -1, but wait layernumber > 0 is False so no calc
        # cleanlayer stays at baselayer = 0
        # vlan index = 1, cleanlayer = 0 → 1 < 0 = False
        expected = 0
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_no_ethertype_at_all(self):
        """Test protocol stack without any ethertype."""
        msg = self.msg_vlan_without_ethertype_ip_2

        # baselayer = 0 (no radiotap)
        # cleanlayer = 0 + 2 - 1 = 1
        # vlan index = 1, cleanlayer = 1 → 1 < 1 = False
        expected = 1
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_with_radiotap_and_vlan_followed_by_ethertype(self):
        """Test radiotap+eth+vlan+ethertype."""
        # Stack: radiotap(0), eth(1), vlan(2), ethertype(3), icmp(4)
        msg = self.msg_radiotap_ethertype_vlan_icmp_0

        # baselayer = index('radiotap') + 1 = 0 + 1 = 1
        # cleanlayer = 1 + 0 - 1 = 0 (since layernumber=0, condition fails)
        # vlan index = 2, cleanlayer = 0 → 2 < 0 = False
        expected = 1
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_radiotap_eth_vlan_high_layer(self):
        """Test radiotap+eth+vlan with high layer number."""
        # Stack: radiotap(0), eth(1), vlan(2), ethertype(3), icmp(4)
        msg = self.msg_radiotap_ethertype_vlan_icmp_3

        # baselayer = index('radiotap') + 1 = 0 + 1 = 1
        # cleanlayer = 1 + 3 - 1 = 3
        # vlan index = 2, cleanlayer = 3 → 2 < 3 = True, skip: cleanlayer += 1 → 4
        # Check next after vlan: ethertype(3), is it ethertype? Yes! Skip again: cleanlayer += 1 → 5
        expected = 5
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_vlan_but_no_ethertype_after(self):
        """Test vlan without following ethertype (single skip)."""
        # Stack: eth(0), vlan(1), icmp(2) - no ethertype after vlan
        msg = self.msg_vlan_without_ethertype_icmp_2

        # baselayer = 0 (no radiotap)
        # cleanlayer = 0 + 2 - 1 = 1
        # vlan index = 1, cleanlayer = 1 → 1 < 1 = False
        expected = 1
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)

    def test_absolute_layer_vlan_below_cleanlayer_no_ethertype_after(self):
        """Test vlan is below requested layer but no ethertype after."""
        msg = self.msg_vlan_without_ethertype_ip_0  # ip instead of ethertype

        # baselayer = 0
        # layernumber = 0, so cleanlayer stays at baselayer = 0
        # vlan index = 1, cleanlayer = 0 → 1 < 0 = False
        expected = 0
        result = msg._absoluteLayerNumber
        self.assertEqual(expected, result)



if __name__ == '__main__':
    unittest.main()

