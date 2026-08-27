import unittest

from moecomm.addressing import DynamicAddressManager
from moecomm.packet import COMBINE, DISPATCH, DynamicPacket, PacketFormat


class PacketAndAddressingTest(unittest.TestCase):
    def test_packet_fields_and_payload_efficiency(self):
        packet_format = PacketFormat()
        packet = DynamicPacket(0x1234, DISPATCH, range(8), 128)
        packet.validate(packet_format)
        self.assertAlmostEqual(
            packet_format.payload_efficiency(16, 8, "dynamic"),
            1.0 / 3.25,
        )
        self.assertAlmostEqual(
            packet_format.payload_efficiency(128, 8, "dynamic"),
            8.0 / 10.25,
        )
        self.assertGreater(
            packet_format.payload_efficiency(64, 8, "dynamic"),
            packet_format.payload_efficiency(64, 8, "explicit"),
        )
        DynamicPacket(0x1234, COMBINE, range(8), 128).validate(packet_format)

    def test_dense_per_expert_mapping_reused_by_combine(self):
        manager = DynamicAddressManager(0, block_size=128, tlb_entries=2)
        translations = []
        for token in (7, 3, 11):
            address = manager.multimem_address(token)
            translations.append(manager.dispatch_store(2, address, token))
        self.assertEqual(
            [item.layout_index for item in translations], [0, 1, 2]
        )
        value, translation = manager.combine_load(
            2, manager.multimem_address(3)
        )
        self.assertEqual(value, 3)
        self.assertEqual(translation.layout_index, 1)
        self.assertEqual(translation.algebraic_index, 3)


if __name__ == "__main__":
    unittest.main()
