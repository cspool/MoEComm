import unittest

from moecomm.config import HardwareConfig
from moecomm.network import SwitchFabric
from moecomm.tracker import TokenTracker


class TrackerAndNetworkTest(unittest.TestCase):
    def test_readiness_gates(self):
        tracker = TokenTracker(topk=2, tile_tokens=2, token_bytes=16)
        tile = tracker.register_dispatch(0, 0, 10, 1.0)
        self.assertFalse(tile.gemm1_ready)
        tracker.register_dispatch(0, 0, 11, 2.0)
        self.assertTrue(tile.gemm1_ready)
        tracker.complete_gemm1(tile.key)
        self.assertTrue(tile.gemm2_ready)
        tokens = tracker.complete_gemm2(tile.key, 4.0)
        self.assertEqual(tokens, [10, 11])
        tracker.notify_output(10, 4.0)
        self.assertFalse(tracker.combine_ready(10))
        tracker.notify_output(10, 5.0)
        self.assertTrue(tracker.combine_ready(10))
        self.assertEqual(tracker.combine_ready_time(10), 5.0)

    def test_switch_multicast_and_reduction(self):
        hardware = HardwareConfig(logical_gpus=4, tile_tokens=8)
        switch = SwitchFabric(hardware)
        # Eight experts, two per GPU.  Experts 2/3 share GPU1, expert4 is GPU2.
        result = switch.schedule_multicast(
            0, [2, 3, 4], total_experts=8, payload_bytes=128,
            token_id=1, multimem_address=0x1000,
        )
        self.assertEqual(set(result["groups"]), set([1, 2]))
        self.assertEqual(len(switch.up[0].intervals), 1)
        self.assertEqual(switch.multicast_replications, 2)
        switch.schedule_reduction(
            0, [2, 3, 4], total_experts=8, payload_bytes=128,
            earliest_us=result["completion_us"], token_id=1,
            multimem_address=0x1000,
        )
        self.assertEqual(switch.reduction_operations, 1)
        self.assertEqual(switch.reduction_evictions, 0)
        operations = set(event["operation"] for event in switch.events)
        self.assertIn("switch/multicast", operations)
        self.assertIn("switch/reduced-result", operations)


if __name__ == "__main__":
    unittest.main()
