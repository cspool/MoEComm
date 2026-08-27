import unittest

from moecomm.functional import FunctionalSimulator


class FunctionalSimulationTest(unittest.TestCase):
    def _run_and_check(self, gpus):
        result = FunctionalSimulator(
            logical_gpus=gpus,
            experts=gpus * 2,
            topk=4,
            num_tokens=64,
            tile_tokens=8,
            vector_bytes=128,
        ).run()
        self.assertTrue(result["correct"])
        self.assertEqual(result["marker"], "SIMULATED_MULTI_GPU")
        self.assertLessEqual(result["max_abs_error"], 1.0e-12)
        self.assertEqual(result["tracker"]["combine_ready_tokens"], 64)
        self.assertTrue(result["sm_partition"]["persistent_tb_megakernel"])
        partition = result["sm_partition"]
        self.assertEqual(
            partition["Dispatch"] + partition["GEMM-1"] +
            partition["GEMM-2"] + partition["Combine"],
            132,
        )
        self.assertEqual(result["network"]["reduction_evictions"], 0)
        dispatch = [event for event in result["timeline"]
                    if event["stage"] == "Dispatch"]
        combine = [event for event in result["timeline"]
                   if event["stage"] == "Combine"]
        self.assertTrue(any(
            event["operation"] == "persistent_tb/task" for event in dispatch
        ))
        self.assertTrue(any(
            event["operation"] == "persistent_tb/task" for event in combine
        ))
        overlaps = any(
            max(left["start_us"], right["start_us"]) <
            min(left["end_us"], right["end_us"])
            for left in dispatch for right in combine
        )
        self.assertTrue(overlaps)

    def test_four_logical_gpus(self):
        self._run_and_check(4)

    def test_eight_logical_gpus(self):
        self._run_and_check(8)


if __name__ == "__main__":
    unittest.main()
