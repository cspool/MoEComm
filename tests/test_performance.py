import unittest

from moecomm.experiments import build_main_results, validate_against_paper
from moecomm.performance import PerformanceSimulator


class PerformanceModelTest(unittest.TestCase):
    def test_large8_breakdown_and_directional_traffic(self):
        simulator = PerformanceSimulator()
        deep = simulator.simulate("L", 8, "DeepEP")
        communication = (
            deep["components_us"]["deepep_wire"] +
            deep["components_us"]["deepep_software_control"]
        )
        self.assertAlmostEqual(
            communication / deep["moe_time_us"], 0.704, delta=0.006
        )
        dy = simulator.simulate("L", 8, "DySHARP")
        self.assertAlmostEqual(
            dy["traffic"]["traffic_ratio_to_deepep"], 0.5625
        )
        self.assertGreater(dy["bandwidth_utilization"], 0.85)

    def test_persistent_timeline_dependencies(self):
        result = PerformanceSimulator().simulate("M", 16, "DySHARP")
        by_tile = {}
        for event in result["timeline"]:
            by_tile.setdefault(event["tile"], {})[event["stage"]] = event
        for stages in by_tile.values():
            self.assertLessEqual(
                stages["Dispatch"]["end_us"], stages["GEMM-1"]["start_us"]
            )
            self.assertLessEqual(
                stages["GEMM-1"]["end_us"], stages["GEMM-2"]["start_us"]
            )
            self.assertLessEqual(
                stages["GEMM-2"]["end_us"], stages["Combine"]["start_us"]
            )

    def test_all_paper_checks_under_ten_percent(self):
        results = build_main_results()
        self.assertTrue(all(row["source_level_backend"] for row in results))
        self.assertTrue(all(row["native_mechanism_ok"] for row in results))
        validation = validate_against_paper(results)
        self.assertTrue(validation["pass"], validation["failed"])
        self.assertLessEqual(validation["maximum_relative_error"], 0.10)
        self.assertLessEqual(
            validation["maximum_holdout_relative_error"], 0.10
        )
        self.assertGreaterEqual(validation["check_count"], 229)

    def test_full_gpu_scale_is_present(self):
        rows = PerformanceSimulator().gpu_curve("S")
        self.assertEqual(
            set(row["logical_gpus"] for row in rows),
            set([4, 8, 16, 32, 64]),
        )
        self.assertTrue(all(row["marker"] == "SIMULATED_MULTI_GPU"
                            for row in rows))

    def test_native_token_timeline(self):
        result = next(
            row for row in build_main_results()
            if row["model"] == "L" and row["topk"] == 8 and
            row["method"] == "DySHARP"
        )
        self.assertEqual(
            result["timeline_backend"],
            "native C++ persistent-task scheduler",
        )
        self.assertEqual(len(result["timeline"]), 64)
        self.assertTrue(all(
            event["native_marker"] == "NATIVE_ACCELSIM_BOOKSIM2"
            for event in result["timeline"]
        ))


if __name__ == "__main__":
    unittest.main()
