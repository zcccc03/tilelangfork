"""CPU-only numerical checks for reporting units, useful work and peak scope."""

import unittest

from benchmark_metrics import nominal_compute_peak, timing_metrics, timing_summary


class BenchmarkMetricsTest(unittest.TestCase):
    def setUp(self):
        self.peak = nominal_compute_peak("Ascend950PR_9579", 28)

    def test_returned_f02_event_median(self):
        value = timing_metrics((64, 128, 256), 8192, 8192, 0.35292379856109624, 0.3530295435587565, self.peak)
        self.assertEqual(value["useful_flops"], 60129542144)
        self.assertAlmostEqual(value["effective_tflops_median"], 170.375, places=3)
        self.assertAlmostEqual(value["mfu_percent_median"], value["effective_tflops_median"] / 378 * 100)
        self.assertIn("352.924 us; effective=170.38 TFLOPS; MFU=45.07%", timing_summary("F02", 0.35292379856109624, value))

    def test_millisecond_conversion_and_mean(self):
        value = timing_metrics((1000,), 1000, 500, 1.0, 2.0, self.peak)
        self.assertEqual(value["effective_tflops_median"], 1.0)
        self.assertEqual(value["effective_tflops_mean"], 0.5)

    def test_padding_is_excluded_and_mfu_is_not_clamped(self):
        value = timing_metrics((63, 77, 111, 280), 8192, 8192, 0.001, 0.001, self.peak)
        self.assertEqual(value["useful_flops"], 2 * 531 * 8192**2)
        self.assertGreater(value["mfu_percent_median"], 100)

    def test_unknown_sku_or_core_count_keeps_throughput_without_mfu(self):
        for name, count in (("Ascend950", 28), ("Ascend950PR_9579", 32), ("Ascend950PR_9579", None)):
            peak = nominal_compute_peak(name, count)
            value = timing_metrics((64,), 8192, 8192, 0.1, 0.1, peak)
            self.assertIsNone(value["mfu_percent_median"])
            self.assertGreater(value["effective_tflops_median"], 0)
            self.assertIn("MFU=N/A", timing_summary("F01", 0.1, value))

    def test_peak_is_full_chip(self):
        self.assertEqual(self.peak["peak_tflops"], 378.0)
        self.assertFalse(self.peak["launch_core_scaling"])

    def test_invalid_times_and_peak(self):
        for bad in (0, -1, float("nan"), float("inf")):
            for times in ((bad, 1), (1, bad)):
                with self.assertRaises(ValueError):
                    timing_metrics((64,), 8192, 8192, *times, self.peak)
            with self.assertRaises(ValueError):
                timing_metrics((64,), 8192, 8192, 1, 1, {**self.peak, "peak_tflops": bad})

    def test_invalid_shapes(self):
        for sizes, k, n in (((), 1, 1), ((0,), 1, 1), ((1,), -1, 1), ((1,), 1, 1.5)):
            with self.assertRaises(ValueError):
                timing_metrics(sizes, k, n, 1, 1, self.peak)

    def test_f06_counts_valid_n4_without_cube_padding(self):
        value = timing_metrics((256, 256), 256, 4, 0.01, 0.01, self.peak)
        self.assertEqual(value["useful_flops"], 1048576)
        self.assertAlmostEqual(value["effective_tflops_median"], 0.1048576)
        self.assertAlmostEqual(value["mfu_percent_median"], 0.1048576 / 378 * 100)
        self.assertEqual(value["mfu_peak_tflops"], 378.0)

    def test_f07_uses_its_own_k_n_for_mfu(self):
        value = timing_metrics((128,) * 32, 7168, 4096, 1.0, 1.0, self.peak)
        self.assertEqual(value["useful_flops"], 240518168576)
        self.assertAlmostEqual(value["effective_tflops_median"], 240.518168576)


if __name__ == "__main__":
    unittest.main()
