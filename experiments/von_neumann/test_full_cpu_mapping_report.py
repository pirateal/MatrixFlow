import tempfile
import unittest
from pathlib import Path

from full_cpu_mapping_report import collect, pareto, read_measurement


AREA_SAMPLE = """
Chip area for module cpu: 35308.042000
"""
TIMING_SAMPLE = """
ABC: WireLoad = "none"  Gates = 100  Cap = 3.3 ff  Area = 123.0  Delay = 996.19 ps
"""


class FullCpuMappingReportTests(unittest.TestCase):
    def test_reads_area_only_and_timing_only_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.log"
            path.write_text(AREA_SAMPLE, encoding="utf-8")
            self.assertEqual(read_measurement(path), (35308.042, None))
            path.write_text(TIMING_SAMPLE, encoding="utf-8")
            self.assertEqual(read_measurement(path), (None, 996.19))

    def test_collects_all_eight_configs_and_requires_exact_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rf in range(4):
                for fusion in range(2):
                    for repeat in (1, 2):
                        (root / f"full_cpu_rf_{rf}_fusion_{fusion}_area_{repeat}.log").write_text(
                            AREA_SAMPLE, encoding="utf-8"
                        )
                        (root / f"full_cpu_rf_{rf}_fusion_{fusion}_timing_{repeat}.log").write_text(
                            TIMING_SAMPLE, encoding="utf-8"
                        )
            rows = collect(root)
            self.assertEqual(len(rows), 8)
            (root / "full_cpu_rf_3_fusion_1_timing_2.log").write_text(
                TIMING_SAMPLE.replace("996.19", "997.19"), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                collect(root)

    def test_pareto_frontier(self):
        rows = [
            {"rf_layout": 0, "fusion": 0, "area": 100.0, "delay_ps": 200.0},
            {"rf_layout": 1, "fusion": 0, "area": 110.0, "delay_ps": 210.0},
            {"rf_layout": 2, "fusion": 0, "area": 90.0, "delay_ps": 220.0},
        ]
        self.assertEqual(pareto(rows), [rows[0], rows[2]])


if __name__ == "__main__":
    unittest.main()
