import tempfile
import unittest
from pathlib import Path

from controller_mapping_report import AREA_RE, DELAY_RE, Measurement, collect, pareto, read_measurement


class ControllerMappingReportTests(unittest.TestCase):
    def test_measurement_patterns_extract_yosys_values(self):
        with tempfile.TemporaryDirectory() as directory:
            area_log = Path(directory) / "area.log"
            timing_log = Path(directory) / "timing.log"
            area_log.write_text("Chip area for module \\top: 123.5\n", encoding="utf-8")
            timing_log.write_text('ABC: WireLoad = "none" Delay = 456.25 ps\n', encoding="utf-8")
            self.assertEqual(read_measurement(area_log, AREA_RE), 123.5)
            self.assertEqual(read_measurement(timing_log, DELAY_RE), 456.25)

    def test_collect_requires_all_18_candidates_and_matching_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for fetch in range(3):
                for arbiter in range(3):
                    for fusion in range(2):
                        for repeat in (1, 2):
                            stem = f"controller_fetch_{fetch}_arbiter_{arbiter}_fusion_{fusion}"
                            (root / f"{stem}_area_{repeat}.log").write_text(
                                f"Chip area for module top: {100 + fetch + arbiter + fusion}\n",
                                encoding="utf-8",
                            )
                            (root / f"{stem}_timing_{repeat}.log").write_text(
                                f'ABC: WireLoad = "none" Delay = {200 + fetch + arbiter + fusion} ps\n',
                                encoding="utf-8",
                            )
            self.assertEqual(len(collect(root)), 36)

    def test_pareto_frontier_keeps_tradeoffs_and_discards_dominated(self):
        rows = [
            Measurement(0, 0, 0, 1, 10.0, 30.0),
            Measurement(0, 1, 0, 1, 11.0, 25.0),
            Measurement(0, 2, 0, 1, 12.0, 35.0),
            Measurement(1, 0, 1, 1, 9.0, 40.0),
        ]
        frontier = pareto(rows, 0)
        self.assertEqual({(r.area, r.delay_ps) for r in frontier}, {(10.0, 30.0), (11.0, 25.0)})


if __name__ == "__main__":
    unittest.main()
