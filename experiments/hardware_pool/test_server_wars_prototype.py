import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "server-wars" / "index.html"
DOC = ROOT / "docs" / "server-wars" / "README.md"

class ServerWarsPrototypeTests(unittest.TestCase):
    def test_page_and_docs_exist(self):
        self.assertTrue(PAGE.is_file())
        self.assertTrue(DOC.is_file())

    def test_eight_hardware_factions_are_declared(self):
        page = PAGE.read_text(encoding="utf-8")
        self.assertIn("XEON / RED", page)
        self.assertIn("XEON / BLUE", page)
        self.assertIn("EPYC / GREEN", page)
        self.assertIn("EPYC / GOLD", page)
        self.assertIn("ARM / VIOLET", page)
        self.assertIn("ARM / CYAN", page)
        self.assertIn("GPU / WHITE", page)
        self.assertIn("GPU / MAGENTA", page)

    def test_status_integration_is_read_only(self):
        page = PAGE.read_text(encoding="utf-8")
        doc = DOC.read_text(encoding="utf-8")
        self.assertIn("/api/v1/status", page)
        self.assertIn("no remote orders are sent", page)
        self.assertIn("does **not** send commands", doc)

    def test_play_controls_and_3d_engine(self):
        page = PAGE.read_text(encoding="utf-8")
        for token in ("three.module.js", "OrbitControls", "resetBattle", "aiStep", "Pause", "New battle"):
            self.assertIn(token, page)

if __name__ == "__main__":
    unittest.main()
