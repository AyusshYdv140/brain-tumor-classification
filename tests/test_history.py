import tempfile
import unittest
from pathlib import Path
from history import History

class HistoryTests(unittest.TestCase):
    def test_empty_and_recent(self):
        with tempfile.TemporaryDirectory() as d:
            history = History(Path(d) / "history.sqlite3")
            self.assertEqual(history.recent(), [])
            history.add("resnet18", "label-a", 0.7)
            history.add("resnet18", "label-b", 0.8)
            self.assertEqual(history.recent(1)[0]["label"], "label-b")
            self.assertAlmostEqual(history.recent(1)[0]["confidence"], 0.8)
