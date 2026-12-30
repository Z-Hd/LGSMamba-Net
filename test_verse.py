import json
import tempfile
import unittest
from pathlib import Path

import verse


class TestVerSe(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / "split.json"
            groups = {"train": ["b", "a"], "val": ["c"], "test": ["d"]}
            split.write_text(json.dumps(groups))
            for case in "abcd":
                for suffix in (".npz", ".pkl"):
                    (root / (case + suffix)).touch()
            paths = verse.read_split(root, split)
            self.assertEqual([Path(p).stem for p in paths["train"]], ["b", "a"])
            verse.check_predictions(["d"], split)
            for names in ([], ["d", "d"], ["a"], ["d", "a"]):
                with self.assertRaises(ValueError):
                    verse.check_predictions(names, split)
            for invalid in ([], ["b"], ["missing"]):
                groups["test"] = invalid
                split.write_text(json.dumps(groups))
                with self.assertRaises(ValueError):
                    verse.read_split(root, split)
