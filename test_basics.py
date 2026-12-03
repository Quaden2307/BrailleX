"""Quick checks. Run with: python -m unittest"""
import json
import unittest
from pathlib import Path

import braille

ROOT = Path(__file__).parent


class BrailleTest(unittest.TestCase):
    def test_round_trip(self):
        spec = "3456 1 5 235 3456 12 0 5 2356 0 3456 14"  # 1+2 = 3
        self.assertEqual(braille.dots(braille.cells(spec)), spec)

    def test_normalize_drops_layout_blanks(self):
        messy = braille.cells("0 3456 1 0 0 5 2356") + "  \n\n"
        self.assertEqual(braille.dots(braille.normalize(messy)), "3456 1 0 5 2356")

    def test_bad_dot_numbers_are_rejected(self):
        with self.assertRaises(ValueError):
            braille.cells("3459")

    def test_sample_set_is_well_formed(self):
        lines = (ROOT / "data/test/sample.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        self.assertEqual(len(rows), 10, "sample.jsonl is fixed at 10 rows; put new cases in another file")
        for row in rows:
            braille.dots(row["braille"])  # raises on anything that is not a braille cell
            self.assertTrue(row["latex"])


if __name__ == "__main__":
    unittest.main()
