"""Quick checks. Run with: python -m unittest"""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import braille
import evaluate
import metrics
import models
import plots
from models import get_translator

ROOT = Path(__file__).parent


def unready():
    """A stand-in model whose weights are missing, so the tests do not depend on Mark's models."""
    raise FileNotFoundError("weights/none.pt not found")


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


class MetricsTest(unittest.TestCase):
    def test_norm_latex_removes_all_whitespace(self):
        self.assertEqual(metrics.norm_latex(" 3 \\times 5\n"), "3\\times5")

    def test_edit_distance(self):
        self.assertEqual(metrics.edit_distance("kitten", "sitting"), 3)

    def test_cer_is_summed_over_the_set(self):
        self.assertEqual(metrics.cer(["ab", "abc"], ["ab", "abd"]), 1 / 5)
        self.assertEqual(metrics.cer(["abcd"], ["a"]), 3.0)  # can go above 1
        self.assertEqual(metrics.cer(["x"], [""]), 0.0)

    def test_exact(self):
        self.assertEqual(metrics.exact(["a", "b"], ["a", "c"]), 0.5)


class LookupTest(unittest.TestCase):
    def test_sample_set_scores_8_of_10(self):
        translate = get_translator("lookup").translate
        lines = (ROOT / "data/test/sample.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        failed = [row["id"] for row in rows
                  if metrics.norm_latex(translate(row["braille"])) != metrics.norm_latex(row["latex"])]
        self.assertEqual(failed, ["sample-09", "sample-10"])  # fraction and power, by design

    def test_numeric_mode(self):
        translate = get_translator("lookup").translate
        self.assertEqual(translate(braille.cells("3456 1 12")), "12")      # digits to the last cell
        self.assertEqual(translate(braille.cells("3456 12 56 1")), "2a")   # grade 1 ends the number
        self.assertEqual(translate(braille.cells("1 12")), "ab")           # letters without 3456

    def test_unknown_cell_is_a_question_mark(self):
        translate = get_translator("lookup").translate
        self.assertEqual(translate(braille.cells("3456 1 123456 / 5")), "1?\n?")
        # one unreadable cell inside a number: the digits after it stay digits
        self.assertEqual(translate(braille.cells("3456 1 12 123456 145 15")), "12?45")


class EvaluateTest(unittest.TestCase):
    def test_lookup_on_sample(self):
        n, cer, exact = evaluate.score("translate", "lookup", "sample")
        self.assertEqual((n, exact), (10, 0.8))
        self.assertGreater(cer, 0)

    @mock.patch.dict(models.TRANSLATORS, {"unready": unready})
    @mock.patch.dict(models.READERS, {"unready": unready})
    def test_problems_exit_with_a_message(self):
        for stage, model, test in [
            ("translate", "nope", "sample"),      # unknown model
            ("translate", "lookup", "nope"),      # unknown test set
            ("vision", "unready", "sample"),      # sample has no images
            ("e2e", "unready", "sample"),
            ("translate", "unready", "sample"),   # model not ready yet
        ]:
            with self.assertRaises(SystemExit) as caught:
                evaluate.score(stage, model, test)
            self.assertIsInstance(caught.exception.code, str)  # a message, not an exit status


class PlotsTest(unittest.TestCase):
    def test_read_latest_keeps_the_newest_row_and_drops_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            path.write_text(
                "timestamp,stage,model,test_set,n,cer,exact\n"
                "2026-01-02T00:00:00,translate,lookup,clean,5,0.2,0.6\n"
                "2026-01-01T00:00:00,translate,lookup,clean,5,0.5,0.1\n"
                "2026-01-03T00:00:00,translate,lookup,sample,10,0.2,0.8\n",
                encoding="utf-8")
            latest = plots.read_latest(path)
        self.assertEqual(latest[["test_set", "exact"]].values.tolist(), [["clean", 0.6]])


class AppTest(unittest.TestCase):
    @mock.patch.dict(models.TRANSLATORS, {"unready": unready})
    @mock.patch.dict(models.READERS, {"unready": unready}, clear=True)
    def test_app_runs_and_warns_when_a_model_is_not_ready(self):
        from streamlit.testing.v1 import AppTest as StreamlitApp

        app = StreamlitApp.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.code[-1].value, "1+2")  # the example braille through the lookup baseline

        # "3 x 5", a blank, "4": the blank must survive math mode, the space after \times must not double
        app.text_area[0].set_value(braille.cells("3456 14 5 236 3456 15 0 3456 145")).run()
        self.assertIn("3\\times 5\\ 4", app.latex[-1].value)

        page = io.BytesIO()
        plots.plt.imsave(page, [[0, 1], [1, 0]], format="png")
        app.file_uploader[0].upload("page.png", page.getvalue(), "image/png").run()
        self.assertFalse(app.exception)
        self.assertIn("Reader 'unready' is not ready yet", app.warning[0].value)

        app.sidebar.selectbox[1].select("unready").run()
        self.assertFalse(app.exception)
        self.assertIn("Translator 'unready' is not ready yet", app.warning[-1].value)


if __name__ == "__main__":
    unittest.main()
