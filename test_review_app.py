"""Streamlit regression checks with synthetic data; no API calls or benchmark writes."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import review_evaluation as evaluation
from sentiment_schema import SENTIMENTS

ROOT = Path(__file__).resolve().parent


def synthetic_report():
    example = json.loads((ROOT / "Agent/example-reviews.jsonl").read_text(encoding="utf-8").splitlines()[1])
    # Use application tags, never the examples' starter-taxonomy tags.
    tags = json.loads((ROOT / "tags_scifi.json").read_text(encoding="utf-8"))
    return {
        "schema_version": 1, "status": "complete", "provider": "Synthetic test",
        "model_requested": "synthetic-model", "prompt_versions": {}, "settings": {"split": "dev"},
        "taxonomy": {"definitions": tags, "sentiment": deepcopy(SENTIMENTS),
                     "pacing": {"unmentioned": "No evidence about narrative pace."}},
        "results": [{
            "review_id": example["review_id"], "book_id": example["book_id"],
            "work_id": "synthetic-work", "split": "dev", "text": example["text"],
            "tags": {"status": "valid", "prediction": []},
            "pacing": {"status": "valid", "prediction": "unmentioned"},
            "sentiment": {"status": "valid", "prediction": example["expected"]["sentiment"],
                          "raw_scores": {"score": {"-2": 0.05, "-1": 0.05, "0": 0.1, "1": 0.7, "2": 0.1},
                                         "mixed": 0.5}},
        }],
    }


class ReviewAppTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "synthetic.json"
        patcher = patch.object(evaluation, "RESULTS_DIR", self.directory)
        patcher.start()
        self.addCleanup(patcher.stop)

    def open_app(self, report):
        self.path.write_text(json.dumps(report), encoding="utf-8")
        app = AppTest.from_file(str(ROOT / "review_app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def widget(app, kind, label):
        return next(widget for widget in getattr(app, kind) if widget.label == label)

    def test_explicit_choices_save_zero_false_and_reload(self):
        app = self.open_app(synthetic_report())
        self.assertIsNone(self.widget(app, "selectbox", "Sentiment score").value)
        self.assertIsNone(self.widget(app, "selectbox", "Mixed sentiment").value)
        self.widget(app, "text_input", "Your name or initials").set_value("Tester")
        app.checkbox[1].check()  # Explicitly confirm the empty tag set.
        self.widget(app, "selectbox", "Pacing").select("unmentioned")
        self.widget(app, "selectbox", "Sentiment score").select(0)
        self.widget(app, "button", "Save human labels").click().run()
        self.assertTrue(app.error)
        self.assertNotIn("reference", json.loads(self.path.read_text())["results"][0])

        self.widget(app, "selectbox", "Mixed sentiment").select(False)
        self.widget(app, "button", "Save human labels").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved["results"][0]["reference"]["sentiment"], {"score": 0, "mixed": False})
        self.assertEqual(saved["results"][0]["sentiment"], synthetic_report()["results"][0]["sentiment"])
        self.assertFalse(saved["human_evaluations"]["synthetic-02"][0]["predictions_seen_in_app"])
        self.assertTrue(list((self.directory / ".history" / "synthetic").glob("*.json")))
        self.widget(app, "button", "Reload file").click().run()
        self.assertEqual(self.widget(app, "selectbox", "Sentiment score").value, 0)
        self.assertIs(self.widget(app, "selectbox", "Mixed sentiment").value, False)

    def test_predictions_and_metrics_keep_score_mixed_and_failures_separate(self):
        report = synthetic_report()
        row = report["results"][0]
        row["reference"] = {"tags": [], "sentiment": {"score": 0, "mixed": True}, "pacing": "unmentioned"}
        failed = deepcopy(row)
        failed["review_id"] = "synthetic-failure"
        failed["sentiment"] = {"status": "failed", "prediction": None}
        report["results"].append(failed)
        app = self.open_app(report)
        self.widget(app, "checkbox", "Show method predictions").check().run()
        self.assertFalse(app.exception)
        displayed = [element.value for element in app.markdown]
        self.assertIn("+1 Positive", displayed)
        self.assertIn("Mixed sentiment: No", displayed)
        probabilities = next(frame.value for frame in app.dataframe if "Probability" in frame.value.columns)
        self.assertEqual(probabilities["Sentiment score"].str.split().str[0].tolist(), ["-2", "-1", "0", "+1", "+2"])
        metrics = next(frame.value.iloc[0] for frame in app.dataframe if "joint_accuracy" in frame.value.columns)
        self.assertEqual(metrics["shared_labeled_reviews"], 2)
        self.assertEqual(metrics["valid_coverage"], 0.5)
        self.assertEqual(metrics["joint_accuracy"], 0)
        self.assertEqual(metrics["mixed_true_F1"], 0)
        self.assertEqual(metrics["mean_absolute_score_error"], 1)
        self.assertEqual(metrics["score_error_sample_count"], 1)

    def test_legacy_report_keeps_its_labels_and_disables_current_inference(self):
        report = synthetic_report()
        report["taxonomy"]["sentiment"] = {"positive": "Favorable", "negative": "Unfavorable"}
        row = report["results"][0]
        row["sentiment"] = {"status": "valid", "prediction": "positive", "raw_scores": {"positive": 0.8, "negative": 0.2}}
        row["reference"] = {"tags": [], "sentiment": "negative", "pacing": "unmentioned"}
        app = self.open_app(report)
        self.assertEqual(self.widget(app, "selectbox", "Sentiment").value, "negative")
        self.assertNotIn("Sentiment score", [widget.label for widget in app.selectbox])
        self.assertTrue(self.widget(app, "button", "Run Jev and save attempt").disabled)
        self.assertTrue(any("Historical report" in warning.value for warning in app.warning))
        self.widget(app, "checkbox", "Show method predictions").check().run()
        self.assertFalse(app.exception)
        self.assertEqual(json.loads(self.path.read_text()), report)


if __name__ == "__main__":
    unittest.main()
