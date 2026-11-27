"""Checks that the app labels follow the binary model, with no 4-class mapping."""

import os
import sys
import tempfile
import unittest

APP_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Streamlit")
)
sys.path.insert(0, APP_DIR)

from inference import (  # noqa: E402
    find_model_path,
    label_from_tumor_probability,
    tumor_probability,
)


class TumorProbabilityTests(unittest.TestCase):
    def test_notebook_no_tumor_example(self):
        ## Notebook output: Probability 0.0846 -> No Tumor, confidence 91.54%.
        label, confidence = label_from_tumor_probability(tumor_probability([[0.0846]]))
        self.assertEqual(label, "No tumor")
        self.assertAlmostEqual(confidence, 0.9154, places=4)

    def test_notebook_tumor_example(self):
        ## Notebook output: Probability 0.5689 -> Tumor Detected, confidence 56.89%.
        label, confidence = label_from_tumor_probability(tumor_probability([[0.5689]]))
        self.assertEqual(label, "Tumor detected")
        self.assertAlmostEqual(confidence, 0.5689, places=4)

    def test_threshold_is_strict_greater_than_half(self):
        ## The Flask demo used raw_value > 0.5, so a score of exactly 0.5 is no tumor.
        label, confidence = label_from_tumor_probability(0.5)
        self.assertEqual(label, "No tumor")
        self.assertAlmostEqual(confidence, 0.5, places=6)

    def test_rejects_four_class_scores(self):
        ## A 4-value softmax must not be mapped onto glioma or other invented labels.
        with self.assertRaises(ValueError) as ctx:
            tumor_probability([0.7, 0.1, 0.1, 0.1])
        self.assertIn("single tumor-vs-no-tumor score", str(ctx.exception))
        self.assertIn("4", str(ctx.exception))


class FindModelPathTests(unittest.TestCase):
    def test_missing_weights_return_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(find_model_path(tmp))

    def test_prefers_retrained_weights(self):
        ## model_retrained.h5 is the evaluated binary model, so it wins over model.h5.
        with tempfile.TemporaryDirectory() as tmp:
            models = os.path.join(tmp, "Models")
            os.makedirs(models)
            open(os.path.join(models, "model.h5"), "wb").close()
            open(os.path.join(models, "model_retrained.h5"), "wb").close()
            found = find_model_path(tmp)
            self.assertTrue(found.endswith("model_retrained.h5"))


if __name__ == "__main__":
    unittest.main()
