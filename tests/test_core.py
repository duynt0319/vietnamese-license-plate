import unittest
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import cv2
import numpy as np
from src.otsu import otsu_threshold, binarize
from src.evaluation import score_image, summarize, edit_distance
from src.pipeline import Config, order_characters, recognize, rectify
from src.recognition import CharacterClassifier


class OtsuTests(unittest.TestCase):
    def test_reference_masks(self):
        generator = np.random.default_rng(42)
        samples = [np.zeros((20, 20), np.uint8), np.full((20, 20), 180, np.uint8),
                   np.tile(np.array([20, 210], np.uint8), (30, 20)),
                   np.arange(256, dtype=np.uint8).reshape(16, 16)]
        samples += [generator.integers(0, 256, (120, 160), dtype=np.uint8) for _ in range(30)]
        for image in samples:
            expected, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            self.assertEqual(otsu_threshold(image), int(expected))
            np.testing.assert_array_equal(binarize(image, False), mask)

    def test_invalid_input(self):
        for image in [np.array([], dtype=np.uint8).reshape(0, 0), np.ones((2, 2)), np.zeros((2, 2, 3), np.uint8)]:
            with self.assertRaises(ValueError):
                otsu_threshold(image)


class EvaluationTests(unittest.TestCase):
    def test_missed_plate_and_extra_characters(self):
        truth = [{"bbox": [0, 0, 100, 50], "text": "30A-123.45"},
                 {"bbox": [200, 0, 300, 50], "text": "51B45678"}]
        prediction = [{"bbox": [0, 0, 100, 50], "text": "30A123459"}]
        score = score_image(truth, prediction)
        self.assertEqual(score["matched"], 1)
        self.assertEqual(score["exact"], 0)
        self.assertEqual(score["edits"], 9)
        self.assertEqual(score["characters"], 16)

    def test_spatial_matching_ignores_text(self):
        truth = [{"bbox": [0, 0, 10, 10], "text": "A"}]
        predictions = [{"bbox": [20, 0, 30, 10], "text": "A"}]
        score = score_image(truth, predictions)
        self.assertEqual(score["matched"], 0)
        self.assertEqual(score["exact"], 0)

    def test_untrained_metrics_are_null(self):
        score = score_image([{"bbox": [0, 0, 10, 10], "text": "A"}], [])
        self.assertIsNone(summarize([{**score, "elapsed_ms": 1}], False)["plate_exact_match"])
        self.assertEqual(edit_distance("ABC", "AC"), 1)


class PipelineTests(unittest.TestCase):
    def test_two_row_order(self):
        boxes = [[30, 40, 8, 20], [20, 2, 8, 20], [5, 40, 8, 20], [5, 2, 8, 20]]
        self.assertEqual(order_characters(boxes), [boxes[3], boxes[1], boxes[2], boxes[0]])

    def test_empty_scene(self):
        predictions, _, _ = recognize(np.zeros((200, 400, 3), np.uint8), Config())
        self.assertEqual(predictions, [])

    def test_rectification_shape(self):
        image = np.zeros((100, 200, 3), np.uint8)
        crop = rectify(image, np.float32([[10, 10], [160, 10], [160, 60], [10, 60]]))
        self.assertEqual(crop.shape[:2], (50, 150))

    def test_hog_classifier_contract_synthetic_only(self):
        glyphs, labels = [], []
        for letter in ["A", "8"]:
            for thickness in [1, 2, 3]:
                image = np.zeros((50, 40), np.uint8)
                cv2.putText(image, letter, (3, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, thickness)
                glyphs.append(image)
                labels.append(letter)
        classifier = CharacterClassifier().fit(glyphs, labels)
        self.assertEqual(classifier.predict(glyphs), labels)


if __name__ == "__main__":
    unittest.main()
