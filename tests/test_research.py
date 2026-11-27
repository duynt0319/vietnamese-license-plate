import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
import cv2
import numpy as np

from src.evaluation import aligned_characters, score_image, summarize
from src.experiments import benchmark_otsu, checksum, prepare_study_rows, run_study
from src.pretrained import (MODEL_FILES, PRETRAINED_VARIANTS, PretrainedReader,
                            TextReading, decode_text_result, prepare_ocr_input)
from src.pipeline import write_image
from src.training_data import write_json


def ocr_result(texts, scores=None):
    return SimpleNamespace(boxes=np.array([[[10, 10 + index * 40], [100, 10 + index * 40],
                                            [100, 35 + index * 40], [10, 35 + index * 40]]
                                           for index in range(len(texts))], dtype=np.float32),
                           txts=texts, scores=scores or [.95] * len(texts))


class PretrainedTests(unittest.TestCase):
    def test_preprocessing_uses_numpy_otsu_and_removes_actual_ablation_blocks(self):
        image = np.full((60, 200, 3), 220, np.uint8)
        cv2.putText(image, '30A', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (10, 10, 10), 2)
        with patch('cv2.threshold', side_effect=AssertionError('Otsu must not wrap OpenCV')):
            _, processed, full = prepare_ocr_input(image)
        self.assertEqual(processed.ndim, 3)
        self.assertEqual(full['threshold_algorithm'], 'otsu_numpy')
        for variant in PRETRAINED_VARIANTS:
            _, output, debug = prepare_ocr_input(image, variant)
            if variant == 'pretrained_raw':
                self.assertIsNone(output)
                self.assertNotIn('luminance', debug)
            if variant == 'pretrained_no_equalize':
                self.assertNotIn('equalized', debug)
            if variant == 'pretrained_no_closing':
                self.assertNotIn('closing', debug)
            if variant == 'pretrained_fixed128':
                self.assertEqual(debug['threshold'], 128)

    def test_text_line_reading_retains_unicode_and_low_confidence_predictions(self):
        reading = decode_text_result(ocr_result(['60MĐ1', '01835']))
        self.assertEqual(reading.text, '60MĐ101835')
        self.assertEqual(reading.rows, ['60MĐ1', '01835'])
        low = decode_text_result(ocr_result(['30A12345'], [.2]))
        self.assertFalse(low.accepted)
        self.assertEqual(low.text, '30A12345')
        self.assertEqual(decode_text_result(SimpleNamespace(boxes=None, txts=None)).text, None)

    def test_fallback_never_uses_ground_truth_to_choose_an_ocr_result(self):
        reader = object.__new__(PretrainedReader)
        raw = TextReading('30A12345', '30A12345', .9, True, ['30A12345'], [])
        different = TextReading('30A99999', '30A99999', .99, True, ['30A99999'], [])
        reader.read = lambda image: different
        image = np.full((60, 200, 3), 230, np.uint8)
        result = reader.read_variant(image, raw_reading=raw)
        self.assertEqual(result['text'], raw.text)
        self.assertFalse(result['used_preprocessing'])
        reader.read = lambda image: raw
        low = TextReading('ZZ', 'ZZ', .1, False, ['ZZ'], [])
        result = reader.read_variant(image, raw_reading=low)
        self.assertEqual(result['text'], raw.text)
        self.assertTrue(result['used_preprocessing'])

    def test_detector_letterbox_maps_coordinates_and_rgb_channels(self):
        class Session:
            def run(self, names, feed):
                self.tensor = feed['images']
                return [np.array([[0, 160, 240, 320, 320, 0, .9],
                                  [0, 0, 0, 20, 20, 0, .1]], dtype=np.float32)]
        reader = object.__new__(PretrainedReader)
        reader.detector = Session()
        image = np.full((200, 400, 3), (10, 20, 30), np.uint8)
        boxes, _ = reader.detect(image)
        self.assertEqual(boxes[0]['bbox'], [100, 50, 200, 100])
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(float(reader.detector.tensor[0, 0, 160, 0]), 30 / 255, places=6)


class ResearchTests(unittest.TestCase):
    def test_character_alignment_counts_insertions_and_missed_plates(self):
        self.assertEqual(aligned_characters('AB', 'XAB'),
                         dict(character_matches=2, substitutions=0, deletions=0, insertions=1))
        truth = [{'bbox': [0, 0, 10, 10], 'text': 'AB'}]
        prediction = [{'bbox': [0, 0, 10, 10], 'text': 'XAB'}]
        summary = summarize([dict(score_image(truth, prediction), elapsed_ms=1)], True)
        self.assertEqual(summary['character_accuracy'], 1)
        self.assertEqual(summary['character_error_rate'], .5)
        missed = summarize([dict(score_image(truth, []), elapsed_ms=1)], True)
        self.assertEqual(missed['character_accuracy'], 0)
        self.assertEqual(missed['character_error_rate'], 1)

    def fixture(self, root):
        records = []
        for index, text in enumerate(['30A12345', '30A54321']):
            image = np.full((60, 200, 3), 255, np.uint8)
            cv2.putText(image, text, (2, 45), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
            path = root / f'plate{index}.png'
            write_image(path, image)
            records.append({'image': path.name, 'group_id': 'vehicle' + str(index),
                            'input_kind': 'plate_crop', 'image_sha256': checksum(path),
                            'plates': [{'bbox': [0, 0, 200, 60], 'text': text}]})
        write_json(root / 'manifest.json', records)
        write_json(root / 'configs/default.json', {})
        for name in MODEL_FILES:
            path = root / 'models/pretrained' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture only, not a real ONNX model')
        model = root / 'model.joblib'
        model.write_bytes(b'fixture checkpoint')
        write_json(str(model) + '.metadata.json', {'model_sha256': checksum(model)})
        return records, model

    def test_study_freezes_same_samples_and_does_not_drop_segmentation_failures(self):
        class Reader:
            def recognize(self, image, method, crop_input=False):
                return [{'bbox': [0, 0, 200, 60], 'text': '30A12345'}], {}, 2.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, model = self.fixture(root)
            failed = {'text': None, 'elapsed_ms': 1.0, 'status': 'no_characters'}
            with patch('src.experiments.recognize_plate', return_value=failed):
                report = run_study(root / 'manifest.json', model, object(), Reader(), root,
                                   root / 'output', limit=2, warmup=0)
            self.assertEqual(len(report['reports']), 6)
            self.assertEqual(report['selected_images'], 2)
            self.assertEqual(report['reports'][0]['summary']['plate_exact_match'], 0)
            self.assertEqual(report['reports'][0]['summary']['character_error_rate'], 1)
            self.assertEqual(report['reports'][1]['summary']['plate_exact_match'], .5)
            selections = [{row['image'] for row in item['images']} for item in report['reports']]
            self.assertTrue(all(selection == selections[0] for selection in selections))
            self.assertTrue(all(item['summary']['localization_recall'] is None for item in report['reports']))
            self.assertTrue((root / 'output/summary.csv').exists())
            self.assertTrue((root / 'output/summary.json').exists())

    def test_crop_detection_guard_overlap_exclusion_and_otsu_actual_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'Crop-only'):
                prepare_study_rows(root / 'manifest.json', 'end-to-end', 2, 42)
            selected, excluded = prepare_study_rows(root / 'manifest.json', 'crop', 2, 42,
                                                    train_groups={'30A12345'})
            self.assertEqual(len(selected), 1)
            self.assertEqual(excluded, ['plate0.png'])
            result = benchmark_otsu(root / 'manifest.json', root / 'output', limit=2, repeats=5)
            self.assertEqual(result['matching_thresholds'], 2)
            self.assertEqual(result['matching_masks'], 2)
            self.assertTrue(all(item['numpy_median_ms'] > 0 for item in result['records']))


if __name__ == '__main__':
    unittest.main()
