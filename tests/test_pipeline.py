import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import cv2
import numpy as np

from app import check_splits, load_glyph_manifest, validate_box, train
from src.pipeline import (Config, config_for, decode_image, detect_plates, ordered_corners,
                          prepare_mask, recognize_plate, segment_characters, segments_from_mask, write_image)
from src.evaluation import score_image, summarize


def plate_fixture(two_rows=False):
    image = np.full((160 if two_rows else 100, 350, 3), 255, np.uint8)
    if two_rows:
        cv2.putText(image, '30A', (70, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
        cv2.putText(image, '12345', (35, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    else:
        cv2.putText(image, '30A12345', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    return image


class TwoStageTests(unittest.TestCase):
    def test_detection_filters_window_grid_and_colored_timestamp(self):
        scene = np.full((640, 900, 3), 70, np.uint8)
        for left in range(460, 880, 45):
            for top in range(35, 230, 40):
                cv2.rectangle(scene, (left, top), (left + 35, top + 28), (220, 220, 220), 2)
        cv2.putText(scene, '12/09/2019 08:12', (400, 600), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 128, 255), 1)
        plate = np.full((60, 250, 3), 245, np.uint8)
        cv2.putText(plate, '30A12345', (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 2)
        scene[350:410, 120:370] = plate
        candidates, debug = detect_plates(scene, Config())
        self.assertEqual(len(candidates), 1)
        from src.pipeline import box_iou
        self.assertGreaterEqual(box_iou(candidates[0]['bbox'], [120, 350, 370, 410]), .5)
        scene[350:410, 120:370] = 70
        self.assertEqual(detect_plates(scene, Config())[0], [])
        self.assertGreater(debug['proposal_count'], debug['validated_count'])

    def test_detection_retains_bright_text_on_blue_and_dark_text_on_yellow(self):
        from src.pipeline import box_iou
        for background, foreground in [((190, 60, 10), (255, 255, 255)),
                                        ((0, 220, 240), (10, 10, 10))]:
            scene = np.full((320, 600, 3), 60, np.uint8)
            plate = np.full((60, 250, 3), background, np.uint8)
            cv2.putText(plate, '30A12345', (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, foreground, 2)
            scene[140:200, 160:410] = plate
            candidates, _ = detect_plates(scene, Config())
            self.assertTrue(candidates)
            self.assertGreaterEqual(max(box_iou(item['bbox'], [160, 140, 410, 200]) for item in candidates), .5)

    def test_dark_surround_does_not_invert_a_light_plate(self):
        image = np.full((120, 400, 3), 20, np.uint8)
        cv2.rectangle(image, (40, 30), (285, 100), (240, 240, 240), -1)
        cv2.putText(image, 'AB12345', (55, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        result = recognize_plate(image, Config())
        self.assertFalse(result['polarity_inverted'])
        self.assertEqual(result['character_count'], 7)
        self.assertTrue(all(box[0] > 40 for box in result['character_boxes']))
        self.assertEqual(image[0, 0, 0], 20)

    def test_projection_separates_a_thin_bridge_between_letters(self):
        mask = np.zeros((120, 400), np.uint8)
        cv2.putText(mask, 'AB12345', (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 3)
        _, original_boxes = segments_from_mask(mask, Config())
        first, second = original_boxes[:2]
        cv2.line(mask, (first[0] + first[2] - 1, 65), (second[0], 65), 255, 1)
        crops, boxes = segments_from_mask(mask, Config())
        self.assertEqual(len(crops), 7)
        self.assertEqual([box[0] for box in boxes], sorted(box[0] for box in boxes))
        self.assertTrue(all(np.any(crop) for crop in crops))

    def test_detection_invariant_across_ablation(self):
        scene = np.full((300, 600, 3), 60, np.uint8)
        plate = plate_fixture()
        scene[100:200, 100:450] = plate
        baseline, baseline_debug = detect_plates(scene, config_for('baseline'))
        self.assertTrue(baseline)
        for method in ['clahe', 'adaptive', 'proposed']:
            candidates, debug = detect_plates(scene, config_for(method))
            self.assertEqual(candidates, baseline)
            for key in baseline_debug:
                np.testing.assert_array_equal(debug[key], baseline_debug[key])

    def test_one_and_two_rows_actual_segmentation(self):
        for two_rows in [False, True]:
            crops, boxes, mask = segment_characters(plate_fixture(two_rows), Config())
            self.assertEqual(len(crops), 8)
            if two_rows:
                self.assertLess(max(box[1] for box in boxes[:3]), min(box[1] for box in boxes[3:]))
                self.assertEqual([box[0] for box in boxes[:3]], sorted(box[0] for box in boxes[:3]))
                self.assertEqual([box[0] for box in boxes[3:]], sorted(box[0] for box in boxes[3:]))

    def test_invalid_geometry_and_image(self):
        for points in [np.zeros((4, 2)), [[0, 0], [10, 0], [20, 0], [30, 0]],
                       [[-1, 0], [10, 0], [10, 10], [0, 10]]]:
            with self.assertRaises(ValueError):
                ordered_corners(points, (100, 100, 3))
        for raw in [b'', b'not an image']:
            with self.assertRaises(ValueError):
                decode_image(raw)

    def test_missing_model_is_distinct_from_no_glyphs(self):
        result = recognize_plate(plate_fixture(), Config())
        self.assertEqual(result['status'], 'model_missing')
        self.assertIsNone(result['text'])
        self.assertEqual(result['character_count'], 8)
        self.assertIn('rectification_status', result)

    def test_config_validation_and_variants(self):
        for settings in [{'adaptive_block': 4}, {'max_width': -2}, {'clahe_clip': float('nan')}]:
            with self.assertRaises(ValueError):
                Config(**settings)
        for method in ['baseline', 'clahe', 'adaptive', 'proposed']:
            mask, debug = prepare_mask(plate_fixture(), config_for(method))
            self.assertEqual(set(np.unique(mask)), {0, 255})
            self.assertEqual('clahe' in debug, method in ['clahe', 'proposed'])

    def test_unicode_image_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'biển số.png'
            write_image(path, plate_fixture())
            decoded = decode_image(path.read_bytes())
            self.assertEqual(decoded.shape, plate_fixture().shape)


class DatasetAndMetricTests(unittest.TestCase):
    def test_training_report_distinguishes_train_and_validation_and_rejects_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, thickness in [('train', 1), ('validation', 3)]:
                for character in ['A', '8']:
                    image = np.full((60, 50, 3), 255, np.uint8)
                    cv2.putText(image, character, (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), thickness)
                    write_image(root / split / character / 'glyph.png', image)
            output = root / 'model.joblib'
            args = SimpleNamespace(characters=root / 'train', glyph_manifest=None, config=None,
                                   white_foreground=False, classifier='svm', output=str(output),
                                   data_kind='synthetic', validation_characters=root / 'validation', test_characters=None)
            train(args)
            report = json.loads(Path(str(output) + '.metadata.json').read_text())
            self.assertEqual(set(report['scores']), {'train', 'validation'})
            self.assertEqual(report['scores']['validation']['samples'], 2)
            self.assertGreaterEqual(report['fit_seconds'], 0)
            self.assertEqual(report['data_kind'], 'synthetic')
            args.validation_characters = root / 'train'
            with self.assertRaisesRegex(ValueError, 'overlap'):
                train(args)

    def test_whole_plate_training_variants_keep_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plate = np.full((60, 120, 3), 255, np.uint8)
            cv2.putText(plate, 'AB', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            write_image(root / 'plate.png', plate)
            record = {'image': 'plate.png', 'group_id': 'car1', 'split': 'train',
                      'characters': [{'bbox': [8, 20, 30, 49], 'label': 'A', 'verified': True},
                                     {'bbox': [30, 20, 53, 49], 'label': 'B', 'verified': True}]}
            (root / 'glyphs.json').write_text(json.dumps([record]))
            images, labels, lineage = load_glyph_manifest(root / 'glyphs.json')
            self.assertEqual(len(images), 8)
            self.assertEqual(set(labels), {'A', 'B'})
            self.assertEqual({item['group_id'] for item in lineage}, {'car1'})
            self.assertEqual({item['method'] for item in lineage}, {'baseline', 'clahe', 'adaptive', 'proposed'})

    def test_split_check_detects_duplicate_image_across_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ['train', 'validation', 'test']:
                write_image(root / f'{split}.png', plate_fixture())
                (root / f'{split}.json').write_text(json.dumps([{'image': f'{split}.png', 'group_id': split, 'plates': []}]))
            args = SimpleNamespace(train=root / 'train.json', validation=root / 'validation.json',
                                   test=root / 'test.json', output=root / 'checks.json')
            with self.assertRaisesRegex(ValueError, 'image hash'):
                check_splits(args)

    def test_reject_unverified_or_nontrain_glyph_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'glyphs.json'
            row = {'image': 'plate.png', 'split': 'validation', 'group_id': 'car1', 'characters': []}
            path.write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, 'split=train'):
                load_glyph_manifest(path)
            row.update(split='train', characters=[{'bbox': [10, 10, 50, 50], 'label': 'A', 'verified': False}])
            write_image(Path(directory) / 'plate.png', plate_fixture())
            path.write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, 'verified=true'):
                load_glyph_manifest(path)

    def test_bbox_rejects_nan_and_outside_image(self):
        for box in [[0, 0, 500, 20], [1, 2, float('nan'), 10], [2, 2, 1, 10]]:
            with self.assertRaises(ValueError):
                validate_box(box, plate_fixture())

    def test_iou_fp_fn_and_cer_insertion(self):
        truth = [{'bbox': [0, 0, 10, 10], 'text': 'A'}]
        predictions = [{'bbox': [0, 0, 10, 10], 'text': 'AAA'}, {'bbox': [20, 20, 30, 30], 'text': 'Z'}]
        score = score_image(truth, predictions)
        report = summarize([{**score, 'elapsed_ms': 5}], True)
        self.assertEqual(report['false_positives'], 1)
        self.assertEqual(report['false_negatives'], 0)
        self.assertEqual(report['localization_precision'], 0.5)
        self.assertEqual(report['mean_matched_iou'], 1)
        self.assertEqual(report['character_error_rate'], 2)
        self.assertEqual(report['plate_exact_match'], 0)
