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

from app import load_glyph_manifest, train_automatic
from src.pipeline import config_for, recognize_plate, write_image
from src.training_data import automatic_alignment, prepare_automatic_data, prepare_ocr_manifests, write_json


def create_ocr_fixture(workspace):
    source = workspace / 'data/raw/wirqhuy-ocr/lp_ocr_dataset_vi'
    lines = {'train': [], 'val': []}
    for index in range(12):
        text = f'30A{index:05d}'
        split = 'train' if index < 9 else 'val'
        name = f'imgs/{split}/car_{index}.png'
        image = np.full((100, 350, 3), 255, np.uint8)
        cv2.putText(image, text, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        write_image(source / name, image)
        lines[split].append(f'{name}\t{text[:3]} {text[3:]}')
    # An identical plate image/text in the other source split must not leak.
    image_path = source / 'imgs/val/duplicate.png'
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes((source / 'imgs/train/car_0.png').read_bytes())
    lines['val'].append('imgs/val/duplicate.png\t30A 00000')
    for split, entries in lines.items():
        path = source / 'labels' / f'{split}.txt'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(entries), encoding='utf-8')
    write_json(workspace / 'configs/default.json', {})
    return source


class AutomaticTrainingTests(unittest.TestCase):
    def test_dataset_pairs_are_regrouped_before_augmentation_and_keep_unicode(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = create_ocr_fixture(workspace)
            path = source / 'labels/train.txt'
            text = path.read_text().replace('30A 00001', '60MĐ1 01835')
            path.write_text(text + '\n../../escape.png\t30A 12345', encoding='utf-8')
            audit = prepare_ocr_manifests(workspace)
            self.assertEqual(audit['original_split_plate_overlap'], 1)
            self.assertEqual(len(audit['exact_duplicates_removed']), 1)
            self.assertEqual(len(audit['rejected']), 1)
            groups, hashes, labels = set(), set(), set()
            for split in ['train', 'validation', 'test']:
                rows = json.loads((workspace / f'data/ocr/{split}.json').read_text(encoding='utf-8'))
                group_set = {row['group_id'] for row in rows}
                hash_set = {row['image_sha256'] for row in rows}
                self.assertFalse(groups & group_set)
                self.assertFalse(hashes & hash_set)
                self.assertTrue(all(row['input_kind'] == 'plate_crop' for row in rows))
                labels.update(row['source_text'] for row in rows)
                groups.update(group_set)
                hashes.update(hash_set)
            self.assertIn('60MĐ101835', labels)

    def test_automatic_labels_require_opt_in_and_never_become_validation_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            create_ocr_fixture(workspace)
            with patch('src.training_data.read_review', side_effect=AssertionError('Manual review must not be required')):
                audit = prepare_automatic_data(workspace, 20, 20)
            self.assertGreater(audit['train_unique_glyphs'], 0)
            manifest = workspace / 'data/automatic/glyph_train.json'
            records = json.loads(manifest.read_text())
            self.assertTrue(all(item['verified'] is False for row in records for item in row['characters']))
            with self.assertRaisesRegex(ValueError, 'verified=true'):
                load_glyph_manifest(manifest)
            images, labels, _ = load_glyph_manifest(manifest, allow_automatic=True)
            self.assertEqual(len(labels), audit['train_unique_glyphs'] * 4)
            self.assertEqual(len(images), len(labels))
            with self.assertRaisesRegex(ValueError, 'ground truth'):
                load_glyph_manifest(manifest, expected_split='validation', allow_automatic=True)
            validation = json.loads((manifest.parent / 'validation.json').read_text())
            self.assertTrue(all('characters' not in row for row in validation))
            self.assertEqual(len(validation), audit['validation_images'])

    def test_matching_component_count_is_not_sufficient_and_bright_text_is_supported(self):
        plate = np.full((100, 200, 3), 255, np.uint8)
        for left, height in [(15, 68), (75, 30), (135, 68)]:
            cv2.rectangle(plate, (left, 15), (left + 20, 15 + height), (0, 0, 0), -1)
        characters, _, reasons = automatic_alignment(plate, 'AAA', 'one_row')
        self.assertIsNone(characters)
        self.assertTrue(reasons)
        image = np.full((100, 350, 3), 255, np.uint8)
        cv2.putText(image, '30A12345', (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        result = recognize_plate(255 - image, config_for('baseline'))
        self.assertTrue(result['polarity_inverted'])
        self.assertEqual(result['character_count'], 8)

    def test_automatic_workflow_saves_model_and_real_plate_validation_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            create_ocr_fixture(workspace)
            metadata = train_automatic(SimpleNamespace(workspace=workspace, source=None, train_plates=20,
                                                       validation_plates=20, seed=42,
                                                       output='models/characters.joblib', data_kind='synthetic'),
                                       progress=lambda message: None)
            self.assertTrue((workspace / 'models/characters.joblib').exists())
            self.assertEqual(metadata['label_quality'], 'automatic_unverified')
            self.assertEqual(metadata['data_kind'], 'synthetic')
            self.assertEqual(metadata['solver_configuration']['max_iter'], 1000)
            self.assertEqual(metadata['solver_configuration']['tol'], 1e-3)
            self.assertEqual(metadata['solver'], 'SGDClassifier')
            self.assertEqual(metadata['solver_configuration']['loss'], 'hinge')
            self.assertFalse(metadata['solver_configuration']['early_stopping'])
            self.assertEqual(set(metadata['scores']), {'train'})
            self.assertEqual(len(metadata['validation_plate_scores']), 4)
            self.assertFalse(metadata['test_evaluated'])
            for report in metadata['validation_plate_scores']:
                self.assertEqual(report['scope'], 'crop')
                self.assertIsNone(report['summary']['localization_recall'])
                self.assertEqual(report['summary']['ground_truth'], metadata['automatic_training']['validation_images'])
                self.assertIsNotNone(report['summary']['character_error_rate'])
            self.assertTrue(Path(metadata['lineage_path']).exists())


if __name__ == '__main__':
    unittest.main()
