import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import cv2
import numpy as np

from app import load_glyph_manifest, train
from src.pipeline import write_image
from src.training_data import (prepare_review, read_review, save_review,
                               validate_characters, write_json)


def create_review_fixture(workspace):
    (workspace / 'configs').mkdir()
    write_json(workspace / 'configs' / 'default.json', {})
    for split, strings in [('train', ['AB', 'AC']), ('validation', ['BA'])]:
        rows = []
        for index, text in enumerate(strings):
            image = np.full((70, 130, 3), 255, np.uint8)
            cv2.putText(image, text, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 2 + index)
            name = f'{split}_{index}.png'
            write_image(workspace / 'data' / 'raw' / name, image)
            rows.append({'image': '../raw/' + name, 'split': split,
                         'group_id': 'plate:' + text, 'source_subset': 'one_row',
                         'plates': [{'bbox': [0, 0, 130, 70], 'text': text}]})
        write_json(workspace / 'data' / 'ocr' / f'{split}.json', rows)
    return prepare_review(workspace, 2, 1)


class TrainingDataTests(unittest.TestCase):
    def test_proposals_are_not_labels_and_confirmation_survives_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state = create_review_fixture(workspace)
            queue = workspace / 'data' / 'labeling' / 'review.json'
            record = next(item for item in state['records'] if item['text'] == 'AB')
            self.assertEqual(len(state['records']), 3)
            self.assertEqual(len(record['characters']), 2)
            self.assertTrue(all(not glyph['verified'] for row in state['records'] for glyph in row['characters']))
            self.assertEqual(json.loads((queue.parent / 'glyph_train.json').read_text()), [])
            with self.assertRaisesRegex(ValueError, 'xác nhận'):
                save_review(queue, record['id'], record['characters'], 'AB')
            save_review(queue, record['id'], record['characters'], 'AB', confirmed=True,
                        config_path=workspace / 'configs' / 'default.json')
            state = prepare_review(workspace, 2, 1)
            accepted = [row for row in state['records'] if row['status'] == 'accepted']
            self.assertEqual(len(accepted), 1)
            exported = json.loads((queue.parent / 'glyph_train.json').read_text())
            self.assertEqual(len(exported), 1)
            self.assertTrue(all(glyph['verified'] for glyph in exported[0]['characters']))
            save_review(queue, record['id'], skip=True)
            self.assertEqual(json.loads((queue.parent / 'glyph_train.json').read_text()), [])
            self.assertEqual(next(row for row in read_review(queue)['records'] if row['id'] == record['id'])['status'], 'skipped')

    def test_count_mismatch_never_assigns_labels_and_invalid_edits_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state = create_review_fixture(workspace)
            record = next(item for item in state['records'] if item['text'] == 'AB')
            from src.pipeline import read_image
            from src.training_data import propose_characters
            plate = read_image(workspace / 'data' / 'labeling' / record['image'])
            suggestions = propose_characters(plate, 'ABC')
            self.assertTrue(suggestions)
            self.assertTrue(all(item['label'] == '' and not item['verified'] for item in suggestions))
            with self.assertRaisesRegex(ValueError, 'khớp'):
                validate_characters(plate, record['characters'], 'AC')
            with self.assertRaisesRegex(ValueError, 'ngoài'):
                validate_characters(plate, [{'bbox': [0, 0, 131, 70], 'label': 'A'}], 'A')
            # Labels follow their boxes when the editor rows are out of reading order.
            ordered, text = validate_characters(plate, list(reversed(record['characters'])), 'AB')
            self.assertEqual(''.join(item['label'] for item in ordered), text)

    def test_changed_review_crop_and_shared_source_groups_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state = create_review_fixture(workspace)
            queue = workspace / 'data' / 'labeling' / 'review.json'
            record = state['records'][0]
            (queue.parent / record['image']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'thay đổi'):
                save_review(queue, record['id'], record['characters'], record['text'], confirmed=True)
            validation_path = workspace / 'data' / 'ocr' / 'validation.json'
            rows = json.loads(validation_path.read_text())
            rows[0]['group_id'] = record['group_id']
            write_json(validation_path, rows)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prepare_review(workspace, 2, 1)

    def test_reviewed_manifests_train_and_score_held_out_without_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state = create_review_fixture(workspace)
            queue = workspace / 'data' / 'labeling' / 'review.json'
            config = workspace / 'configs' / 'default.json'
            for record in state['records']:
                save_review(queue, record['id'], record['characters'], record['text'],
                            confirmed=True, config_path=config)
            args = SimpleNamespace(glyph_manifest=queue.parent / 'glyph_train.json', characters=None,
                                   validation_glyph_manifest=queue.parent / 'glyph_validation.json',
                                   config=config, classifier='svm', white_foreground=False,
                                   output=str(workspace / 'models' / 'fixture.joblib'), data_kind='synthetic')
            train(args)
            report = json.loads(Path(args.output + '.metadata.json').read_text())
            self.assertEqual(set(report['scores']), {'train', 'validation'})
            self.assertEqual(report['scores']['train']['samples'], 16)
            self.assertEqual(report['scores']['validation']['samples'], 8)
            self.assertEqual(report['unique_glyphs'], 4)
            self.assertEqual(report['data_kind'], 'synthetic')
            self.assertEqual(report['held_out_preprocessing']['validation'], 'whole_plate_four_variants')
            self.assertTrue(report['group_checks']['all_inputs_have_group_metadata'])
            self.assertEqual({row['split'] for row in report['lineage']}, {'train'})
            with self.assertRaisesRegex(ValueError, 'split=train'):
                load_glyph_manifest(args.validation_glyph_manifest)
            validation = json.loads(args.validation_glyph_manifest.read_text())
            original = dict(validation[0])
            for field, value, error in [
                ('group_id', state['records'][0]['group_id'], 'shared group'),
                ('source_image_sha256', state['records'][0]['source_image_sha256'], 'shared source image'),
                ('source_text', state['records'][0]['source_text'], 'shared plate text'),
            ]:
                validation[0] = dict(original, **{field: value})
                write_json(args.validation_glyph_manifest, validation)
                with self.assertRaisesRegex(ValueError, error):
                    train(args)


if __name__ == '__main__':
    unittest.main()
