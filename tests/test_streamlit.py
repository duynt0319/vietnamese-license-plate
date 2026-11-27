from io import BytesIO
from pathlib import Path
import tempfile
import unittest
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from unittest.mock import patch
import cv2
import json
from types import SimpleNamespace
import numpy as np
from streamlit.testing.v1 import AppTest
from test_pipeline import plate_fixture
from app import train
from src.pipeline import write_image
from src.training_data import save_review, read_review
from test_training_data import create_review_fixture
from test_automatic_training import create_ocr_fixture
import test_research
from src.training_data import write_json

ROOT = Path(__file__).resolve().parents[1]


class ResearchUITests(unittest.TestCase):
    def test_research_and_otsu_buttons_work_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            rows, model = test_research.ResearchTests().fixture(workspace)
            for row in rows:
                row['image'] = str(workspace / row['image'])
            write_json(workspace / 'data/ocr/validation.json', rows)
            script = ('from pathlib import Path\nfrom streamlit_app import show_research\n'
                      f'show_research(Path({str(model)!r}), object(), Path({str(workspace)!r}))\n')
            with patch('streamlit_app.run_study') as study_call:
                with patch('streamlit_app.get_pretrained', return_value=object()):
                    app = AppTest.from_string(script, default_timeout=30).run()
                    self.assertFalse(app.exception)
                    button = next(item for item in app.button if item.key == 'run_research')
                    self.assertFalse(button.disabled)
                    button.click().run()
                    self.assertFalse(app.exception)
                    study_call.assert_called_once()
                    self.assertEqual(study_call.call_args.kwargs['scope'], 'crop')
                    self.assertEqual(study_call.call_args.kwargs['limit'], 10)
            next(item for item in app.button if item.key == 'verify_otsu').click().run()
            self.assertFalse(app.exception)
            verification = json.loads((workspace / 'results/research/crop/otsu.json').read_text())
            self.assertEqual(verification['matching_masks'], 2)
            self.assertTrue(any(item.key == 'download_otsu' for item in app.get('download_button')))


class AutomaticTrainingUITests(unittest.TestCase):
    def test_automatic_training_is_enabled_without_any_reviewed_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            create_ocr_fixture(workspace)
            script = ('from pathlib import Path\n'
                      'from streamlit_app import show_training_preparation\n'
                      f'show_training_preparation(Path({str(workspace)!r}))\n')
            with patch('streamlit_app.train_automatic') as train_call:
                app = AppTest.from_string(script, default_timeout=30).run()
                self.assertFalse(app.exception)
                button = next(item for item in app.button if item.key == 'train_automatic')
                self.assertFalse(button.disabled)
                self.assertEqual(len(app.toggle), 0)
                button.click().run()
                self.assertFalse(app.exception)
                train_call.assert_called_once()
                self.assertEqual(train_call.call_args.args[0].workspace, workspace)
                self.assertFalse((workspace / 'data/labeling').exists())


class TrainingReviewUITests(unittest.TestCase):
    def open_review(self, workspace):
        script = ('from pathlib import Path\n'
                  'from streamlit_app import show_manual_review as show_training_preparation\n'
                  f'show_training_preparation(Path({str(workspace)!r}))\n')
        app = AppTest.from_string(script, default_timeout=30).run()
        app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception)
        return app

    def button(self, app, key):
        return next(button for button in app.button if button.key == key)

    def test_review_needs_explicit_confirmation_and_training_needs_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            create_review_fixture(workspace)
            app = self.open_review(workspace)
            queue = workspace / 'data' / 'labeling' / 'review.json'
            self.assertTrue(self.button(app, 'save_glyph_review').disabled)
            self.assertTrue(self.button(app, 'train_reviewed_glyphs').disabled)
            self.assertFalse(any(row['status'] == 'accepted' for row in read_review(queue)['records']))
            app.checkbox[0].set_value(True).run()
            self.assertFalse(app.exception)
            self.button(app, 'save_glyph_review').click().run()
            self.assertFalse(app.exception)
            accepted = [row for row in read_review(queue)['records'] if row['status'] == 'accepted']
            self.assertEqual(len(accepted), 1)
            self.assertEqual(accepted[0]['label_source'], 'user_confirmation')
            self.assertTrue(self.button(app, 'train_reviewed_glyphs').disabled)
            self.assertFalse((workspace / 'models' / 'characters.joblib').exists())

    def test_invalid_editor_boxes_do_not_become_training_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            create_review_fixture(workspace)
            bad_rows = [{'x1': 0, 'y1': 0, 'x2': 9999, 'y2': 20, 'label': 'A'}]
            with patch('streamlit.data_editor', return_value=bad_rows):
                app = self.open_review(workspace)
                app.checkbox[0].set_value(True).run()
                self.button(app, 'save_glyph_review').click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            queue = workspace / 'data' / 'labeling' / 'review.json'
            self.assertEqual(json.loads((queue.parent / 'glyph_train.json').read_text()), [])

    def test_editing_after_confirmation_requires_confirmation_again(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state = create_review_fixture(workspace)
            record = state['records'][0]
            edited = [{'x1': item['bbox'][0], 'y1': item['bbox'][1], 'x2': item['bbox'][2],
                       'y2': item['bbox'][3], 'label': item['label']} for item in record['characters']]
            with patch('streamlit.data_editor', return_value=edited):
                app = self.open_review(workspace)
                app.checkbox[0].set_value(True).run()
                self.assertFalse(self.button(app, 'save_glyph_review').disabled)
                edited[0]['label'] = 'Z'
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.checkbox[0].value)
                self.assertTrue(self.button(app, 'save_glyph_review').disabled)

    def test_train_button_passes_reviewed_train_and_validation_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state = create_review_fixture(workspace)
            queue = workspace / 'data' / 'labeling' / 'review.json'
            for record in state['records']:
                save_review(queue, record['id'], record['characters'], record['text'], True,
                            config_path=workspace / 'configs' / 'default.json')
            with patch('streamlit_app.train') as train_call:
                app = self.open_review(workspace)
                self.assertFalse(self.button(app, 'train_reviewed_glyphs').disabled)
                self.button(app, 'train_reviewed_glyphs').click().run()
                self.assertFalse(app.exception)
                train_call.assert_called_once()
                args = train_call.call_args.args[0]
                self.assertEqual(args.glyph_manifest, queue.parent / 'glyph_train.json')
                self.assertEqual(args.validation_glyph_manifest, queue.parent / 'glyph_validation.json')
                self.assertFalse(hasattr(args, 'test_glyph_manifest'))
                self.assertEqual(app.session_state['new_model_path'], str(workspace / 'models' / 'characters.joblib'))


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        self.model_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.model_directory.cleanup)
        self.model_path = Path(self.model_directory.name) / 'missing.joblib'
        self.model_environment = patch.dict(os.environ, {'VN_ALPR_BASELINE_MODEL': str(self.model_path)})
        self.model_environment.start()
        self.addCleanup(self.model_environment.stop)

    def open_without_model(self):
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30).run()
        app.selectbox[0].select('Baseline').run()
        return app

    def test_stale_cli_module_is_refreshed_before_training_import(self):
        import app as training_commands
        with patch.object(training_commands, 'train_automatic', None):
            app = self.open_without_model()
            self.assertFalse(app.exception)
            self.assertTrue(callable(training_commands.train_automatic))
            self.assertFalse(any(button.key == 'train_automatic' for button in app.button))
            self.assertFalse(any(item.label in {'Thiết lập model local', 'Kết quả huấn luyện Baseline HOG + SVM',
                                               'Huấn luyện Baseline HOG + SVM (tùy chọn)'} for item in app.expander))
            self.assertTrue(any('Thực nghiệm' in item.label for item in app.expander))

    def test_real_train_command_report_is_shown_and_wrong_model_report_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for character in ['A', '8']:
                for thickness in [1, 2, 3]:
                    image = np.full((60, 50, 3), 255, np.uint8)
                    cv2.putText(image, character, (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), thickness)
                    write_image(root / 'characters' / character / f'{thickness}.png', image)
            model = root / 'fixture.joblib'
            train(SimpleNamespace(characters=root / 'characters', glyph_manifest=None, config=None,
                                  white_foreground=False, classifier='svm', output=str(model), data_kind='synthetic'))
            script = ('from pathlib import Path\nfrom streamlit_app import show_training_results\n'
                      f'path = Path({str(model)!r})\n'
                      'show_training_results(path, (str(path), path.stat().st_mtime_ns, path.stat().st_size))\n')
            app = AppTest.from_string(script, default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(any(metric.label == 'Accuracy · train' for metric in app.metric))
            self.assertTrue(any('giả lập' in warning.value for warning in app.warning))
            self.assertTrue(any('Chưa có kết quả validation' in info.value for info in app.info))
            wrong_report = root / 'wrong.json'
            wrong_report.write_text(json.dumps({'model_sha256': 'wrong-model', 'accuracy': 0.99, 'macro_f1': 0.99}))
            app.text_input[0].set_value(str(wrong_report)).run()
            self.assertFalse(app.exception)
            self.assertTrue(any('thuộc model khác' in warning.value for warning in app.warning))
            self.assertFalse(any(metric.label == 'Accuracy · file đánh giá' for metric in app.metric))

    def test_empty_startup_and_invalid_model(self):
        app = self.open_without_model()
        self.assertFalse(app.exception)
        self.assertTrue(app.button[0].disabled)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.joblib'
            path.write_text('invalid model')
            os.environ['VN_ALPR_BASELINE_MODEL'] = str(path)
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(any('Không nạp được model' in warning.value for warning in app.warning))

    def test_import_run_and_method_change_clears_old_result(self):
        _, encoded = cv2.imencode('.png', plate_fixture())
        uploaded = BytesIO(encoded.tobytes())
        with patch('streamlit.file_uploader', return_value=uploaded):
            app = self.open_without_model()
            self.assertFalse(app.exception)
            self.assertFalse(app.button[0].disabled)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric), 1)
            app.selectbox[0].select('Proposed').run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric), 0)

    def test_visible_processing_steps_include_normalized_glyphs_and_hog(self):
        scene = np.full((300, 600, 3), 60, np.uint8)
        scene[100:200, 100:450] = plate_fixture()
        _, encoded = cv2.imencode('.png', scene)
        with patch('streamlit.file_uploader', return_value=BytesIO(encoded.tobytes())):
            app = self.open_without_model()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            captions = [caption.value for caption in app.caption]
            self.assertTrue(any('Vector HOG thực tế' in caption for caption in captions))
            self.assertTrue(any('Chuẩn hóa glyph' in caption for caption in captions))
            self.assertTrue(any('Giai đoạn 2' in heading.value for heading in app.subheader))
            app.selectbox[0].select('Proposed').run()
            app.button[0].click().run()
            self.assertFalse(app.exception)

    def test_invalid_upload(self):
        with patch('streamlit.file_uploader', return_value=BytesIO(b'broken image')):
            app = self.open_without_model()
            self.assertFalse(app.exception)
            self.assertTrue(app.button[0].disabled)
            self.assertTrue(app.error)

    def test_crop_input_reads_directly_without_running_detector(self):
        image = plate_fixture()
        _, encoded = cv2.imencode('.png', image)
        with patch('streamlit.file_uploader', return_value=BytesIO(encoded.tobytes())):
            with patch('src.pipeline.detect_plates', side_effect=AssertionError('Crop must bypass detector')):
                app = self.open_without_model()
                selector = next(item for item in app.selectbox if item.key == 'input_type')
                selector.select('Biển đã cắt — đọc trực tiếp').run()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                predictions, debug, _ = app.session_state['plate_result']
                self.assertEqual(predictions[0]['bbox'], [0, 0, image.shape[1], image.shape[0]])
                self.assertEqual(debug['timing']['detection_ms'], 0)
                self.assertFalse(any('Giai đoạn 1' in heading.value for heading in app.subheader))

    def test_pretrained_inference_does_not_require_the_baseline_checkpoint(self):
        image = plate_fixture()
        _, encoded = cv2.imencode('.png', image)
        reader = SimpleNamespace()
        def predict(frame, variant, crop_input=False):
            debug = {'raw_prediction': '30A12345', 'selected_input': frame, 'ocr_lines': frame}
            prediction = {'bbox': [0, 0, frame.shape[1], frame.shape[0]], 'text': '30A12345',
                          'confidence': .9, 'accepted': True, 'plate_original': frame, 'plate': frame,
                          'used_preprocessing': False, 'debug': debug, 'characters': []}
            return [prediction], {'timing': {'detection_ms': 0, 'recognition_ms': 1}}, 1.0
        reader.recognize = predict
        with patch('streamlit.file_uploader', return_value=BytesIO(encoded.tobytes())):
            with patch('streamlit_app.get_pretrained', return_value=reader):
                # AppTest runs as __main__, so patch the cached factory it calls.
                with patch('src.pretrained.PretrainedReader.recognize', side_effect=predict):
                    app = self.open_without_model()
                    app.selectbox[0].select('Proposed').run()
                    next(item for item in app.selectbox if item.key == 'input_type').select('Biển đã cắt — đọc trực tiếp').run()
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state['plate_result'][0][0]['text'], '30A12345')
