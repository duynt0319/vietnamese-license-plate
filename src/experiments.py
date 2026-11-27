"""Reproducible classical/pretrained comparison, block ablations and Otsu checks."""
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

from .evaluation import normalize, score_image, summarize
from .otsu import otsu_threshold
from .pipeline import config_for, read_image, recognize, recognize_plate, serializable_prediction
from .pretrained import MODEL_FILES, PRETRAINED_VARIANTS
from .training_data import select_plates, write_json

STUDY_METHODS = ('classical', *PRETRAINED_VARIANTS)
METHOD_LABELS = {'classical': 'Baseline · cổ điển + HOG/SVM',
                 'pretrained_raw': 'YOLO/OCR · ảnh gốc',
                 'pretrained_full': 'Proposed · toàn bộ tiền xử lý',
                 'pretrained_no_equalize': 'Proposed · bỏ cân bằng histogram',
                 'pretrained_no_closing': 'Proposed · bỏ closing',
                 'pretrained_fixed128': 'Proposed · ngưỡng 128 thay Otsu'}


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    versions = {}
    for name in ['scikit-learn', 'onnxruntime', 'rapidocr']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not installed'
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'processor': platform.processor(), 'opencv': cv2.__version__, 'numpy': np.__version__,
            'versions': versions, 'opencv_threads': cv2.getNumThreads()}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_identities(model_path, workspace):
    """Read only provenance that matches the selected classifier checkpoint."""
    metadata_path = Path(str(model_path) + '.metadata.json')
    if not metadata_path.is_file():
        return set(), set(), {'available': False, 'reason': 'Missing model metadata'}
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('model_sha256') != checksum(model_path):
        raise ValueError('Model metadata checksum does not match the selected baseline')
    candidate = Path(workspace) / 'data/automatic/glyph_train.json'
    groups, hashes = set(), set()
    if candidate.is_file() and checksum(candidate) == metadata.get('manifest_sha256'):
        for row in json.loads(candidate.read_text(encoding='utf-8')):
            groups.add(normalize(row.get('source_text', row.get('text', ''))))
            if row.get('source_image_sha256'):
                hashes.add(row['source_image_sha256'])
    elif metadata.get('lineage_path') and Path(metadata['lineage_path']).is_file():
        for row in json.loads(Path(metadata['lineage_path']).read_text(encoding='utf-8')):
            group = row.get('group_id', '')
            if group.startswith('ocr:'):
                groups.add(normalize(group.split(':', 1)[1]))
            if row.get('source_image_sha256'):
                hashes.add(row['source_image_sha256'])
    return groups - {''}, hashes, {'available': bool(groups or hashes),
                                  'metadata_sha256': checksum(metadata_path),
                                  'note': 'Explicit plate identities/source hashes only; near duplicates remain unverified'}


def prepare_study_rows(manifest_path, scope, limit, seed, train_groups=(), train_hashes=()):
    if scope not in {'crop', 'end-to-end'} or limit < 1:
        raise ValueError('Choose crop/end-to-end and a positive image count')
    manifest_path = Path(manifest_path)
    rows = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Evaluation manifest must be a nonempty list')
    eligible, excluded, seen = [], [], set()
    for row in rows:
        if not row.get('group_id') or not isinstance(row.get('plates'), list):
            raise ValueError('Every evaluation row needs group_id and plates')
        path = (manifest_path.parent / row['image']).resolve()
        if str(path).lower() in seen:
            raise ValueError('Duplicate evaluation image path')
        seen.add(str(path).lower())
        if scope == 'end-to-end' and row.get('input_kind') == 'plate_crop':
            raise ValueError('Crop-only source cannot measure detection/end-to-end performance')
        for plate in row['plates']:
            if not isinstance(plate.get('text'), str) or not normalize(plate['text']):
                raise ValueError('Ground-truth plate strings are required')
        identities = {normalize(plate['text']) for plate in row['plates']}
        candidate_hash = row.get('image_sha256')
        if train_hashes and not candidate_hash:
            candidate_hash = checksum(path)
        if identities & set(train_groups) or candidate_hash in set(train_hashes):
            excluded.append(row['image'])
        else:
            eligible.append(dict(row, image=str(path)))
    selected = select_plates(eligible, limit, seed)
    if not selected:
        raise ValueError('No independent evaluation samples remain after train-overlap checks')
    # Freeze actual bytes and boxes before any prediction. Never filter by results.
    for row in selected:
        actual = checksum(row['image'])
        if row.get('image_sha256', actual) != actual:
            raise ValueError('An evaluation image changed since dataset preparation')
        row['image_sha256'] = actual
        image = read_image(row['image'])
        for plate in row['plates']:
            box = plate.get('bbox', [])
            if (len(box) != 4 or not all(isinstance(value, int) for value in box)
                    or not 0 <= box[0] < box[2] <= image.shape[1]
                    or not 0 <= box[1] < box[3] <= image.shape[0]):
                raise ValueError('Invalid ground-truth bounding box')
    return selected, excluded


def run_study(manifest_path, model_path, classifier, reader, workspace, output_directory,
              scope='crop', limit=10, seed=42, warmup=1, progress=None,
              methods=STUDY_METHODS):
    if classifier is None:
        raise ValueError('A trained HOG/SVM baseline is required for comparison')
    if any(method not in STUDY_METHODS for method in methods) or not methods:
        raise ValueError('Unknown or empty study method list')
    workspace, output = Path(workspace), Path(output_directory)
    groups, hashes, leakage = training_identities(model_path, workspace)
    selected, excluded = prepare_study_rows(manifest_path, scope, limit, seed, groups, hashes)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'selected.json', selected)
    config = config_for('baseline', workspace / 'configs/default.json')
    reports = []
    for method_index, method in enumerate(methods):
        measurements = []
        for index, row in enumerate(selected):
            image = read_image(row['image'])
            inputs = [(plate['bbox'], image[plate['bbox'][1]:plate['bbox'][3], plate['bbox'][0]:plate['bbox'][2]], [plate])
                      for plate in row['plates']] if scope == 'crop' else [(None, image, row['plates'])]
            for plate_index, (box, frame, truth) in enumerate(inputs):
                def predict():
                    if method == 'classical':
                        if scope == 'crop':
                            item = recognize_plate(frame, config, classifier)
                            return [dict(item, bbox=box)], item['elapsed_ms']
                        predictions, _, elapsed = recognize(frame, config, classifier)
                        return predictions, elapsed
                    predictions, _, elapsed = reader.recognize(frame, method, crop_input=scope == 'crop')
                    if scope == 'crop':
                        predictions = [dict(item, bbox=box) for item in predictions]
                    return predictions, elapsed
                if index == 0 and plate_index == 0:
                    for _ in range(warmup):
                        predict()
                predictions, elapsed = predict()
                measurements.append({'image': row['image'], 'group_id': row['group_id'],
                                     'plate_index': plate_index if scope == 'crop' else None,
                                     **score_image(truth, predictions, .5, True), 'elapsed_ms': elapsed,
                                     'predictions_detail': [serializable_prediction(item) for item in predictions]})
            if progress:
                progress(f'{METHOD_LABELS[method]}: {index + 1}/{len(selected)} ảnh')
        summary = summarize(measurements, True)
        if scope == 'crop':
            for key in ['predictions', 'matched', 'false_positives', 'false_negatives',
                        'localization_precision', 'localization_recall', 'mean_matched_iou', 'mean_best_gt_iou']:
                summary[key] = None
        reports.append({'method': method, 'summary': summary, 'images': measurements})
    payload = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'scope': scope,
               'source_manifest': str(Path(manifest_path).resolve()), 'source_manifest_sha256': checksum(manifest_path),
               'selected_manifest_sha256': checksum(output / 'selected.json'), 'seed': seed,
               'requested_images': limit, 'selected_images': len(selected), 'warmup_per_method': warmup,
               'baseline_model_sha256': checksum(model_path), 'baseline_config': asdict(config),
               'pretrained_model_sha256': {name: checksum(workspace / 'models/pretrained' / name) for name in MODEL_FILES},
               'environment': environment(), 'leakage_checks': leakage,
               'pretrained_runtime': {'provider': 'CPUExecutionProvider', 'intra_op_threads': 2,
                                      'inter_op_threads': 1, 'detector_threshold': .35,
                                      'ocr_text_score': .3, 'acceptance_confidence': .78},
               'source_sha256': {name: checksum(Path(__file__).with_name(name))
                                 for name in ['experiments.py', 'pretrained.py', 'otsu.py',
                                              'pipeline.py', 'recognition.py', 'evaluation.py']},
               'excluded_known_train_overlap': excluded,
               'metric_definitions': {'character_accuracy': 'Matched reference characters / reference characters after Levenshtein alignment',
                                      'CER': '(substitutions + deletions + insertions) / reference characters; may exceed 1',
                                      'full_plate_accuracy': 'Exact normalized string / all GT plates, including misses',
                                      'normalization': 'Uppercase, remove whitespace, dot, hyphen and slash; retain Đ',
                                      'matching': 'Maximum-cardinality bbox matching, then IoU; threshold 0.5; never text'},
               'timing': 'Each method runs independently, includes detection for full images and all candidates; excludes file I/O, model loading and UI',
               'notes': ['Pretrained pretraining-corpus overlap is unknown; no project fine-tuning.',
                         'Rows rejected by segmentation/OCR are still scored as failures.',
                         'Confidence/format flags do not remove predictions from recognition metrics.',
                         'Crop-only OCR data cannot measure plate detection or full-scene end-to-end performance.'],
               'reports': reports}
    write_json(output / 'study.json', payload)
    write_json(output / 'summary.json', dict(payload, reports=[{'method': item['method'], 'summary': item['summary']} for item in reports]))
    write_csv(output / 'summary.csv', [{'method': item['method'], 'scope': scope, **item['summary']} for item in reports])
    return payload


def benchmark_otsu(manifest_path, output_directory, limit=5, repeats=50, seed=42):
    if repeats < 1:
        raise ValueError('Use at least one timing repetition')
    rows, _ = prepare_study_rows(manifest_path, 'crop', limit, seed)
    records = []
    for row in rows:
        image = read_image(row['image'])
        for index, plate in enumerate(row['plates']):
            left, top, right, bottom = plate['bbox']
            gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2YCrCb)[:, :, 0]
            def numpy_run():
                threshold = otsu_threshold(gray)
                return threshold, np.where(gray > threshold, 255, 0).astype(np.uint8)
            def opencv_run():
                return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            threshold, binary = numpy_run()
            reference_threshold, reference = opencv_run()
            timing = {}
            for name, function in [('numpy', numpy_run), ('opencv', opencv_run)]:
                for _ in range(5):
                    function()
                times = []
                for _ in range(repeats):
                    started = perf_counter()
                    function()
                    times.append((perf_counter() - started) * 1000)
                timing[name + '_median_ms'] = float(np.median(times))
                timing[name + '_iqr_ms'] = float(np.percentile(times, 75) - np.percentile(times, 25))
            records.append({'image': row['image'], 'plate_index': index,
                            'threshold_numpy': int(threshold), 'threshold_opencv': int(reference_threshold),
                            'threshold_difference': abs(float(threshold) - reference_threshold),
                            'different_pixels': int(np.count_nonzero(binary != reference)), **timing})
    payload = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'source_manifest_sha256': checksum(manifest_path),
               'algorithm_source_sha256': checksum(Path(__file__).with_name('otsu.py')),
               'repeats': repeats, 'warmup': 5, 'plates': len(records), 'environment': environment(),
               'matching_thresholds': sum(item['threshold_difference'] == 0 for item in records),
               'matching_masks': sum(item['different_pixels'] == 0 for item in records),
               'timing': 'Identical uint8 Y-channel crop; threshold AND binary mask; I/O/UI excluded; OpenCV threads recorded',
               'rule': 'First maximizing threshold, bright foreground gray > threshold; record differences rather than forcing agreement',
               'records': records}
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'otsu.json', payload)
    write_csv(output / 'otsu.csv', records)
    return payload
