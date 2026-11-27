"""Local CLI for the same pipeline used by Streamlit."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import platform
import sys
from time import perf_counter
import os
import warnings
from datetime import datetime, timezone
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = os.environ.get('VN_ALPR_THREADS', '1')
import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import SGDClassifier
from src.otsu import binarize, otsu_threshold
from src.pipeline import (config_for, read_image, write_image, recognize, recognize_plate,
                          prepare_mask, annotate, serializable_prediction)
from src.recognition import CharacterClassifier, classification_metrics, features
from src.evaluation import score_image, summarize

METHODS = ['baseline', 'clahe', 'adaptive', 'proposed']


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_classifier(path):
    if not path:
        return None
    try:
        classifier = joblib.load(path)
    except Exception as error:
        raise ValueError(f'Cannot load local classifier: {path}') from error
    if not callable(getattr(classifier, 'predict', None)):
        raise ValueError('Invalid classifier: predict is missing')
    return classifier


def load_manifest(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must be a nonempty JSON list')
    if any(not isinstance(row, dict) or not isinstance(row.get('image'), str) for row in rows):
        raise ValueError('Every manifest record needs an image path')
    names = [str((Path(path).parent / row['image']).resolve()) for row in rows]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate manifest image')
    return rows


def validate_box(box, image):
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(value, (int, float)) and np.isfinite(value) for value in box):
        raise ValueError('Expected four finite bbox coordinates')
    left, top, right, bottom = box
    if not 0 <= left < right <= image.shape[1] or not 0 <= top < bottom <= image.shape[0]:
        raise ValueError(f'Invalid bbox: {box}')
    return [int(np.floor(left)), int(np.floor(top)), int(np.ceil(right)), int(np.ceil(bottom))]


def demo(args):
    classifier = get_classifier(args.model)
    image = read_image(args.input)
    config = config_for(args.method, args.config)
    predictions, debug, elapsed = recognize(image, config, classifier)
    output = Path(args.output)
    for name, frame in debug.items():
        if isinstance(frame, np.ndarray):
            write_image(output / f'{name}.png', frame)
    for index, prediction in enumerate(predictions):
        for name in ['plate_original', 'plate', 'mask']:
            write_image(output / f'plate_{index}_{name}.png', prediction[name])
        for name, frame in prediction['debug'].items():
            if isinstance(frame, np.ndarray):
                write_image(output / f'plate_{index}_{name}.png', frame)
        for number, crop in enumerate(prediction['characters']):
            write_image(output / f'plate_{index}_character_{number}.png', crop)
    write_image(output / 'annotated.png', annotate(image, predictions))
    save_json(output / 'predictions.json', {'input': str(Path(args.input).resolve()), 'method': args.method,
              'config': asdict(config), 'recognition_available': classifier is not None, 'elapsed_ms': elapsed,
              'timing': debug['timing'], 'plates': [serializable_prediction(item) for item in predictions]})
    print(f'Candidates: {len(predictions)}; trained recognition: {classifier is not None}; output: {output}')


def load_characters(root, white_foreground=False):
    images, labels, paths = [], [], []
    for directory in sorted(Path(root).iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp'}:
                continue
            image = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
            images.append(binarize(image, dark_foreground=not white_foreground))
            labels.append(directory.name)
            paths.append(str(path.resolve()))
    if not images or any(len(label) != 1 for label in labels):
        raise ValueError('Need labeled images in single-character subdirectories')
    return images, labels, paths


def load_glyph_manifest(path, config_path=None, expected_split='train', allow_automatic=False):
    """Verified glyphs by default; explicit opt-in permits weak labels for TRAIN only."""
    if allow_automatic and expected_split != 'train':
        raise ValueError('Automatic glyph labels cannot be held-out ground truth')
    rows = load_manifest(path)
    images, labels, lineage = [], [], []
    for row in rows:
        if row.get('split') != expected_split or not row.get('group_id'):
            raise ValueError(f'Glyph data requires split={expected_split} and group_id')
        if not row.get('characters'):
            raise ValueError('Missing human-confirmed character annotations')
        plate = read_image(Path(path).parent / row['image'])
        if row.get('crop_sha256') and fingerprint(Path(path).parent / row['image']) != row['crop_sha256']:
            raise ValueError('Reviewed plate crop changed; review it again before training')
        for method in METHODS:
            mask, _ = prepare_mask(plate, config_for(method, config_path))
            for index, glyph in enumerate(row['characters']):
                automatic = (allow_automatic and row.get('label_source') == 'automatic_sequence_alignment'
                             and glyph.get('verified') is False)
                if (glyph.get('verified') is not True and not automatic) or len(glyph.get('label', '')) != 1:
                    raise ValueError('Each glyph needs verified=true and one-character label')
                left, top, right, bottom = validate_box(glyph['bbox'], plate)
                scale_x, scale_y = mask.shape[1] / plate.shape[1], mask.shape[0] / plate.shape[0]
                box = [int(np.floor(left * scale_x)), int(np.floor(top * scale_y)), int(np.ceil(right * scale_x)), int(np.ceil(bottom * scale_y))]
                crop = mask[box[1]:box[3], box[0]:box[2]]
                if not np.any(crop):
                    raise ValueError(f'Empty glyph mask: {row["image"]}, character {index}, {method}')
                images.append(crop)
                labels.append(glyph['label'])
                lineage.append({'image': row['image'], 'character': index, 'method': method,
                                'group_id': row['group_id'], 'split': expected_split,
                                'source_image': row.get('source_image'),
                                'source_image_sha256': row.get('source_image_sha256')})
    return images, labels, lineage


def train(args):
    manifest_paths = [getattr(args, name, None) for name in
                      ['glyph_manifest', 'validation_glyph_manifest', 'test_glyph_manifest']]
    manifest_fingerprints = {str(Path(path).resolve()): fingerprint(path) for path in manifest_paths if path}
    allow_automatic = getattr(args, 'allow_automatic_labels', False)
    images, labels, lineage = load_glyph_manifest(args.glyph_manifest, args.config, allow_automatic=allow_automatic) if args.glyph_manifest else load_characters(args.characters, args.white_foreground)
    held_out = {}
    train_hashes = {fingerprint(path) for path in lineage} if not args.glyph_manifest else {
        fingerprint(Path(args.glyph_manifest).parent / row['image']) for row in load_manifest(args.glyph_manifest)}
    identity_sets = {}
    def register_manifest(split, path):
        rows = load_manifest(path)
        identities = {
            'group': {row['group_id'] for row in rows},
            'source image': {row['source_image_sha256'] for row in rows if row.get('source_image_sha256')},
            'plate text': {row.get('source_text', row.get('text', '')).upper() for row in rows}
                          - {''},
        }
        for previous, previous_sets in identity_sets.items():
            for kind, values in identities.items():
                if values & previous_sets[kind]:
                    raise ValueError(f'Data leakage: shared {kind} between {previous} and {split}')
        identity_sets[split] = identities
    if args.glyph_manifest:
        register_manifest('train', args.glyph_manifest)
    for split in ['validation', 'test']:
        source = getattr(args, split + '_characters', None)
        glyph_source = getattr(args, split + '_glyph_manifest', None)
        if source and glyph_source:
            raise ValueError(f'Choose a character directory OR a glyph manifest for {split}')
        if source or glyph_source:
            if glyph_source:
                split_images, split_labels, paths = load_glyph_manifest(glyph_source, args.config, split)
                register_manifest(split, glyph_source)
                hashes = {fingerprint(Path(glyph_source).parent / row['image']) for row in load_manifest(glyph_source)}
                preprocessing = 'whole_plate_four_variants'
            else:
                split_images, split_labels, paths = load_characters(source, args.white_foreground)
                hashes = {fingerprint(path) for path in paths}
                preprocessing = 'isolated_glyph_otsu'
            if hashes & train_hashes or any(hashes & item['hashes'] for item in held_out.values()):
                raise ValueError(f'Exact image overlap detected in {split}; fix splits before training')
            held_out[split] = {'images': split_images, 'labels': split_labels, 'hashes': hashes,
                               'source': str(Path(glyph_source or source).resolve()),
                               'manifest_sha256': fingerprint(glyph_source) if glyph_source else None,
                               'preprocessing': preprocessing,
                               'unseen_classes': sorted(set(split_labels) - set(labels))}
    classifier = CharacterClassifier(args.classifier)
    if allow_automatic and args.classifier == 'svm':
        # Hinge + L2 is a linear SVM objective. No internal random validation
        # split: all glyph variants remain in train, source validation stays held out.
        classifier.model.steps[-1] = ('sgdclassifier', SGDClassifier(
            loss='hinge', penalty='l2', alpha=1e-4, tol=1e-3, max_iter=1000,
            early_stopping=False, n_iter_no_change=5, random_state=42))
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        classifier.fit(images, labels)
    fit_seconds = perf_counter() - started
    scores = {'train': classification_metrics(labels, classifier.predict(images))}
    for split, item in held_out.items():
        scores[split] = classification_metrics(item['labels'], classifier.predict(item['images']))
    if any(fingerprint(path) != digest for path, digest in manifest_fingerprints.items()):
        raise ValueError('Annotations changed during training; retry with a fixed set of reviewed labels')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, args.output)
    lineage_path = None
    if allow_automatic:
        lineage_path = str(Path(str(args.output) + '.lineage.json').resolve())
        save_json(lineage_path, lineage)
    save_json(str(args.output) + '.metadata.json', {'report_version': 1, 'method': args.classifier,
              'model_sha256': fingerprint(args.output), 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'data_kind': getattr(args, 'data_kind', 'unspecified'), 'fit_seconds': fit_seconds,
              'label_quality': 'automatic_unverified' if allow_automatic else 'verified_glyphs' if args.glyph_manifest else 'directory_labels',
              'train_score_scope': 'agreement_with_automatic_labels' if allow_automatic else 'fitted_training_labels',
              'feature_dimensions': len(features(images[0])),
              'solver_iterations': int(classifier.model.steps[-1][1].n_iter_) if args.classifier == 'svm' else None,
              'solver_configuration': classifier.model.steps[-1][1].get_params(),
              'solver': type(classifier.model.steps[-1][1]).__name__,
              'fit_warnings': [str(warning.message) for warning in caught],
              'scores': scores, 'samples_including_variants': len(labels),
              'unique_glyphs': len(labels) // len(METHODS) if args.glyph_manifest else len(labels),
              'preprocessing_variants': METHODS if args.glyph_manifest else ['isolated_glyph_otsu'],
              'classes': sorted(set(labels)), 'class_counts': {label: labels.count(label) for label in sorted(set(labels))},
              'lineage': [] if allow_automatic else lineage, 'lineage_path': lineage_path,
              'manifest_sha256': manifest_fingerprints[str(Path(args.glyph_manifest).resolve())] if args.glyph_manifest else None,
              'preprocessing': 'whole_plate_four_variants' if args.glyph_manifest else 'isolated_glyph_otsu',
              'held_out_sources': {split: item['source'] for split, item in held_out.items()},
              'held_out_preprocessing': {split: item['preprocessing'] for split, item in held_out.items()},
              'held_out_manifest_sha256': {split: item['manifest_sha256'] for split, item in held_out.items()},
              'held_out_unseen_classes': {split: item['unseen_classes'] for split, item in held_out.items()},
              'group_checks': {'manifest_splits_checked': list(identity_sets),
                               'all_inputs_have_group_metadata': bool(args.glyph_manifest) and all(
                                   item['preprocessing'] == 'whole_plate_four_variants' for item in held_out.values())},
              'recognition_configs': {method: asdict(config_for(method, args.config)) for method in METHODS} if args.glyph_manifest else None,
              'python': sys.version, 'opencv': cv2.__version__, 'numpy': np.__version__,
              'note': 'Train accuracy is not generalization. Whole-plate glyph scores pool four preprocessing variants of each glyph; they are not independent samples or automatic plate accuracy. Held-out data never fits the scaler or classifier. Hash and explicit identity checks do not detect shared scenes or near duplicates.'})
    print(f'Trained {args.classifier} on {len(images)} glyph masks; output: {args.output}')


def score_characters(args):
    images, labels, paths = load_characters(args.characters, args.white_foreground)
    predictions = get_classifier(args.model).predict(images)
    classes = sorted(set(labels) | set(predictions))
    save_json(args.output, {'samples': len(labels), 'model_sha256': fingerprint(args.model),
              'accuracy': float(accuracy_score(labels, predictions)),
              'macro_f1': float(f1_score(labels, predictions, average='macro', zero_division=0)),
              'class_order': classes, 'confusion_matrix_rows_true_columns_predicted': confusion_matrix(labels, predictions, labels=classes).tolist(),
              'files': paths, 'truth': labels, 'predictions': predictions,
              'scope': 'Classifier on labeled individual crops with isolated Otsu preprocessing, not plate segmentation or end-to-end'})
    print(f'Scored {len(labels)} labeled character crops; output: {args.output}')


def evaluate_method(args, method, rows, classifier):
    config = config_for(method, args.config)
    results = []
    warmed_up = False
    for row in rows:
        image = read_image(Path(args.manifest).parent / row['image'])
        truth = row.get('plates')
        if not isinstance(truth, list):
            raise ValueError('Evaluation record needs plates list (empty for negative image)')
        for plate in truth:
            validate_box(plate['bbox'], image)
            if not isinstance(plate.get('text'), str) or not plate['text'].strip():
                raise ValueError('Every ground truth plate needs text')
        if args.scope == 'crop':
            for index, plate in enumerate(truth):
                left, top, right, bottom = validate_box(plate['bbox'], image)
                crop = image[top:bottom, left:right]
                if not warmed_up:
                    for _ in range(args.warmup):
                        recognize_plate(crop, config, classifier)
                    warmed_up = True
                result = recognize_plate(crop, config, classifier)
                prediction = {'bbox': plate['bbox'], 'text': result['text']}
                score = score_image([plate], [prediction], args.iou, classifier is not None)
                results.append({'image': row['image'], 'plate_index': index, 'group_id': row.get('group_id'),
                                **score, 'elapsed_ms': result['elapsed_ms'], 'plates': [serializable_prediction(result)]})
        else:
            if not warmed_up:
                for _ in range(args.warmup):
                    recognize(image, config, classifier)
                warmed_up = True
            predictions, debug, elapsed = recognize(image, config, classifier)
            results.append({'image': row['image'], 'group_id': row.get('group_id'), **score_image(truth, predictions, args.iou, classifier is not None),
                            'elapsed_ms': elapsed, 'timing': debug['timing'], 'plates': [serializable_prediction(item) for item in predictions]})
    summary = summarize(results, classifier is not None)
    if classifier is None:
        summary['exact'] = None
        summary['edits'] = None
    if args.scope == 'crop':
        # Box association above is an oracle crop, never a measured localization result.
        for key in ['predictions', 'matched', 'false_positives', 'false_negatives',
                    'localization_recall', 'localization_precision', 'mean_matched_iou', 'mean_best_gt_iou']:
            summary[key] = None
    report = {'method': method, 'scope': args.scope, 'config': asdict(config), 'iou_threshold': args.iou,
              'recognition_available': classifier is not None, 'manifest_sha256': fingerprint(args.manifest),
              'model_sha256': fingerprint(args.model) if args.model else None,
              'environment': {'python': sys.version, 'platform': platform.platform(), 'opencv': cv2.__version__, 'numpy': np.__version__},
              'warmup': args.warmup, 'timing': 'Pipeline only, I/O and model load excluded; all candidates included',
              'summary': summary, 'images': results}
    return report


def evaluate(args):
    rows = load_manifest(args.manifest)
    classifier = get_classifier(args.model)
    if args.scope == 'crop' and not any(row.get('plates') for row in rows):
        raise ValueError('Crop evaluation needs at least one ground truth plate')
    reports = [evaluate_method(args, method, rows, classifier) for method in (METHODS if args.all_methods else [args.method])]
    output = Path(args.output)
    save_json(output, reports if args.all_methods else reports[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    flattened = [{'method': report['method'], 'scope': args.scope, **report['summary']} for report in reports]
    with output.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
    print(json.dumps(flattened, indent=2))
    return reports


def train_automatic(args, progress=None):
    """No mandatory manual labeling; evaluate on independent source plate strings."""
    from src.training_data import prepare_automatic_data, write_json
    workspace = Path(args.workspace).resolve()
    progress = progress or (lambda message: print(message, flush=True))
    directory = workspace / 'data' / 'automatic'
    if getattr(args, 'reuse_prepared', False):
        audit = json.loads((directory / 'audit.json').read_text(encoding='utf-8'))
        if (audit['seed'] != args.seed or audit['train_candidates'] != args.train_plates
                or audit['validation_images'] != args.validation_plates
                or audit['config_sha256'] != fingerprint(workspace / 'configs/default.json')
                or any(fingerprint(workspace / 'data/ocr' / f'{split}.json') != digest
                       for split, digest in audit['source_manifest_sha256'].items())):
            raise ValueError('Prepared snapshot/config does not match; rerun without --reuse-prepared')
        progress('Dùng lại dữ liệu tự gán nhãn đã chuẩn bị; checksum split/config khớp.')
    else:
        audit = prepare_automatic_data(workspace, args.train_plates, args.validation_plates,
                                       args.seed, progress, getattr(args, 'source', None))
    results = workspace / 'results' / 'auto_training'
    stage = results / 'characters.joblib'
    config_path = workspace / 'configs' / 'default.json'
    progress(f'Trích HOG và train SVM từ {audit["train_plates_retained"]} biển / {audit["train_unique_glyphs"]} ký tự tự gán nhãn…')
    train(SimpleNamespace(glyph_manifest=directory / 'glyph_train.json', characters=None,
                          config=config_path, classifier='svm', white_foreground=False,
                          allow_automatic_labels=True, output=str(stage), data_kind=getattr(args, 'data_kind', 'real')))
    progress(f'Đánh giá cả bốn cấu hình trên {audit["validation_images"]} ảnh biển validation, gồm cả ca tách lỗi…')
    reports = evaluate(SimpleNamespace(manifest=directory / 'validation.json', model=stage,
                                       config=config_path, all_methods=True, scope='crop',
                                       method='baseline', iou=.5, warmup=3,
                                       output=results / 'validation_crop.json'))
    metadata = json.loads(Path(str(stage) + '.metadata.json').read_text(encoding='utf-8'))
    metadata.update(source_name='wirqhuy-ocr', source_url=audit['dataset_audit']['source_url'],
                    automatic_training={key: audit[key] for key in
                                        ['train_candidates', 'train_plates_retained', 'train_unique_glyphs',
                                         'validation_images', 'validation_unseen_characters', 'alignment_methods']},
                    validation_plate_scores=[{'method': report['method'], 'scope': report['scope'],
                                               'summary': report['summary']} for report in reports],
                    validation_label_source='Dataset plate strings, not automatic glyph labels',
                    validation_manifest_sha256=fingerprint(directory / 'validation.json'),
                    validation_report=str((results / 'validation_crop.json').resolve()),
                    automatic_audit=str((directory / 'audit.json').resolve()),
                    test_evaluated=False)
    write_json(str(stage) + '.metadata.json', metadata)
    output = Path(args.output)
    if not output.is_absolute():
        output = workspace / output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_bytes(stage.read_bytes())
    temporary.replace(output)
    write_json(str(output) + '.metadata.json', metadata)
    progress('Đã lưu model và kết quả validation.')
    return metadata


def benchmark_otsu(args):
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    image = cv2.cvtColor(read_image(args.input), cv2.COLOR_BGR2GRAY)
    reference_threshold, reference = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    threshold = otsu_threshold(image)
    actual = binarize(image, dark_foreground=False)
    functions = {'numpy_threshold_and_mask': lambda: binarize(image, False),
                 'opencv_threshold_and_mask': lambda: cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)}
    timings = {key: [] for key in functions}
    for function in functions.values():
        for _ in range(10):
            function()
    for index in range(args.repeats):
        for name in (list(functions) if index % 2 == 0 else list(reversed(functions))):
            started = perf_counter()
            functions[name]()
            timings[name].append((perf_counter() - started) * 1000)
    save_json(args.output, {'input_sha256': fingerprint(args.input), 'shape': list(image.shape),
              'threshold_numpy': threshold, 'threshold_opencv': reference_threshold,
              'threshold_difference': abs(threshold - reference_threshold), 'different_pixels': int(np.count_nonzero(actual != reference)),
              'repeats': args.repeats, 'warmup': 10, 'opencv': cv2.__version__,
              'timing': {name: {'median_ms': float(np.median(values)), 'iqr_ms': float(np.percentile(values, 75) - np.percentile(values, 25))} for name, values in timings.items()}})
    print(f'Otsu threshold delta: {abs(threshold-reference_threshold)}; different pixels: {np.count_nonzero(actual != reference)}')


def check_splits(args):
    """Check explicit groups, exact image duplicates and known plate text overlap."""
    seen_groups, seen_hashes, seen_plates = {}, {}, {}
    counts = {}
    from src.evaluation import normalize
    for split in ['train', 'validation', 'test']:
        path = Path(getattr(args, split))
        rows = load_manifest(path)
        counts[split] = len(rows)
        for row in rows:
            group = row.get('group_id')
            if not isinstance(group, str) or not group.strip():
                raise ValueError('Every image needs a nonempty group_id before split validation')
            image_hash = fingerprint(path.parent / row['image'])
            for value, registry, kind in [(group, seen_groups, 'group'), (image_hash, seen_hashes, 'image hash')]:
                if value in registry and registry[value] != split:
                    raise ValueError(f'Data leakage: shared {kind} between {registry[value]} and {split}')
                registry[value] = split
            for plate in row.get('plates', []):
                text = normalize(plate.get('text', ''))
                if text:
                    if text in seen_plates and seen_plates[text] != split:
                        raise ValueError(f'Data leakage: shared plate identity between {seen_plates[text]} and {split}')
                    seen_plates[text] = split
    save_json(args.output, {'counts': counts, 'checks': 'Explicit groups, exact hashes, labeled plate identities',
              'limitations': 'Near duplicates and incorrect/missing group metadata still require manual review'})
    print('Split checks passed for explicit groups, exact duplicates and known plate identities.')


def research(args):
    from src.experiments import run_study
    from src.pretrained import PretrainedReader
    workspace = Path(args.workspace).resolve()
    model = Path(args.model)
    if not model.is_absolute():
        model = workspace / model
    result = run_study(args.manifest, model, get_classifier(model),
                       PretrainedReader(workspace / 'models/pretrained'), workspace, args.output,
                       scope=args.scope, limit=args.limit, seed=args.seed,
                       progress=lambda message: print(message, flush=True))
    print(json.dumps({'images': result['selected_images'], 'scope': result['scope'],
                      'output': str(Path(args.output).resolve())}, indent=2))


def verify_otsu(args):
    from src.experiments import benchmark_otsu
    report = benchmark_otsu(args.manifest, args.output, args.limit, args.repeats, args.seed)
    print(json.dumps({'plates': report['plates'], 'matching_thresholds': report['matching_thresholds'],
                      'matching_masks': report['matching_masks'], 'output': str(Path(args.output).resolve())}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    demo_parser = commands.add_parser('demo')
    demo_parser.add_argument('--input', required=True)
    demo_parser.add_argument('--output', default='results/demo')
    demo_parser.set_defaults(function=demo)
    train_parser = commands.add_parser('train')
    source = train_parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--characters', help='Training-only glyph directories; isolated Otsu preprocessing')
    source.add_argument('--glyph-manifest', help='Verified character boxes on whole plate crops; four training variants')
    train_parser.add_argument('--config', default=None)
    train_parser.add_argument('--classifier', choices=['svm', 'knn'], default='svm')
    train_parser.add_argument('--white-foreground', action='store_true')
    train_parser.add_argument('--allow-automatic-labels', action='store_true', help='TRAIN only: opt into explicitly marked, unverified sequence alignments')
    for split in ['validation', 'test']:
        held_out_source = train_parser.add_mutually_exclusive_group()
        held_out_source.add_argument('--' + split + '-characters', help=f'Optional labeled {split} character directory')
        held_out_source.add_argument('--' + split + '-glyph-manifest', help=f'Verified whole-plate {split} glyph boxes; never fitted')
    train_parser.add_argument('--data-kind', choices=['real', 'synthetic', 'unspecified'], default='unspecified')
    train_parser.add_argument('--output', default='models/characters.joblib')
    train_parser.set_defaults(function=train)
    automatic_parser = commands.add_parser('train-auto')
    automatic_parser.add_argument('--workspace', default='.')
    automatic_parser.add_argument('--source', default=None, help='wirqhuy lp_ocr_dataset_vi directory')
    automatic_parser.add_argument('--train-plates', type=int, default=3000)
    automatic_parser.add_argument('--validation-plates', type=int, default=200)
    automatic_parser.add_argument('--seed', type=int, default=42)
    automatic_parser.add_argument('--reuse-prepared', action='store_true', help='Reuse a matching prepared snapshot after config/split checksum checks')
    automatic_parser.add_argument('--output', default='models/characters.joblib')
    automatic_parser.set_defaults(function=train_automatic, data_kind='real')
    character_parser = commands.add_parser('score-characters')
    character_parser.add_argument('--characters', required=True)
    character_parser.add_argument('--model', required=True)
    character_parser.add_argument('--white-foreground', action='store_true')
    character_parser.add_argument('--output', default='results/character_scores.json')
    character_parser.set_defaults(function=score_characters)
    evaluation_parser = commands.add_parser('evaluate')
    evaluation_parser.add_argument('--manifest', required=True)
    evaluation_parser.add_argument('--iou', type=float, default=0.5)
    evaluation_parser.add_argument('--scope', choices=['end-to-end', 'crop'], default='end-to-end')
    evaluation_parser.add_argument('--all-methods', action='store_true')
    evaluation_parser.add_argument('--warmup', type=int, default=3)
    evaluation_parser.add_argument('--output', default='results/evaluation.json')
    evaluation_parser.set_defaults(function=evaluate)
    benchmark_parser = commands.add_parser('benchmark-otsu')
    benchmark_parser.add_argument('--input', required=True)
    benchmark_parser.add_argument('--repeats', type=int, default=100)
    benchmark_parser.add_argument('--output', default='results/otsu_benchmark.json')
    benchmark_parser.set_defaults(function=benchmark_otsu)
    split_parser = commands.add_parser('check-splits')
    for split in ['train', 'validation', 'test']:
        split_parser.add_argument('--' + split, required=True)
    split_parser.add_argument('--output', default='results/split_checks.json')
    split_parser.set_defaults(function=check_splits)
    research_parser = commands.add_parser('research')
    research_parser.add_argument('--manifest', required=True)
    research_parser.add_argument('--model', default='models/characters.joblib')
    research_parser.add_argument('--workspace', default=str(Path(__file__).resolve().parent))
    research_parser.add_argument('--scope', choices=['crop', 'end-to-end'], default='crop')
    research_parser.add_argument('--limit', type=int, default=10)
    research_parser.add_argument('--seed', type=int, default=42)
    research_parser.add_argument('--output', default='results/research/crop')
    research_parser.set_defaults(function=research)
    verification_parser = commands.add_parser('verify-otsu')
    verification_parser.add_argument('--manifest', required=True)
    verification_parser.add_argument('--limit', type=int, default=5)
    verification_parser.add_argument('--repeats', type=int, default=50)
    verification_parser.add_argument('--seed', type=int, default=42)
    verification_parser.add_argument('--output', default='results/research/crop')
    verification_parser.set_defaults(function=verify_otsu)
    for subparser in [demo_parser, evaluation_parser]:
        subparser.add_argument('--model', help='Trusted locally trained model')
        subparser.add_argument('--method', choices=METHODS, default='baseline')
        subparser.add_argument('--config', default=None)
    args = parser.parse_args()
    try:
        if getattr(args, 'warmup', 0) < 0:
            raise ValueError('warmup cannot be negative')
        args.function(args)
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as error:
        parser.exit(2, f'Error: {error}\n')


if __name__ == '__main__':
    main()
