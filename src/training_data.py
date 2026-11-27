"""Local OCR crop preparation for explicit review or automatic weak supervision.

Proposals are never training labels. Only explicit user confirmation exports a
record to a reviewed glyph manifest. Automatic labels use a separate manifest,
remain verified=false, and may only train via an explicit opt-in.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np

from src.pipeline import (config_for, decode_image, order_characters, prepare_mask,
                          read_image, segment_characters, write_image,
                          find_plate_corners, rectify)

METHODS = ('baseline', 'clahe', 'adaptive', 'proposed')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_review(path):
    path = Path(path)
    if not path.exists():
        return {'version': 1, 'records': []}
    state = json.loads(path.read_text(encoding='utf-8'))
    if state.get('version') != 1 or not isinstance(state.get('records'), list):
        raise ValueError('Review queue has an unsupported format')
    return state


def propose_characters(plate, text, method='baseline', config_path=None):
    _, boxes, mask = segment_characters(plate, config_for(method, config_path))
    characters = []
    for index, (left, top, width, height) in enumerate(boxes):
        characters.append({
            'bbox': [int(np.floor(left * plate.shape[1] / mask.shape[1])),
                     int(np.floor(top * plate.shape[0] / mask.shape[0])),
                     int(np.ceil((left + width) * plate.shape[1] / mask.shape[1])),
                     int(np.ceil((top + height) * plate.shape[0] / mask.shape[0]))],
            # Count equality only proposes an alignment; it does not verify it.
            'label': text[index] if len(boxes) == len(text) else '',
            'verified': False,
        })
    return characters


def select_plates(rows, count, seed):
    """One source photo per plate group, interleaving source subsets."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    buckets, seen_groups = defaultdict(list), set()
    for row in rows:
        group = row.get('group_id')
        if not group:
            raise ValueError('Every source image needs a group_id')
        if group in seen_groups:
            continue
        seen_groups.add(group)
        buckets[row.get('source_subset', 'unknown')].append(row)
    ordered = []
    for index in range(max((len(bucket) for bucket in buckets.values()), default=0)):
        for subset in sorted(buckets):
            if index < len(buckets[subset]):
                ordered.append(buckets[subset][index])
                if len(ordered) == count:
                    return ordered
    return ordered


def prepare_review(workspace, train_count=200, validation_count=50, seed=42):
    workspace = Path(workspace)
    if any(isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 2000
           for count in [train_count, validation_count]):
        raise ValueError('Choose between 1 and 2000 plate images per split')
    queue_path = workspace / 'data' / 'labeling' / 'review.json'
    state = read_review(queue_path)
    config_path = workspace / 'configs' / 'default.json'
    selected = {}
    for split, count in [('train', train_count), ('validation', validation_count)]:
        manifest = workspace / 'data' / 'ocr' / f'{split}.json'
        rows = json.loads(manifest.read_text(encoding='utf-8-sig'))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'Empty or invalid source manifest: {manifest}')
        if any(row.get('split', split) != split for row in rows):
            raise ValueError(f'Source manifest contains the wrong split: {split}')
        selected[split] = select_plates(rows, count, seed)
    group_sets = [{row['group_id'] for row in selected[split]} for split in selected]
    if group_sets[0] & group_sets[1]:
        raise ValueError('Train and validation source plate groups overlap')
    existing_ids = {record['id'] for record in state['records']}
    # Save each crop immediately; existing confirmations are never reset.
    for split, rows in selected.items():
        manifest = workspace / 'data' / 'ocr' / f'{split}.json'
        for row in rows:
            if len(row.get('plates', [])) != 1:
                raise ValueError('OCR review expects one annotated plate per image')
            source_path = (manifest.parent / row['image']).resolve()
            raw = source_path.read_bytes()
            source_hash = hashlib.sha256(raw).hexdigest()
            if row.get('image_sha256', source_hash) != source_hash:
                raise ValueError(f'Source image changed since the dataset audit: {source_path.name}')
            annotation = row['plates'][0]
            text = annotation['text'].upper()
            if not re.fullmatch(r'[A-ZĐ0-9]+', text):
                raise ValueError(f'Unsupported source plate string: {text}')
            image = decode_image(raw)
            left, top, right, bottom = annotation['bbox']
            if (any(not isinstance(value, int) for value in annotation['bbox'])
                    or not 0 <= left < right <= image.shape[1]
                    or not 0 <= top < bottom <= image.shape[0]):
                raise ValueError(f'Invalid source plate bbox: {source_path.name}')
            identifier = hashlib.sha256(json.dumps([split, source_hash, annotation['bbox']]).encode()).hexdigest()[:24]
            if identifier in existing_ids:
                continue
            plate = image[top:bottom, left:right].copy()
            crop_path = queue_path.parent / 'plates' / split / f'{identifier}.png'
            write_image(crop_path, plate)
            record = {
                'id': identifier, 'split': split, 'group_id': row['group_id'],
                'source_subset': row.get('source_subset', 'unknown'),
                'source_image': Path(os.path.relpath(source_path, queue_path.parent)).as_posix(),
                'source_image_sha256': source_hash, 'source_bbox': annotation['bbox'],
                'source_text': text, 'text': text,
                'image': crop_path.relative_to(queue_path.parent).as_posix(),
                'crop_sha256': hashlib.sha256(crop_path.read_bytes()).hexdigest(),
                'status': 'pending', 'proposal_method': 'baseline',
                'characters': propose_characters(plate, text, config_path=config_path),
            }
            state['records'].append(record)
            existing_ids.add(identifier)
        # Checkpoint per split so interruptions do not erase prior user work.
        write_json(queue_path, state)
    export_confirmed(queue_path, state)
    return state


def export_confirmed(queue_path, state):
    for split in ['train', 'validation']:
        accepted = [record for record in state['records']
                    if record['split'] == split and record['status'] == 'accepted']
        write_json(Path(queue_path).parent / f'glyph_{split}.json', accepted)


def validate_characters(plate, characters, text, config_path=None, mark_verified=True):
    text = text.strip().upper()
    if not re.fullmatch(r'[A-ZĐ0-9]+', text) or not characters:
        raise ValueError('Nhập chuỗi biển và ít nhất một ô ký tự hợp lệ.')
    validated, seen = [], set()
    for character in characters:
        label = str(character.get('label', '')).strip().upper()
        if not re.fullmatch(r'[A-ZĐ0-9]', label):
            raise ValueError('Mỗi ô phải có đúng một nhãn A–Z, Đ hoặc 0–9.')
        try:
            values = [float(value) for value in character['bbox']]
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError('Tọa độ ô ký tự phải là số nguyên.') from error
        if len(values) != 4 or any(not math.isfinite(value) or not value.is_integer() for value in values):
            raise ValueError('Tọa độ ô ký tự phải gồm bốn số nguyên hữu hạn.')
        left, top, right, bottom = [int(value) for value in values]
        if not (0 <= left < right <= plate.shape[1] and 0 <= top < bottom <= plate.shape[0]):
            raise ValueError('Ô ký tự rỗng hoặc nằm ngoài crop biển số.')
        box = (left, top, right, bottom)
        if box in seen:
            raise ValueError('Có ô ký tự bị lặp; hãy xóa dòng thừa.')
        seen.add(box)
        validated.append({'bbox': list(box), 'label': label, 'verified': mark_verified})
    by_box = {tuple(item['bbox']): item for item in validated}
    ordered = order_characters([[item['bbox'][0], item['bbox'][1],
                                 item['bbox'][2] - item['bbox'][0], item['bbox'][3] - item['bbox'][1]]
                                for item in validated])
    validated = [by_box[(left, top, left + width, top + height)] for left, top, width, height in ordered]
    if ''.join(item['label'] for item in validated) != text:
        raise ValueError('Nhãn theo thứ tự đọc chưa khớp chuỗi biển đã kiểm tra.')
    for method in METHODS:
        mask, _ = prepare_mask(plate, config_for(method, config_path))
        for index, item in enumerate(validated):
            left, top, right, bottom = item['bbox']
            crop = mask[int(np.floor(top * mask.shape[0] / plate.shape[0])):
                        int(np.ceil(bottom * mask.shape[0] / plate.shape[0])),
                        int(np.floor(left * mask.shape[1] / plate.shape[1])):
                        int(np.ceil(right * mask.shape[1] / plate.shape[1]))]
            if not np.any(crop):
                raise ValueError(f'Ký tự {index + 1} có mask rỗng ở cấu hình {method}; sửa ô hoặc bỏ qua ảnh.')
    return validated, text


def save_review(queue_path, identifier, characters=None, text=None, confirmed=False,
                skip=False, config_path=None, proposal_method=None):
    state = read_review(queue_path)
    record = next((item for item in state['records'] if item['id'] == identifier), None)
    if record is None:
        raise ValueError('Không tìm thấy ảnh trong hàng đợi.')
    if skip:
        record['status'] = 'skipped'
    else:
        crop_path = Path(queue_path).parent / record['image']
        if hashlib.sha256(crop_path.read_bytes()).hexdigest() != record['crop_sha256']:
            raise ValueError('Crop đã thay đổi sau khi chuẩn bị; cần kiểm tra lại dữ liệu.')
        plate = read_image(crop_path)
        if proposal_method is not None:
            if record['status'] == 'accepted':
                raise ValueError('Không tự thay gợi ý trên ảnh đã xác nhận.')
            record['characters'] = propose_characters(plate, record['text'], proposal_method, config_path)
            record['proposal_method'] = proposal_method
            record['status'] = 'pending'
        else:
            if confirmed is not True:
                raise ValueError('Cần xác nhận đã kiểm tra từng crop và nhãn ký tự.')
            validated, text = validate_characters(plate, characters, text, config_path)
            record.update(characters=validated, text=text, status='accepted',
                          reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
                          label_source='user_confirmation')
    record['revision'] = record.get('revision', 0) + 1
    write_json(queue_path, state)
    export_confirmed(queue_path, state)
    return state


def review_statistics(state):
    result = {}
    for split in ['train', 'validation']:
        records = [item for item in state['records'] if item['split'] == split]
        counts = Counter(item['label'] for record in records if record['status'] == 'accepted'
                         for item in record['characters'])
        result[split] = {'plates': len(records),
                         'accepted': sum(item['status'] == 'accepted' for item in records),
                         'skipped': sum(item['status'] == 'skipped' for item in records),
                         'characters': sum(counts.values()), 'class_counts': dict(sorted(counts.items()))}
    return result


def automatic_alignment(plate, text, layout, config_path=None):
    """Heuristic sequence alignment for TRAIN only, not verified ground truth.

    Count agreement is necessary but insufficient. Additional geometry/ink
    filters remove obvious errors; accepted alignments can still contain noise.
    """
    failures = []
    for method in METHODS:
        _, boxes, mask = segment_characters(plate, config_for(method, config_path))
        reason = None
        if len(boxes) != len(text):
            failures.append(f'{method}:count_mismatch')
            continue
        by_y = sorted(boxes, key=lambda box: box[1] + box[3] / 2)
        heights = np.array([box[3] for box in boxes])
        centers = np.array([box[1] + box[3] / 2 for box in by_y])
        split = int(np.argmax(np.diff(centers))) + 1 if len(centers) > 1 else 0
        two_rows = bool(split and np.diff(centers).max() > 0.5 * np.median(heights)
                        and split >= 2 and len(boxes) - split >= 2)
        if (layout == 'one_row' and two_rows) or (layout == 'two_rows' and not two_rows):
            failures.append(f'{method}:layout_mismatch')
            continue
        rows = [by_y[:split], by_y[split:]] if two_rows else [by_y]
        if two_rows and not (2 <= len(rows[0]) <= 5 and 3 <= len(rows[1]) <= 6):
            failures.append(f'{method}:row_counts')
            continue
        for row in rows:
            row = sorted(row, key=lambda box: box[0])
            row_heights = np.array([box[3] for box in row])
            row_centers = np.array([box[1] + box[3] / 2 for box in row])
            if row_heights.max() / row_heights.min() > 1.8:
                reason = 'height_outlier'
            if np.ptp(row_centers) > 0.45 * np.median(row_heights):
                reason = 'unaligned_row'
            widths = [box[2] for box in row]
            gaps = [right[0] - left[0] - left[2] for left, right in zip(row, row[1:])]
            if gaps and (min(gaps) < -0.15 * np.median(widths) or max(gaps) > 3.5 * np.median(widths)):
                reason = 'spacing_outlier'
            for left, top, width, height in row:
                density = np.count_nonzero(mask[top:top + height, left:left + width]) / (width * height)
                if not 0.12 <= density <= 0.85:
                    reason = 'ink_density'
                if height * plate.shape[0] / mask.shape[0] < 6:
                    reason = 'low_resolution'
        if reason:
            failures.append(f'{method}:{reason}')
            continue
        proposed = propose_characters(plate, text, method, config_path)
        try:
            characters, _ = validate_characters(plate, proposed, text, config_path, mark_verified=False)
        except ValueError:
            failures.append(f'{method}:invalid_or_empty_glyph')
            continue
        return characters, method, failures
    return None, None, failures


def prepare_ocr_manifests(workspace, source=None, seed=42):
    """Audit wirqhuy's cropped-plate/text pairs and regroup by plate identity."""
    workspace = Path(workspace).resolve()
    source = Path(source).resolve() if source else workspace / 'data/raw/wirqhuy-ocr/lp_ocr_dataset_vi'
    directory = workspace / 'data' / 'ocr'
    records, rejected, label_fingerprints = [], [], {}
    for original_split in ['train', 'val']:
        label_path = source / 'labels' / f'{original_split}.txt'
        raw_labels = label_path.read_bytes()
        label_fingerprints[original_split] = hashlib.sha256(raw_labels).hexdigest()
        for line_number, line in enumerate(raw_labels.decode('utf-8-sig').splitlines(), 1):
            if not line.strip():
                continue
            try:
                name, source_text = line.split('\t', 1)
                path = (source / name.replace('\\', '/')).resolve()
                if not path.is_relative_to(source):
                    raise ValueError('Image path escapes source folder')
                text = re.sub(r'[\s.\-/]', '', source_text).upper()
                if not re.fullmatch(r'[A-ZĐ0-9]{5,12}', text):
                    raise ValueError('Unsupported plate label')
                raw = path.read_bytes()
                image = decode_image(raw)
                records.append({'image': Path(os.path.relpath(path, directory)).as_posix(),
                                'group_id': 'ocr:' + text, 'source_text': text,
                                'original_label': source_text, 'original_split': original_split,
                                'source_subset': path.stem.split('_')[0], 'input_kind': 'plate_crop',
                                'image_sha256': hashlib.sha256(raw).hexdigest(),
                                'width': image.shape[1], 'height': image.shape[0],
                                'plates': [{'bbox': [0, 0, image.shape[1], image.shape[0]], 'text': text}]})
            except (ValueError, OSError) as error:
                rejected.append({'original_split': original_split, 'line': line_number, 'reason': str(error)})
    by_hash = defaultdict(list)
    for row in records:
        by_hash[row['image_sha256']].append(row)
    retained, duplicates = [], []
    for rows in by_hash.values():
        if len({row['source_text'] for row in rows}) != 1:
            rejected.extend({'image': row['image'], 'reason': 'Identical bytes have conflicting plate text'} for row in rows)
            continue
        retained.append(rows[0])
        duplicates.extend({'image': row['image'], 'kept': rows[0]['image']} for row in rows[1:])
    groups = sorted({row['group_id'] for row in retained})
    random.Random(seed).shuffle(groups)
    train_end, validation_end = int(len(groups) * .7), int(len(groups) * .85)
    if min(train_end, validation_end - train_end, len(groups) - validation_end) < 1:
        raise ValueError('Not enough independent plate groups for train/validation/test')
    assignments = {group: 'train' if index < train_end else 'validation' if index < validation_end else 'test'
                   for index, group in enumerate(groups)}
    manifests = {split: [] for split in ['train', 'validation', 'test']}
    for row in retained:
        split = assignments[row['group_id']]
        manifests[split].append(dict(row, split=split))
    for split, rows in manifests.items():
        write_json(directory / f'{split}.json', rows)
    original_texts = [{row['source_text'] for row in records if row['original_split'] == split}
                      for split in ['train', 'val']]
    audit = {'source': str(source), 'source_name': 'wirqhuy-ocr',
             'source_url': 'https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr',
             'license': 'Local cached Kaggle metadata declares MIT; archive contains no license text; upstream image provenance not verified',
             'input_kind': 'plate_crop', 'character_boxes_available': False,
             'source_label_sha256': label_fingerprints, 'source_records_read': len(records),
             'original_split_plate_overlap': len(original_texts[0] & original_texts[1]),
             'images_retained': len(retained), 'plate_groups': len(groups),
             'rejected': rejected, 'exact_duplicates_removed': duplicates, 'seed': seed,
             'splits': {split: {'images': len(rows), 'plate_groups': len({row['group_id'] for row in rows})}
                        for split, rows in manifests.items()},
             'group_overlap': 0, 'exact_image_overlap': 0, 'near_duplicates_checked': False,
             'note': 'Full-image boxes identify supplied crops only; never use them as detection ground truth.'}
    write_json(directory / 'audit.json', audit)
    return audit


def prepare_automatic_data(workspace, train_count=3000, validation_count=200, seed=42,
                           progress=None, source=None):
    workspace = Path(workspace).resolve()
    if any(isinstance(count, bool) or not isinstance(count, int) or count < 1
           for count in [train_count, validation_count]):
        raise ValueError('Automatic training needs positive train/validation image counts')
    config_path = workspace / 'configs' / 'default.json'
    if progress:
        progress('Đang kiểm tra ảnh/nhãn wirqhuy-ocr và chia nhóm biển số…')
    dataset_audit = prepare_ocr_manifests(workspace, source, seed)
    manifest_directory = workspace / 'data' / 'ocr'
    directory = workspace / 'data' / 'automatic'
    selected, source_fingerprints = {}, {}
    for split, count in [('train', train_count), ('validation', validation_count)]:
        path = manifest_directory / f'{split}.json'
        raw = path.read_bytes()
        source_fingerprints[split] = hashlib.sha256(raw).hexdigest()
        rows = json.loads(raw.decode('utf-8-sig'))
        if not rows or any(row.get('split', split) != split or not row.get('group_id') for row in rows):
            raise ValueError(f'Invalid source {split} manifest')
        selected[split] = select_plates(rows, count, seed)
    # Check source identity before crops or augmentation. Never inspect test.
    for kind, values in {
        'group': [{row['group_id'] for row in rows} for rows in selected.values()],
        'plate text': [{plate['text'].upper() for row in rows for plate in row['plates']} for rows in selected.values()],
    }.items():
        if values[0] & values[1]:
            raise ValueError(f'Data leakage: shared {kind} between train and validation')
    source_hashes = {}
    for split, rows in selected.items():
        source_manifest = manifest_directory / f'{split}.json'
        hashes = set()
        for row in rows:
            path = (source_manifest.parent / row['image']).resolve()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if row.get('image_sha256', digest) != digest:
                raise ValueError(f'Source image changed: {path.name}')
            hashes.add(digest)
        source_hashes[split] = hashes
    if source_hashes['train'] & source_hashes['validation']:
        raise ValueError('Data leakage: shared source image bytes between train and validation')
    accepted, rejected = [], []
    for index, row in enumerate(selected['train']):
        path = (manifest_directory / row['image']).resolve()
        if len(row['plates']) != 1:
            raise ValueError('OCR automatic preparation expects one source plate per image')
        annotation = row['plates'][0]
        text = annotation['text'].upper()
        if not re.fullmatch(r'[A-ZĐ0-9]{5,12}', text):
            rejected.append({'image': row['image'], 'reasons': ['unsupported_source_text']})
            continue
        image = read_image(path)
        left, top, right, bottom = annotation['bbox']
        if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]):
            raise ValueError(f'Invalid plate bbox: {path.name}')
        plate = image[top:bottom, left:right].copy()
        corners = find_plate_corners(plate)
        if corners is not None:
            plate = rectify(plate, corners)
        layout = row.get('layout', 'auto')
        characters, method, failures = automatic_alignment(plate, text, layout, config_path)
        if characters is None:
            rejected.append({'image': row['image'], 'text': text, 'source_subset': row.get('source_subset'),
                             'reasons': failures})
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            identifier = hashlib.sha256(json.dumps([digest, annotation['bbox']]).encode()).hexdigest()[:24]
            crop_path = directory / 'plates' / 'train' / f'{identifier}.png'
            write_image(crop_path, plate)
            accepted.append({
                'image': crop_path.relative_to(directory).as_posix(), 'split': 'train',
                'group_id': row['group_id'], 'source_subset': row.get('source_subset'),
                'source_image': Path(os.path.relpath(path, directory)).as_posix(),
                'source_image_sha256': digest, 'source_bbox': annotation['bbox'],
                'source_text': text, 'text': text, 'characters': characters,
                'crop_sha256': hashlib.sha256(crop_path.read_bytes()).hexdigest(),
                'label_source': 'automatic_sequence_alignment', 'alignment_method': method,
                'rectified': corners is not None,
                'rectification_corners': corners.tolist() if corners is not None else None,
            })
        if progress and ((index + 1) % 100 == 0 or index + 1 == len(selected['train'])):
            progress(f'Đã xử lý {index + 1}/{len(selected["train"])} ảnh train; giữ {len(accepted)} biển.')
    if len({item['label'] for row in accepted for item in row['characters']}) < 2:
        raise ValueError('Automatic filters did not retain at least two character classes')
    validation = []
    for row in selected['validation']:
        record = dict(row)
        path = (manifest_directory / row['image']).resolve()
        record['image'] = Path(os.path.relpath(path, directory)).as_posix()
        validation.append(record)
    write_json(directory / 'glyph_train.json', accepted)
    write_json(directory / 'validation.json', validation)
    counts = Counter(item['label'] for row in accepted for item in row['characters'])
    audit = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'recipe_version': 1,
        'source_name': 'wirqhuy-ocr', 'dataset_audit': dataset_audit,
        'label_quality': 'automatic_unverified', 'verified_by_human': False,
        'seed': seed, 'source_manifest_sha256': source_fingerprints,
        'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'train_candidates': len(selected['train']), 'train_plates_retained': len(accepted),
        'train_unique_glyphs': sum(counts.values()), 'train_class_counts': dict(sorted(counts.items())),
        'train_retained_subsets': dict(Counter(row['source_subset'] for row in accepted)),
        'alignment_methods': dict(Counter(row['alignment_method'] for row in accepted)),
        'rejected': rejected, 'rejection_counts': dict(Counter(reason for row in rejected for reason in row['reasons'])),
        'validation_images': len(validation), 'validation_filtered_by_segmentation': False,
        'validation_unseen_characters': sorted({char for row in validation for plate in row['plates']
                                                for char in plate['text'].upper()} - set(counts)),
        'test_used': False, 'examples': accepted[:6],
        'limitations': ['Count, geometry and ink filters do not prove correct glyph labels.',
                        'Train scores measure agreement with automatic labels, not verified glyph accuracy.',
                        'Validation uses source plate strings, not automatically generated glyph labels.',
                        'Explicit identities and exact hashes do not rule out shared scenes or near duplicates.'],
    }
    write_json(directory / 'audit.json', audit)
    return audit
