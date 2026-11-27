"""Two-stage classical plate detection/recognition; all variants share detection."""
from dataclasses import dataclass, replace
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from .otsu import binarize, otsu_threshold

cv2.setNumThreads(1)


@dataclass(frozen=True)
class Config:
    clahe: bool = False
    adaptive: bool = False
    morphology: bool = True
    max_width: int = 1280
    gaussian_kernel: int = 3
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    adaptive_block: int = 31
    adaptive_constant: float = 9.0
    plate_height: int = 120
    min_candidate_width: int = 40
    min_candidate_height: int = 15
    min_plate_ratio: float = 0.8
    max_plate_ratio: float = 6.5
    max_candidates: int = 30
    nms_iou: float = 0.35
    min_character_height: float = 0.18
    max_character_height: float = 0.95
    min_character_area: int = 15

    def __post_init__(self):
        for name in ['max_width', 'plate_height', 'min_candidate_width', 'min_candidate_height', 'max_candidates', 'clahe_grid', 'min_character_area']:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ['gaussian_kernel', 'adaptive_block']:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 3 or value % 2 == 0:
                raise ValueError(f'{name} must be an odd integer >= 3')
        if not 0 < self.nms_iou <= 1 or not 0 < self.min_plate_ratio < self.max_plate_ratio:
            raise ValueError('Invalid detection ratios or NMS threshold')
        if not 0 < self.min_character_height < self.max_character_height <= 1:
            raise ValueError('Invalid character height range')
        if not np.isfinite(self.clahe_clip) or self.clahe_clip <= 0 or not np.isfinite(self.adaptive_constant):
            raise ValueError('Invalid recognition parameters')


def config_for(method='baseline', path=None):
    config = Config(**json.loads(Path(path).read_text(encoding='utf-8-sig'))) if path else Config()
    variants = {'baseline': (False, False), 'clahe': (True, False), 'adaptive': (False, True), 'proposed': (True, True)}
    if method not in variants:
        raise ValueError(f'Unknown method: {method}')
    clahe, adaptive = variants[method]
    return replace(config, clahe=clahe, adaptive=adaptive)


def validate_image(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2:
        raise ValueError('Expected a nonempty uint8 BGR image with width/height >= 2')
    if image.shape[0] * image.shape[1] > 40_000_000:
        raise ValueError('Image exceeds the 40 megapixel limit')


def decode_image(data):
    if not data:
        raise ValueError('Empty image file')
    try:
        with Image.open(BytesIO(data)) as header:
            if header.width * header.height > 40_000_000:
                raise ValueError('Image exceeds the 40 megapixel limit')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError('Cannot read image header') from error
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    validate_image(image)
    return image


def read_image(path):
    return decode_image(Path(path).read_bytes())


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f'Cannot encode image: {path}')
    encoded.tofile(path)


def box_iou(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    areas = [max(0, box[2] - box[0]) * max(0, box[3] - box[1]) for box in [first, second]]
    union = sum(areas) - intersection
    return intersection / union if union else 0.0


def ordered_corners(points, image_shape):
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all() or len(np.unique(points, axis=0)) != 4:
        raise ValueError('Need four distinct finite corners')
    if np.any(points < 0) or np.any(points[:, 0] >= image_shape[1]) or np.any(points[:, 1] >= image_shape[0]):
        raise ValueError('Corners outside image')
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
    lengths = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 25 or min(lengths) < 5:
        raise ValueError('Degenerate quadrilateral')
    return points


def rectify(image, points):
    points = ordered_corners(points, image.shape)
    top_left, top_right, bottom_right, bottom_left = points
    width = round(float(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))))
    height = round(float(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(points, target)
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-10:
        raise ValueError('Invalid perspective transform')
    return cv2.warpPerspective(image, transform, (width, height))


def find_plate_corners(plate):
    # Estimate the bright plate border, not the quadrilateral around text edges.
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    mask = binarize(gray, dark_foreground=False)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        fraction = cv2.contourArea(contour) / gray.size
        if not 0.45 <= fraction <= 0.98:
            continue
        polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4:
            continue
        try:
            return ordered_corners(polygon.reshape(4, 2), plate.shape)
        except ValueError:
            continue
    return None


def longest_character_run(boxes):
    """Separate an isolated trim/reflector from a nearby text sequence."""
    if not boxes:
        return []
    typical_height = float(np.median([box[3] for box in boxes]))
    groups = [[]]
    for box in sorted(boxes, key=lambda item: item[0]):
        if groups[-1] and box[0] - groups[-1][-1][0] - groups[-1][-1][2] > 1.4 * typical_height:
            groups.append([])
        groups[-1].append(box)
    return max(groups, key=len)


def plate_structure_score(gray, color=None):
    """Check for aligned character-sized components; no OCR or class labels."""
    height, width = gray.shape
    if min(height, width) < 8 or np.percentile(gray, 95) - np.percentile(gray, 5) < 30:
        return None
    normalized = cv2.resize(gray, (max(16, round(width * 96 / height)), 96))
    threshold = otsu_threshold(normalized)
    hsv = None
    if color is not None:
        hsv = cv2.cvtColor(cv2.resize(color, (normalized.shape[1], 96)), cv2.COLOR_BGR2HSV)
        bright_mask = np.where(normalized > threshold, 255, 0).astype(np.uint8)
        bright_count, _, bright_stats, _ = cv2.connectedComponentsWithStats(bright_mask, connectivity=8)
        largest_bright = max(bright_stats[1:bright_count, cv2.CC_STAT_AREA], default=0) / bright_mask.size
        if (np.any(bright_mask) and largest_bright < .3
                and np.median(hsv[:, :, 1][bright_mask > 0]) > 90):
            return None
    best = None
    for inverted in [False, True]:
        mask = np.where(normalized > threshold if inverted else normalized <= threshold, 255, 0).astype(np.uint8)
        if not .04 <= np.count_nonzero(mask) / mask.size <= .5:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for left, top, component_width, component_height, area in stats[1:count]:
            density = area / (component_width * component_height)
            if (.2 <= component_height / 96 <= .88 and .12 <= component_width / component_height <= 1.0
                    and .12 <= density <= .85 and area >= 12):
                boxes.append([int(left), int(top), int(component_width), int(component_height)])
        if not 4 <= len(boxes) <= 12:
            continue
        boxes = filter_character_boxes(boxes)
        if len(boxes) < 4:
            continue
        by_y = sorted(boxes, key=lambda box: box[1] + box[3] / 2)
        typical_height = float(np.median([box[3] for box in boxes]))
        centers_y = np.array([box[1] + box[3] / 2 for box in by_y])
        gaps = np.diff(centers_y)
        split = int(np.argmax(gaps)) + 1
        two_rows = bool(gaps.max() > .55 * typical_height and split >= 2 and len(boxes) - split >= 2)
        rows = [by_y[:split], by_y[split:]] if two_rows else [boxes]
        rows = [longest_character_run(filter_character_boxes(row)) for row in rows]
        boxes = [box for row in rows for box in row]
        if any(len(row) < (2 if two_rows else 4) for row in rows):
            continue
        alignment_errors = []
        valid = True
        for row in rows:
            row = sorted(row, key=lambda box: box[0])
            heights = np.array([box[3] for box in row])
            centers = np.array([[box[0] + box[2] / 2, box[1] + box[3] / 2] for box in row])
            if (heights.max() / heights.min() > 1.8
                    or np.ptp(centers[:, 0]) < .25 * (len(row) - 1) * np.median(heights)):
                valid = False
                break
            slope, intercept = np.polyfit(centers[:, 0], centers[:, 1], 1)
            residual = np.mean(abs(centers[:, 1] - slope * centers[:, 0] - intercept)) / np.median(heights)
            if abs(slope) > .65 or residual > .22:
                valid = False
                break
            alignment_errors.append(float(residual))
        if not valid:
            continue
        left = min(box[0] for box in boxes)
        top = min(box[1] for box in boxes)
        right = max(box[0] + box[2] for box in boxes)
        bottom = max(box[1] + box[3] for box in boxes)
        coverage = (right - left) * (bottom - top) / normalized.size
        if not .18 <= coverage <= .92:
            continue
        score = len(boxes) * (1 - np.mean(alignment_errors)) + 2 * coverage
        if inverted and hsv is not None:
            # Bright lettering on common dark VN plates is approximately white;
            # reject saturated bright overlays such as orange date stamps.
            foreground_saturation = float(np.median(hsv[:, :, 1][mask > 0]))
            if foreground_saturation > 90:
                continue
        result = {'structure_score': float(score), 'character_regions': len(boxes),
                  'layout': 'two_rows' if two_rows else 'one_row',
                  'text_bounds': [left / normalized.shape[1], top / 96,
                                  right / normalized.shape[1], bottom / 96],
                  'character_height_ratio': typical_height / 96,
                  'structure_boxes': boxes, 'light_characters': inverted}
        if best is None or result['structure_score'] > best['structure_score']:
            best = result
    return best


def detect_plates(image, config):
    validate_image(image)
    scale = min(1.0, config.max_width / image.shape[1])
    resized = cv2.resize(image, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # Deliberately independent of config.clahe and config.adaptive for B0-B3.
    smooth = cv2.GaussianBlur(gray, (config.gaussian_kernel, config.gaussian_kernel), 0)
    gradient = cv2.convertScaleAbs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3))
    edges = binarize(gradient, dark_foreground=False)
    # Black-hat keeps narrow dark text while suppressing broad body/window areas.
    feature_size = max(9, round(gray.shape[1] * .025)) | 1
    blackhat = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (feature_size, feature_size)))
    text_edges = binarize(blackhat, dark_foreground=False)
    masks, candidates, proposals = [], [], []
    contour_debug = resized.copy()
    kernel_factor = gray.shape[1] / 640
    minimum_width = min(config.min_candidate_width, max(20, round(config.min_candidate_width * kernel_factor)))
    minimum_height = min(config.min_candidate_height, max(10, round(config.min_candidate_height * kernel_factor)))
    kernel_sizes = [(17, 3), (9, 7), (7, 3), (13, 5), (5, 11)]
    for source_edges in [edges, text_edges]:
        for base_width, base_height in kernel_sizes:
            kernel_size = (max(3, round(base_width * kernel_factor)) | 1,
                           max(1, round(base_height * kernel_factor)) | 1)
            mask = cv2.morphologyEx(source_edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)) if config.morphology else source_edges.copy()
            masks.append(mask)
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)
                if width < minimum_width or height < minimum_height:
                    continue
                if not config.min_plate_ratio <= width / height <= config.max_plate_ratio or not 0.0005 <= width * height / gray.size <= 0.35:
                    continue
                density = float(np.count_nonzero(edges[y:y + height, x:x + width])) / (width * height)
                if not 0.06 <= density <= 0.8:
                    continue
                pad_x, pad_y = max(2, round(width * 0.08)), max(2, round(height * 0.12))
                local_box = [max(0, x - pad_x), max(0, y - pad_y),
                             min(gray.shape[1], x + width + pad_x), min(gray.shape[0], y + height + pad_y)]
                proposals.append(local_box)
    seen = set()
    for left, top, right, bottom in proposals:
        local_box = (left, top, right, bottom)
        if local_box in seen:
            continue
        seen.add(local_box)
        structure = plate_structure_score(gray[top:bottom, left:right], resized[top:bottom, left:right])
        if structure is None:
            continue
        text_left, text_top, text_right, text_bottom = structure['text_bounds']
        glyph_height = structure['character_height_ratio'] * (bottom - top)
        refined_left = max(0, int(left + text_left * (right - left) - .3 * glyph_height))
        refined_top = max(0, int(top + text_top * (bottom - top) - .22 * glyph_height))
        refined_right = min(gray.shape[1], int(np.ceil(left + text_right * (right - left) + .3 * glyph_height)))
        refined_bottom = min(gray.shape[0], int(np.ceil(top + text_bottom * (bottom - top) + .22 * glyph_height)))
        box = [max(0, int(refined_left / scale)), max(0, int(refined_top / scale)),
               min(image.shape[1], int(np.ceil(refined_right / scale))), min(image.shape[0], int(np.ceil(refined_bottom / scale)))]
        candidates.append({'bbox': box, 'rank_score': structure['structure_score'],
                           'character_regions': structure['character_regions'], 'layout': structure['layout']})
        cv2.rectangle(contour_debug, (refined_left, refined_top), (refined_right - 1, refined_bottom - 1), (0, 180, 0), 1)
    selected = []
    for candidate in sorted(candidates, key=lambda item: item['rank_score'], reverse=True):
        box = candidate['bbox']
        duplicate = False
        for kept in selected:
            other = kept['bbox']
            contained = other[0] <= box[0] and other[1] <= box[1] and other[2] >= box[2] and other[3] >= box[3]
            if contained or box_iou(box, other) >= config.nms_iou:
                duplicate = True
                break
        if not duplicate:
            selected.append({**candidate, 'candidate_id': len(selected)})
        if len(selected) >= config.max_candidates:
            break
    return selected, {'gray': gray, 'gaussian': smooth, 'sobel': gradient, 'detection_threshold': edges,
                      'blackhat': blackhat, 'text_threshold': text_edges,
                      'morphology_text_long': masks[len(kernel_sizes)],
                      'morphology_text_square': masks[len(kernel_sizes) + 1],
                      'morphology_long': masks[0], 'morphology_square': masks[1], 'contours': contour_debug,
                      'proposal_count': len(seen), 'validated_count': len(candidates),
                      'validated_candidates': candidates}


def order_characters(boxes):
    if not boxes:
        return []
    by_center = sorted(boxes, key=lambda box: box[1] + box[3] / 2)
    median_height = float(np.median([box[3] for box in boxes]))
    gaps = [by_center[index + 1][1] + by_center[index + 1][3] / 2 - by_center[index][1] - by_center[index][3] / 2 for index in range(len(by_center) - 1)]
    if gaps:
        split = int(np.argmax(gaps)) + 1
        if max(gaps) > 0.5 * median_height and split >= 2 and len(boxes) - split >= 2:
            return sorted(by_center[:split], key=lambda box: box[0]) + sorted(by_center[split:], key=lambda box: box[0])
    return sorted(boxes, key=lambda box: box[0])


def remove_plate_frame(mask):
    """Remove long frame strokes near the crop boundary, preserving glyphs."""
    height, width = mask.shape
    cleaned = mask.copy()
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                  np.ones((1, max(3, round(width * .6))), np.uint8))
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                np.ones((max(3, round(height * .85)), 1), np.uint8))
    boundary_y = max(1, round(height * .12))
    boundary_x = max(1, round(width * .06))
    horizontal[boundary_y:height - boundary_y] = 0
    vertical[:, boundary_x:width - boundary_x] = 0
    cleaned[(horizontal > 0) | (vertical > 0)] = 0
    return cleaned


def mask_geometry_score(mask, boxes):
    """Rank segmentation hypotheses without OCR, labels or expected length."""
    if not boxes:
        return -1.0
    quality = []
    for left, top, width, height in boxes:
        density = np.count_nonzero(mask[top:top + height, left:left + width]) / (width * height)
        quality.append(min(1., height / (.35 * mask.shape[0]))
                       * min(1., density / .18) * min(1., max(0., .9 - density) / .15))
    foreground = np.count_nonzero(mask) / mask.size
    return float(sum(quality) - max(0., foreground - .55) * 12
                 - max(0, len(boxes) - 12) * 2)


def filter_character_boxes(boxes):
    """Remove height/line outliers, allowing a sloping line of text."""
    if len(boxes) < 3:
        return boxes
    typical_height = float(np.median([box[3] for box in boxes]))
    regular = [box for box in boxes if .55 * typical_height <= box[3] <= 1.6 * typical_height]
    if len(regular) < 3 or len(regular) > 40:
        return regular
    centers = np.array([[x + width / 2, y + height / 2] for x, y, width, height in regular])
    best = list(range(len(regular)))
    best_count = 0
    for first in range(len(regular)):
        for second in range(first + 1, len(regular)):
            distance_x = centers[second, 0] - centers[first, 0]
            if abs(distance_x) < typical_height:
                continue
            slope = (centers[second, 1] - centers[first, 1]) / distance_x
            if abs(slope) > .65:
                continue
            residual = abs(centers[:, 1] - centers[first, 1] - slope * (centers[:, 0] - centers[first, 0]))
            inliers = np.flatnonzero(residual <= .28 * typical_height).tolist()
            if len(inliers) > best_count:
                best_count, best = len(inliers), inliers
    # Only reject off-line marks when one line explains nearly the whole crop;
    # otherwise retain both rows rather than dropping a short upper row.
    if best_count >= max(3, len(regular) - 1):
        return [regular[index] for index in best]
    return regular


def prepare_mask(plate, config):
    validate_image(plate)
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    width = max(32, min(1600, round(gray.shape[1] * config.plate_height / gray.shape[0])))
    gray = cv2.resize(gray, (width, config.plate_height))
    debug = {'recognition_gray': gray}
    dark_mask = binarize(gray)
    border = max(1, min(gray.shape) // 10)
    border_pixels = np.concatenate([dark_mask[:border].ravel(), dark_mask[-border:].ravel(),
                                    dark_mask[:, :border].ravel(), dark_mask[:, -border:].ravel()])
    legacy_inverted = bool(np.mean(dark_mask > 0) > .55 and np.mean(border_pixels > 0) > .55)
    legacy_normalized = 255 - gray if legacy_inverted else gray
    legacy_processed = cv2.createCLAHE(config.clahe_clip, (config.clahe_grid, config.clahe_grid)).apply(legacy_normalized) if config.clahe else legacy_normalized
    legacy_mask = cv2.adaptiveThreshold(legacy_processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, config.adaptive_block, config.adaptive_constant) if config.adaptive else binarize(legacy_processed)
    _, legacy_boxes = segments_from_mask(legacy_mask, config)
    if len(legacy_boxes) >= 6:
        debug.update(polarity_normalized_gray=legacy_normalized, polarity_inverted=legacy_inverted,
                     character_mask_before_cleanup=legacy_mask, character_mask=legacy_mask,
                     threshold_source='original_mask', recognition_threshold=None,
                     mask_hypotheses=[{'source': 'original_mask', 'inverted': legacy_inverted,
                                       'score': mask_geometry_score(legacy_mask, legacy_boxes),
                                       'character_count': len(legacy_boxes)}])
        if config.clahe:
            debug['clahe'] = legacy_processed
        return legacy_mask, debug
    hypotheses = []
    for inverted in [False, True]:
        normalized = 255 - gray if inverted else gray
        processed = cv2.createCLAHE(config.clahe_clip, (config.clahe_grid, config.clahe_grid)).apply(normalized) if config.clahe else normalized
        if config.adaptive:
            masks = [('adaptive', None, cv2.adaptiveThreshold(processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                             cv2.THRESH_BINARY_INV, config.adaptive_block, config.adaptive_constant))]
        else:
            margin_y, margin_x = max(1, round(gray.shape[0] * .12)), max(1, round(gray.shape[1] * .05))
            regions = [('whole_crop', processed),
                       ('inner_crop', processed[margin_y:-margin_y, margin_x:-margin_x])]
            masks = []
            for source, region in regions:
                threshold = otsu_threshold(region)
                masks.append((source, threshold, np.where(processed <= threshold, 255, 0).astype(np.uint8)))
        for source, threshold, raw_mask in masks:
            mask = remove_plate_frame(raw_mask)
            _, boxes = segments_from_mask(mask, config)
            score = mask_geometry_score(mask, boxes)
            hypotheses.append({'mask': mask, 'raw_mask': raw_mask, 'inverted': inverted,
                               'normalized': normalized, 'processed': processed,
                               'source': source, 'threshold': threshold, 'score': score,
                               'character_count': len(boxes)})
    selected = max(hypotheses, key=lambda item: item['score'])
    debug.update(polarity_normalized_gray=selected['normalized'], polarity_inverted=selected['inverted'],
                 character_mask_before_cleanup=selected['raw_mask'], character_mask=selected['mask'],
                 threshold_source=selected['source'], recognition_threshold=selected['threshold'],
                 mask_hypotheses=[{key: item[key] for key in ['source', 'inverted', 'score', 'character_count']}
                                  for item in hypotheses])
    if config.clahe:
        debug['clahe'] = selected['processed']
    return selected['mask'], debug


def segment_characters(plate, config):
    mask, _ = prepare_mask(plate, config)
    crops, boxes = segments_from_mask(mask, config)
    return crops, boxes, mask


def segments_from_mask(mask, config):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for x, y, width, height, area in stats[1:count]:
        if (config.min_character_height <= height / mask.shape[0] <= config.max_character_height
                and .08 <= width / height <= 1.1 and area >= config.min_character_area):
            if width > mask.shape[1] * .8 or (x == 0 and y == 0 and x + width == mask.shape[1]):
                continue
            boxes.append([int(x), int(y), int(width), int(height)])
    boxes = filter_character_boxes(boxes)
    if len(boxes) >= 6:
        boxes = order_characters(boxes)
        return [mask[y:y + height, x:x + width] for x, y, width, height in boxes], boxes
    for x, y, width, height, area in stats[1:count]:
        if (config.min_character_height <= height / mask.shape[0] <= config.max_character_height
                and width / height > 1.1):
            projection = np.count_nonzero(mask[y:y + height, x:x + width], axis=0)
            occupied = projection > max(1, round(height * .12))
            boundaries = np.diff(np.pad(occupied.astype(np.int8), (1, 1)))
            starts, ends = np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)
            parts = []
            for left, right in zip(starts, ends):
                coordinates = cv2.findNonZero(mask[y:y + height, x + left:x + right])
                if coordinates is not None:
                    part_x, part_y, part_width, part_height = cv2.boundingRect(coordinates)
                    if (config.min_character_height <= part_height / mask.shape[0] <= config.max_character_height
                            and .08 <= part_width / part_height <= 1.1
                            and len(coordinates) >= config.min_character_area):
                        parts.append([int(x + left + part_x), int(y + part_y), part_width, part_height])
            if len(parts) >= 2:
                boxes.extend(parts)
                continue
    boxes = order_characters(filter_character_boxes(boxes))
    return [mask[y:y + height, x:x + width] for x, y, width, height in boxes], boxes


def recognize_plate(plate, config, classifier=None):
    validate_image(plate)
    started = perf_counter()
    corners = find_plate_corners(plate)
    corrected = rectify(plate, corners) if corners is not None else plate.copy()
    mask, debug = prepare_mask(corrected, config)
    crops, boxes = segments_from_mask(mask, config)
    predicted_characters = classifier.predict(crops) if classifier is not None and crops else []
    text = ''.join(predicted_characters) if predicted_characters else None
    visualization = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    for index, (x, y, width, height) in enumerate(boxes):
        cv2.rectangle(visualization, (x, y), (x + width, y + height), (0, 180, 0), 1)
        cv2.putText(visualization, str(index + 1), (x, max(10, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 255), 1)
    debug['character_order'] = visualization
    return {'text': text, 'predicted_characters': predicted_characters,
            'polarity_inverted': debug['polarity_inverted'],
            'status': 'model_missing' if classifier is None else ('recognized' if crops else 'no_characters'),
            'character_count': len(crops), 'character_boxes': boxes, 'rectified': corners is not None,
            'rectification_status': 'estimated_corners' if corners is not None else 'fallback_no_valid_corners',
            'plate_original': plate, 'plate': corrected, 'mask': mask, 'characters': crops, 'debug': debug,
            'elapsed_ms': (perf_counter() - started) * 1000}


def recognize(image, config, classifier=None):
    started = perf_counter()
    detection_started = perf_counter()
    candidates, debug = detect_plates(image, config)
    detection_ms = (perf_counter() - detection_started) * 1000
    predictions = []
    for candidate in candidates:
        left, top, right, bottom = candidate['bbox']
        result = recognize_plate(image[top:bottom, left:right], config, classifier)
        predictions.append({**candidate, **result, 'detection_ms': detection_ms})
    debug['timing'] = {'detection_ms': detection_ms, 'recognition_ms': sum(item['elapsed_ms'] for item in predictions)}
    return predictions, debug, (perf_counter() - started) * 1000


def serializable_prediction(prediction):
    return {key: value for key, value in prediction.items() if key not in {'plate', 'plate_original', 'mask', 'characters', 'debug'}}


def annotate(image, predictions):
    output = image.copy()
    for index, prediction in enumerate(predictions):
        left, top, right, bottom = prediction['bbox']
        cv2.rectangle(output, (left, top), (right, bottom), (0, 190, 70), 2)
        label = prediction['text'] or f'#{index + 1}'
        cv2.putText(output, label, (left, max(20, top - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 190, 70), 2)
    return output
