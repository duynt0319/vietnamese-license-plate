"""Local YOLO plate detection and RapidOCR, adapted from the supplied plate-reader.

Model/code sources and licenses are recorded in README and models/pretrained.
All image processing stays local. Otsu uses our NumPy implementation.
"""
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np

from .otsu import otsu_threshold
from .pipeline import validate_image


PRETRAINED_VARIANTS = ('pretrained_raw', 'pretrained_full', 'pretrained_no_equalize',
                       'pretrained_no_closing', 'pretrained_fixed128')
MODEL_FILES = ('plate-detector.onnx', 'ocr-det.onnx', 'ocr-rec.onnx')


def model_paths(directory):
    paths = [Path(directory) / name for name in MODEL_FILES]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Thiếu model pretrained local: ' + ', '.join(missing))
    return paths


def prepare_ocr_input(plate, variant='pretrained_full'):
    if variant not in PRETRAINED_VARIANTS:
        raise ValueError(f'Unknown pretrained variant: {variant}')
    validate_image(plate)
    height, width = plate.shape[:2]
    factor = min(6, 200 / height, 900 / width)
    original = cv2.resize(plate, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC) if factor > 1 else plate.copy()
    debug = {'ocr_original': original}
    if variant == 'pretrained_raw':
        return original, None, debug
    luma = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    debug['luminance'] = luma
    enhanced = cv2.equalizeHist(luma) if variant != 'pretrained_no_equalize' else luma
    if variant != 'pretrained_no_equalize':
        debug['equalized'] = enhanced
    threshold = 128 if variant == 'pretrained_fixed128' else otsu_threshold(enhanced)
    binary = np.where(enhanced > threshold, 255, 0).astype(np.uint8)
    debug['binary'] = binary
    debug['threshold'] = threshold
    debug['threshold_algorithm'] = 'fixed_128' if variant == 'pretrained_fixed128' else 'otsu_numpy'
    foreground = cv2.bitwise_not(binary) if cv2.countNonZero(binary) > binary.size / 2 else binary
    if variant != 'pretrained_no_closing':
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        debug['closing'] = cv2.bitwise_not(foreground)
    processed = cv2.cvtColor(cv2.bitwise_not(foreground), cv2.COLOR_GRAY2BGR)
    debug['ocr_processed'] = processed
    return original, processed, debug


@dataclass
class TextReading:
    text: str | None
    raw_text: str | None
    confidence: float
    accepted: bool
    rows: list
    boxes: list


def decode_text_result(result):
    if result.boxes is None or not result.txts:
        return TextReading(None, None, 0.0, False, [], [])
    tokens = []
    for box, text, confidence in zip(result.boxes, result.txts, result.scores):
        text = re.sub(r'[^A-ZĐ0-9.\-]', '', text.upper()).strip('.-')
        if text:
            center = np.mean(box, axis=0)
            tokens.append((float(center[1]), float(center[0]), float(np.ptp(box[:, 1])), text, float(confidence)))
    if not tokens:
        return TextReading(None, None, 0.0, False, [], [])
    tolerance = max(2.0, float(np.median([item[2] for item in tokens])) * .45)
    lines = []
    for token in sorted(tokens):
        if not lines or token[0] - lines[-1][0][0] > tolerance:
            lines.append([])
        lines[-1].append(token)
    rows = [''.join(item[3] for item in sorted(line, key=lambda item: item[1])) for line in lines]
    raw = '-'.join(rows)
    text = re.sub(r'[^A-ZĐ0-9]', '', raw)
    confidence = min(item[4] for item in tokens)
    patterns = (r'[0-9]{2}[A-ZĐ]{1,3}[0-9]{4,6}', r'[A-Z]{2}[0-9]{4,6}',
                r'[0-9]{5}(?:NG|QT|CV|NN)[0-9]{2,3}')
    accepted = confidence >= .78 and len(rows) <= 2 and any(re.fullmatch(pattern, text) for pattern in patterns)
    # Always retain the prediction for metrics, even if confidence/format is low.
    return TextReading(text or None, raw, confidence, accepted, rows, np.asarray(result.boxes).tolist())


class PretrainedReader:
    def __init__(self, directory):
        import onnxruntime as ort
        from rapidocr import RapidOCR
        detector, text_detector, recognizer = model_paths(directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.detector = ort.InferenceSession(str(detector), sess_options=options, providers=['CPUExecutionProvider'])
        self.ocr = RapidOCR(params={'Global.use_cls': False, 'Global.text_score': .3,
                                    'EngineConfig.onnxruntime.intra_op_num_threads': 2,
                                    'EngineConfig.onnxruntime.inter_op_num_threads': 1,
                                    'Det.model_path': str(text_detector.resolve()),
                                    'Rec.model_path': str(recognizer.resolve())})

    def detect(self, image, threshold=.35):
        validate_image(image)
        height, width = image.shape[:2]
        factor = 640 / max(height, width)
        scaled_width, scaled_height = max(1, round(width * factor)), max(1, round(height * factor))
        left, top = (640 - scaled_width) // 2, (640 - scaled_height) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top:top + scaled_height, left:left + scaled_width] = cv2.resize(image, (scaled_width, scaled_height))
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        output = self.detector.run(None, {'images': tensor})[0]
        predictions = []
        for _, x1, y1, x2, y2, _, confidence in output:
            if confidence < threshold:
                continue
            box = [max(0, int((x1 - left) * width / scaled_width)),
                   max(0, int((y1 - top) * height / scaled_height)),
                   min(width, int(np.ceil((x2 - left) * width / scaled_width))),
                   min(height, int(np.ceil((y2 - top) * height / scaled_height)))]
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                predictions.append({'bbox': box, 'detection_confidence': float(confidence)})
        return sorted(predictions, key=lambda item: item['detection_confidence'], reverse=True), canvas

    def read(self, image):
        return decode_text_result(self.ocr(image, use_cls=False))

    def read_variant(self, plate, variant='pretrained_full', raw_reading=None):
        started = perf_counter()
        original, processed, debug = prepare_ocr_input(plate, variant)
        raw = raw_reading if raw_reading is not None else self.read(original)
        selected, used = raw, False
        if processed is not None:
            enhanced = self.read(processed)
            used = ((not raw.accepted and enhanced.accepted)
                    or (raw.text == enhanced.text and enhanced.confidence > raw.confidence))
            selected = enhanced if used else raw
            debug['enhanced_prediction'] = enhanced.text
        debug['raw_prediction'] = raw.text
        debug['selected_input'] = processed if used else original
        overlay = debug['selected_input'].copy()
        for box in selected.boxes:
            cv2.polylines(overlay, [np.asarray(box, np.int32)], True, (0, 190, 70), 1)
        debug['ocr_lines'] = overlay
        return {'backend': 'pretrained', 'text': selected.text, 'raw_text': selected.raw_text,
                'confidence': selected.confidence, 'accepted': selected.accepted,
                'status': 'recognized' if selected.text else 'no_text',
                'rows': selected.rows, 'text_boxes': selected.boxes,
                'used_preprocessing': used, 'plate_original': plate, 'plate': original,
                'character_count': len(selected.text or ''), 'characters': [],
                'debug': debug, 'elapsed_ms': (perf_counter() - started) * 1000}

    def recognize(self, image, variant='pretrained_full', crop_input=False):
        started = perf_counter()
        if crop_input:
            candidates, detector_input = [{'bbox': [0, 0, image.shape[1], image.shape[0]]}], None
            detection_ms = 0.0
        else:
            candidates, detector_input = self.detect(image)
            detection_ms = (perf_counter() - started) * 1000
        predictions = []
        for index, candidate in enumerate(candidates):
            left, top, right, bottom = candidate['bbox']
            result = self.read_variant(image[top:bottom, left:right], variant)
            predictions.append({**candidate, **result, 'candidate_id': index})
        debug = {'timing': {'detection_ms': detection_ms,
                            'recognition_ms': sum(item['elapsed_ms'] for item in predictions)}}
        if detector_input is not None:
            debug['detector_input'] = detector_input
        return predictions, debug, (perf_counter() - started) * 1000
