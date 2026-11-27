"""Metrics with unmatched ground-truth plates counted as recognition failures."""
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from .pipeline import box_iou


def normalize(text):
    return re.sub(r"[\s.\-/]", "", text.upper())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, actual in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def aligned_characters(reference, hypothesis):
    """Levenshtein alignment; ties prefer diagonal, deletion, then insertion.

    Character accuracy is matched reference characters / reference length.
    Insertions are penalized separately by CER, which may exceed 1.
    """
    distance = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for row in range(len(reference) + 1):
        distance[row][0] = row
    for column in range(len(hypothesis) + 1):
        distance[0][column] = column
    for row in range(1, len(reference) + 1):
        for column in range(1, len(hypothesis) + 1):
            distance[row][column] = min(distance[row - 1][column] + 1,
                                        distance[row][column - 1] + 1,
                                        distance[row - 1][column - 1] + (reference[row - 1] != hypothesis[column - 1]))
    counts = dict(character_matches=0, substitutions=0, deletions=0, insertions=0)
    row, column = len(reference), len(hypothesis)
    while row or column:
        if row and column and distance[row][column] == distance[row - 1][column - 1] + (reference[row - 1] != hypothesis[column - 1]):
            key = 'character_matches' if reference[row - 1] == hypothesis[column - 1] else 'substitutions'
            counts[key] += 1
            row, column = row - 1, column - 1
        elif row and distance[row][column] == distance[row - 1][column] + 1:
            counts['deletions'] += 1
            row -= 1
        else:
            counts['insertions'] += 1
            column -= 1
    return counts


def score_image(truth, predictions, iou_threshold=0.5, recognition_available=True):
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    matches = {}
    overlaps = np.zeros((len(truth), len(predictions)))
    if truth and predictions:
        overlaps = np.array([[box_iou(item["bbox"], pred["bbox"]) for pred in predictions] for item in truth])
        valid = overlaps >= iou_threshold
        # Prioritize maximum number of valid matches, then IoU; text is never used.
        utility = valid * (min(len(truth), len(predictions)) + 1) + overlaps * valid
        rows, columns = linear_sum_assignment(-utility)
        matches = {int(row): int(column) for row, column in zip(rows, columns) if valid[row, column]}
    exact, edits, characters = 0, 0, 0
    alignment = dict(character_matches=0, substitutions=0, deletions=0, insertions=0)
    for index, item in enumerate(truth):
        expected = normalize(item["text"])
        if not expected:
            raise ValueError("Ground truth plate text cannot be empty")
        predicted = normalize(predictions[matches[index]].get("text") or "") if index in matches else ""
        exact += int(predicted == expected)
        edits += edit_distance(expected, predicted)
        characters += len(expected)
        for key, value in aligned_characters(expected, predicted).items():
            alignment[key] += value
    return {"ground_truth": len(truth), "predictions": len(predictions), "matched": len(matches),
            "exact": exact, "edits": edits, "characters": characters,
            "iou_sum": sum(float(overlaps[row, column]) for row, column in matches.items()),
            "best_gt_iou_sum": float(overlaps.max(axis=1).sum()) if predictions and truth else 0.0,
            "recognition_available": recognition_available, **alignment}


def summarize(rows, recognition_available):
    if not rows:
        raise ValueError("Evaluation requires at least one image")
    totals = {key: sum(row[key] for row in rows) for key in ["ground_truth", "predictions", "matched", "exact", "edits", "characters"]}
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    return {**totals, "localization_recall": ratio(totals["matched"], totals["ground_truth"]),
            "character_accuracy": ratio(sum(row.get('character_matches', 0) for row in rows), totals['characters']) if recognition_available else None,
            **{key: sum(row.get(key, 0) for row in rows) if recognition_available else None
               for key in ['character_matches', 'substitutions', 'deletions', 'insertions']},
            "localization_precision": ratio(totals["matched"], totals["predictions"]),
            "false_positives": totals["predictions"] - totals["matched"],
            "false_negatives": totals["ground_truth"] - totals["matched"],
            "mean_matched_iou": ratio(sum(row.get("iou_sum", 0) for row in rows), totals["matched"]),
            "mean_best_gt_iou": ratio(sum(row.get("best_gt_iou_sum", 0) for row in rows), totals["ground_truth"]),
            "plate_exact_match": ratio(totals["exact"], totals["ground_truth"]) if recognition_available else None,
            "character_error_rate": ratio(totals["edits"], totals["characters"]) if recognition_available else None,
            "mean_ms": float(np.mean([row["elapsed_ms"] for row in rows])),
            "median_ms": float(np.median([row["elapsed_ms"] for row in rows])),
            "p95_ms": float(np.percentile([row["elapsed_ms"] for row in rows], 95))}
