"""OpenCV HOG and sklearn classifiers. Input glyphs: white foreground on black."""
import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier


def normalize_character(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 2 or not image.size:
        raise ValueError("HOG requires a nonempty uint8 foreground mask")
    coordinates = cv2.findNonZero(image)
    if coordinates is None:
        raise ValueError("Empty character foreground")
    x, y, width, height = cv2.boundingRect(coordinates)
    glyph = image[y:y + height, x:x + width]
    factor = min(24 / width, 32 / height)
    glyph = cv2.resize(glyph, (max(1, round(width * factor)), max(1, round(height * factor))))
    canvas = np.zeros((40, 32), dtype=np.uint8)
    top, left = (40 - glyph.shape[0]) // 2, (32 - glyph.shape[1]) // 2
    canvas[top:top + glyph.shape[0], left:left + glyph.shape[1]] = glyph
    return canvas


def features(image):
    canvas = normalize_character(image)
    descriptor = cv2.HOGDescriptor((32, 40), (16, 16), (8, 8), (8, 8), 9)
    return descriptor.compute(canvas).ravel()


def classification_metrics(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError('Metrics require equal nonempty truth and predictions')
    classes = sorted(set(truth) | set(predictions))
    return {'samples': len(truth), 'accuracy': float(accuracy_score(truth, predictions)),
            'macro_f1': float(f1_score(truth, predictions, average='macro', zero_division=0)),
            'class_order': classes,
            'confusion_matrix_rows_true_columns_predicted': confusion_matrix(truth, predictions, labels=classes).tolist()}


class CharacterClassifier:
    def __init__(self, method="svm"):
        if method not in {"svm", "knn"}:
            raise ValueError("method must be svm or knn")
        estimator = LinearSVC(C=1.0, random_state=42, max_iter=10000) if method == "svm" else KNeighborsClassifier(n_neighbors=3)
        self.model = make_pipeline(StandardScaler(), estimator)

    def fit(self, images, labels):
        if len(images) != len(labels) or len(set(labels)) < 2 or any(len(label) != 1 for label in labels):
            raise ValueError("Need at least two classes with single-character labels")
        estimator = self.model.steps[-1][1]
        if isinstance(estimator, KNeighborsClassifier):
            estimator.set_params(n_neighbors=min(3, len(images)))
        self.model.fit(np.stack([features(image) for image in images]), labels)
        return self

    def predict(self, images):
        return self.model.predict(np.stack([features(image) for image in images])).tolist()
