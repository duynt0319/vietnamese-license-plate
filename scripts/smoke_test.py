"""Generate software test fixtures only, never a real-world ALPR benchmark.

Run from repository root: ./.venv/Scripts/python.exe scripts/smoke_test.py
"""
import json
from pathlib import Path
import subprocess
import sys
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from src.pipeline import write_image


def run(*arguments):
    subprocess.run([sys.executable, str(ROOT / "app.py"), *map(str, arguments)], cwd=ROOT, check=True)


def main():
    directory = ROOT / "results" / "smoke"
    directory.mkdir(parents=True, exist_ok=True)
    scene = np.full((400, 800, 3), 60, np.uint8)
    cv2.rectangle(scene, (200, 160), (600, 250), (245, 245, 245), -1)
    cv2.putText(scene, "30A12345", (214, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 3)
    write_image(directory / "synthetic_scene.png", scene)
    for label in "30A1245":
        for index, thickness in enumerate([1, 2, 3, 4]):
            glyph = np.full((60, 50, 3), 255, np.uint8)
            cv2.putText(glyph, label, (5, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), thickness)
            write_image(directory / "characters" / label / f"{index}.png", glyph)
    manifest = [{"image": "synthetic_scene.png", "group_id": "software_fixture_only",
                 "plates": [{"bbox": [200, 160, 601, 251], "text": "30A12345"}]}]
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run("train", "--characters", directory / "characters", "--data-kind", "synthetic", "--output", directory / "toy.joblib")
    for method in ["baseline", "clahe", "adaptive", "proposed"]:
        run("demo", "--input", directory / "synthetic_scene.png", "--model", directory / "toy.joblib",
            "--method", method, "--output", directory / method)
        run("evaluate", "--manifest", directory / "manifest.json", "--model", directory / "toy.joblib",
            "--method", method, "--output", directory / f"{method}.json")
    run("evaluate", "--manifest", directory / "manifest.json", "--output", directory / "untrained.json")
    run("evaluate", "--manifest", directory / "manifest.json", "--model", directory / "toy.joblib",
        "--scope", "crop", "--all-methods", "--output", directory / "crop_ablation.json")
    run("benchmark-otsu", "--input", directory / "synthetic_scene.png", "--output", directory / "otsu.json")
    untrained = json.loads((directory / "untrained.json").read_text(encoding="utf-8"))
    assert untrained["summary"]["plate_exact_match"] is None
    assert untrained["summary"]["character_error_rate"] is None
    print("Software smoke test passed. Synthetic fixtures; NOT real plate recognition evidence.")


if __name__ == "__main__":
    main()
