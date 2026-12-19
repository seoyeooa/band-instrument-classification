# scripts/p4_predict.py
# Demo: predict the instrument for ONE keypoint file and (optionally) play it in 3D with viser.
#
# Run (from the AI_ML_Python_Final folder):
#   python final_project/scripts/p4_predict.py                                   # default: demo video G8, final 1D CNN
#   python final_project/scripts/p4_predict.py --input final_project/data/test_keypoints/Drum/D1.npz
#   python final_project/scripts/p4_predict.py --model best_mlp.pth               # baseline MLP instead
#   python final_project/scripts/p4_predict.py --no-view                          # print only, no 3D viewer
# With the viewer on, open the address viser prints (http://localhost:...) in a browser. Stop with Ctrl + C.

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import build_model


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv[:-1] else default


MODEL_NAME = arg("--model", "best_cnn.pth")
INPUT_PATH = Path(arg("--input", str(ROOT / "data" / "demo_keypoints" / "Guitar" / "G8.npz")))
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
VIEW = "--no-view" not in sys.argv

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(npz_path):
    """Load MediaPipe keypoints: (T, 33, 3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames = []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if points.shape == (33, 3):
            frames.append(points)
    return np.asarray(frames, dtype=np.float32)


def create_sequences(motion):
    """Convert (T, 33, 3) to (N, 30, 99)."""
    sequences = [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                 for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]
    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")
    return np.asarray(sequences, dtype=np.float32)


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    arch = "cnn" if "cnn" in MODEL_NAME else "mlp"
    model = build_model(arch, SEQ_LENGTH, 99, len(labels))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / MODEL_NAME, map_location="cpu", weights_only=True))
    model.eval()

    motion = load_raw_keypoints(INPUT_PATH)
    sequences = create_sequences(motion)
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(sequences)), dim=1)
    avg = probabilities.mean(dim=0)
    pred_id = int(avg.argmax())
    pred = id_to_label[pred_id]

    print(f"Model: {MODEL_NAME}")
    print(f"Input: {INPUT_PATH.name}  ({len(motion)} frames, {len(sequences)} one-second windows)")
    print("Per-window predictions:", " ".join(id_to_label[int(i)] for i in probabilities.argmax(1)))
    print("Average probabilities:")
    for i, p in enumerate(avg):
        print(f"  {id_to_label[i]:6s} {p.item():.3f}")
    print(f"\nPredicted instrument: {pred}  (confidence {avg[pred_id].item():.2f})")

    if VIEW:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted instrument", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg[pred_id].item()), disabled=True)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
