# scripts/p6_selftest.py
# Added after the exam: evaluate the trained models on the clips I filmed myself
# in the band club room (data/selftest_keypoints/<Class>/*.npz). These clips were never used for training,
# and the filming conditions (angle, standing / sitting) are in each file name.
#
# Run (from the repo folder):
#   python scripts/p6_selftest.py
# All four experiments (seed 42, 1, 2) are evaluated with their own input feature.
# Output: results/selftest_summary.txt, results/selftest_predictions.csv,
#         results/confusion_matrix_selftest_<model>.png (seed 42)

from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import build_model
import p2_create_dataset as p2
from p2_create_dataset import load_raw_keypoints, SEQ_LENGTH, STRIDE
from p5_evaluate import confusion, report, plot_cm

DATA_DIR = ROOT / "data" / "selftest_keypoints"
RESULTS = ROOT / "results"
# (experiment name, input feature, checkpoint prefix) - same inputs as in p2_create_dataset.py
EXPERIMENTS = [
    ("0 baseline MLP", "all", "best_mlp"),
    ("1 upper body + normalize (MLP)", "upper", "best_mlp_upper"),
    ("2 1D CNN (final)", "all", "best_cnn"),
    ("3 camera angle alignment (CNN)", "rot", "best_cnn_rot"),
]
SEEDS = ["", "_seed1", "_seed2"]   # seed 42, 1, 2


def windows(motion, feature):
    if feature == "upper":
        motion = p2.upper_normalize(motion)
    elif feature == "rot":
        motion = p2.rotate_to_front(motion)
    dim = motion.shape[1] * 3
    return np.asarray([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, dim)
                       for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)], dtype=np.float32)


def main():
    with open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    paths = [(p, labels[cls]) for cls in names for p in sorted((DATA_DIR / cls).glob("*.npz"))]
    raw = {p.stem: load_raw_keypoints(p) for p, _ in paths}

    rows, heads, details = [], [], []
    for exp, feature, prefix in EXPERIMENTS:
        clips = [(p.stem, t, windows(raw[p.stem], feature)) for p, t in paths]
        X = np.concatenate([w for _, _, w in clips])
        y = np.concatenate([[t] * len(w) for _, t, w in clips])
        accs, clip_accs = [], []
        for sfx in SEEDS:
            m = f"{prefix}{sfx}.pth"
            arch = "cnn" if "cnn" in prefix else "mlp"
            model = build_model(arch, SEQ_LENGTH, X.shape[2], len(labels))
            model.load_state_dict(torch.load(ROOT / "checkpoints" / m, map_location="cpu", weights_only=True))
            model.eval()
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
            cm = confusion(y, probs.argmax(1), len(names))
            accs.append(np.trace(cm) / cm.sum())
            i, ok = 0, 0
            for name, t, w in clips:
                p = probs[i:i + len(w)].mean(0)
                i += len(w)
                ok += int(p.argmax()) == t
                rows.append([m, name, names[t], names[int(p.argmax())], f"{p.max():.2f}"] + [f"{v:.2f}" for v in p])
            clip_accs.append(ok)
            if sfx == "":
                plot_cm(cm, names, f"Self-filmed, {prefix} (acc {accs[-1]:.2f})",
                        RESULTS / f"confusion_matrix_selftest_{prefix}.png")
                details.append(f"\n{m}  (seed 42)\n{report(cm, names)}\n{cm}")
        head = (f"{exp:32s} window acc {np.mean(accs):.3f} ± {np.std(accs, ddof=1):.3f} "
                f"({', '.join(f'{a:.3f}' for a in accs)})  clips correct {'/'.join(map(str, clip_accs))} of {len(clips)}")
        print(head)
        heads.append(head)

    print(f"self-filmed clips: {len(paths)}, one-second windows per experiment: {len(X)}")
    with open(RESULTS / "selftest_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "clip", "true", "pred", "confidence"] + [f"p_{n}" for n in names])
        w.writerows(rows)
    with open(RESULTS / "selftest_summary.txt", "w") as f:
        f.write("\n".join(heads + details) + "\n")


if __name__ == "__main__":
    main()
