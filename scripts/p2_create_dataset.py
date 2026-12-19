
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"      # train videos: raw_keypoints/<Class>/*.npz
TEST_DIR = ROOT / "data" / "test_keypoints"      # test videos:  test_keypoints/<Class>/*.npz
OUTPUT_DIR = ROOT / "data" / "dataset"

# --feature upper : experiment 1. keep only upper-body joints (shoulders, elbows, wrists, hands),
#                   move the shoulder center to (0,0,0) and divide by shoulder width every frame,
#                   so body size / camera distance / standing vs sitting matter less.
import sys
FEATURE = "all"
if "--feature" in sys.argv[:-1]:
    FEATURE = sys.argv[sys.argv.index("--feature") + 1]
UPPER = list(range(11, 23))   # 11,12 shoulders / 13,14 elbows / 15,16 wrists / 17-22 hand points
if FEATURE == "upper":
    OUTPUT_DIR = ROOT / "data" / "dataset_upper"
# --feature rot : experiment 3. keep all 33 joints, but rotate each video around the vertical (y) axis
#                 so the shoulder line faces the same way (left shoulder -> right shoulder = +x).
#                 Removes the camera angle (front / side / diagonal) from the coordinates.
if FEATURE == "rot":
    OUTPUT_DIR = ROOT / "data" / "dataset_rot"

SEQ_LENGTH = 30      # 30 frames at 30 fps = 1 second
STRIDE = 15
VAL_RATIO = 0.2      # part of the TRAIN videos kept aside for choosing the best epoch
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3). Frames with no person were never saved."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values.astype(np.float32)  # (33,3)
        if pts.shape == (33, 3):
            pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def upper_normalize(motion):
    """(T,33,3) -> (T,12,3): upper-body joints, shoulder-centered, shoulder-width scaled."""
    center = (motion[:, 11] + motion[:, 12]) / 2
    width = np.linalg.norm(motion[:, 11] - motion[:, 12], axis=1, keepdims=True)
    width = np.maximum(width, 1e-3)
    return (motion[:, UPPER] - center[:, None]) / width[:, None]


def rotate_to_front(motion):
    """(T,33,3) -> (T,33,3). One rotation per video around the y axis, from the average shoulder line."""
    sh = (motion[:, 12] - motion[:, 11]).mean(0)      # left(11) -> right(12) shoulder, averaged over the video
    angle = np.arctan2(sh[2], sh[0])                    # angle of that line in the x-z (floor) plane
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=motion.dtype)   # rotates the line onto +x
    return motion @ R.T


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: list of (SEQ_LENGTH, 99)   (or (SEQ_LENGTH, 36) with --feature upper)
    """
    if len(motion) == 0:
        return []
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")
    if FEATURE == "upper":
        motion = upper_normalize(motion)
    elif FEATURE == "rot":
        motion = rotate_to_front(motion)
    dim = motion.shape[1] * 3

    sequences = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, dim))
    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def collect(paths, label, X, y, vids):
    for path in paths:
        motion = load_raw_keypoints(path)
        sequences = create_sequences(motion)
        if not sequences:
            print(f"  Skipped (too short): {path.name}")
            continue
        X.extend(sequences)
        y.extend([label] * len(sequences))
        vids.extend([path.stem] * len(sequences))


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {class_dir.name: i for i, class_dir in enumerate(class_dirs)}

    splits = {s: ([], [], []) for s in ["train", "val", "test"]}

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted(class_dir.glob("*.npz"))
        train_paths, val_paths = split_video_paths(paths, rng)
        test_paths = sorted((TEST_DIR / class_dir.name).glob("*.npz"))

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {[p.stem for p in train_paths]}")
        print(f"  Val videos:   {[p.stem for p in val_paths]}")
        print(f"  Test videos:  {[p.stem for p in test_paths]}")

        for split, selected in [("train", train_paths), ("val", val_paths), ("test", test_paths)]:
            collect(selected, label, *splits[split])

    for split, (X, y, vids) in splits.items():
        if not X:
            raise RuntimeError(f"No {split} sequences were created.")
        np.save(OUTPUT_DIR / f"X_{split}.npy", np.asarray(X, dtype=np.float32))
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(y, dtype=np.int64))
        np.save(OUTPUT_DIR / f"vid_{split}.npy", np.asarray(vids))

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    for split, (X, y, vids) in splits.items():
        counts = np.bincount(np.asarray(y), minlength=len(labels))
        print(f"{split:5s}: {len(X)} windows from {len(set(vids))} videos | per class {dict(zip(labels, counts.tolist()))}")
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
