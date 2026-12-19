# scripts/p1_instruments.py
# Extract MediaPipe 3D keypoints from the instrument videos.
#
# Input  (IMR folder):  <IMR>/<Class>/train/*.mov, <IMR>/<Class>/test/*.mov, <IMR>/<Class>/demo/*.mov
# Output (this project):
#   data/raw_keypoints/<Class>/<video>.npz    <- train videos
#   data/test_keypoints/<Class>/<video>.npz   <- test videos (never used for training)
#   data/demo_keypoints/<Class>/<video>.npz   <- demo videos
#   data/selftest_keypoints/<Class>/<video>.npz <- self-filmed test clips (<IMR>/<Class>/selftest/)
#   results/detection_stats.csv               <- how many frames had no person detected
#
# Every video is resampled to 30 fps first (some clips are 30 fps, some 60 fps),
# so a 30-frame window always means about 1 second of playing.
#
# Run (from the AI_ML_Python_Final folder):
#   python final_project/scripts/p1_instruments.py
#   python final_project/scripts/p1_instruments.py --imr /path/to/IMR   (if the videos are somewhere else)

import os
import sys
import glob
import time
import csv
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMR_DIR = os.path.expanduser("~/Downloads/IMR")
if "--imr" in sys.argv[:-1]:
    IMR_DIR = sys.argv[sys.argv.index("--imr") + 1]

OUT_DIRS = {
    "train": os.path.join(ROOT, "data", "raw_keypoints"),
    "test": os.path.join(ROOT, "data", "test_keypoints"),
    "demo": os.path.join(ROOT, "data", "demo_keypoints"),
    # added after the exam: clips I filmed myself in the band club room (never used for training)
    "selftest": os.path.join(ROOT, "data", "selftest_keypoints"),
}
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASSES = ["Bass", "Drum", "Guitar", "Key"]
TARGET_FPS = 30
MAX_SIDE = 1280
MODEL_COMPLEXITY = 1   # 1 = "full" pose model (bundled with mediapipe). 2 = "heavy" (needs a download).

mp_pose = mp.solutions.pose


def extract_3d_keypoints(video_path, out_path):
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=MODEL_COMPLEXITY,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS

    pose_rows = []
    src_idx, out_idx, missed = 0, 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # keep a frame only when it moves us to the next 30 fps time step
        if int(src_idx * TARGET_FPS / src_fps) < out_idx:
            src_idx += 1
            continue
        src_idx += 1

        h, w = frame.shape[:2]
        scale = MAX_SIDE / max(h, w)
        if scale < 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": out_idx, "landmark": i,
                    "x": lm.x, "y": -lm.y, "z": lm.z,
                    "visibility": lm.visibility,
                })
        else:
            missed += 1
        out_idx += 1

    cap.release()
    pose_model.close()
    np.savez(out_path, data=pd.DataFrame(
        pose_rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]).to_numpy())
    return out_idx, missed, src_fps


def save_stat(stats_path, row):
    new_file = not os.path.exists(stats_path)
    with open(stats_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["split", "class", "video", "frames_30fps", "missed", "missed_rate"])
        w.writerow(row)


def main():
    stats_path = os.path.join(RESULTS_DIR, "detection_stats.csv")
    for split, out_root in OUT_DIRS.items():
        for cls in CLASSES:
            videos = sorted(glob.glob(os.path.join(IMR_DIR, cls, split, "*.mov"))
                            + glob.glob(os.path.join(IMR_DIR, cls, split, "*.mp4")))
            if not videos:
                continue
            out_dir = os.path.join(out_root, cls)
            os.makedirs(out_dir, exist_ok=True)
            for v in videos:
                name = os.path.splitext(os.path.basename(v))[0]
                out_path = os.path.join(out_dir, f"{name}.npz")
                if os.path.exists(out_path):
                    print(f"skip {split}/{cls}/{name} (already done)")
                    continue
                t0 = time.time()
                frames, missed, fps = extract_3d_keypoints(v, out_path)
                rate = missed / max(frames, 1)
                print(f"{split}/{cls}/{name}: {frames} frames @30fps (src {fps:.0f}fps), "
                      f"no person in {missed} ({rate:.0%}), {time.time() - t0:.0f}s")
                save_stat(stats_path, [split, cls, name, frames, missed, round(rate, 3)])
    print(f"\nDetection stats -> {stats_path}")


if __name__ == "__main__":
    main()
