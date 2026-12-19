# scripts/make_demo.py
# Builds the demo video (MP4) for the report: the final model's prediction is drawn on top of
# self-filmed test clips that were never used for training.
#   - the prediction is updated every 0.5 s (one 1-second window, stride 15 frames at 30 fps)
#   - green = correct, red = wrong (the true label is always shown), bars = probability of each class
#   - per the final guide, no model explanation in the video: only the class names at the start
#
# Run (from the repo folder; needs the original videos, which are not in the repo):
#   python scripts/make_demo.py --imr <video folder> --out demo.mp4
# Default clips: one per class (see CLIPS below). Needs ffmpeg on the PATH.

from pathlib import Path
import sys
import json
import subprocess
import tempfile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import build_model
from p2_create_dataset import load_raw_keypoints, SEQ_LENGTH, STRIDE


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv[:-1] else default


IMR = Path(arg("--imr", str(Path.home() / "Downloads" / "IMR")))
OUT = Path(arg("--out", "demo.mp4"))
MODEL = arg("--model", "best_cnn.pth")
W, H, FPS = 540, 960, 30
SECONDS = 25            # seconds shown per clip
START = 3               # skip the first seconds of each clip
# (class, clip name, short description used in the report)
CLIPS = [
    ("Bass", "B_S3_sit", "bass, sitting"),
    ("Guitar", "G_S3_sit", "guitar, sitting"),
    ("Drum", "D_S1_front", "drums, front view"),
    ("Key", "K_S1_front_stand", "keyboard, front, standing"),
]
GREEN, RED, WHITE, GREY = (80, 200, 90), (60, 60, 230), (255, 255, 255), (170, 170, 170)


def window_probs(npz, model):
    m = load_raw_keypoints(npz)
    X = np.asarray([m[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                    for s in range(0, len(m) - SEQ_LENGTH + 1, STRIDE)], dtype=np.float32)
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), 1).numpy()


def put(img, text, org, scale, color, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def overlay(frame, true, names, probs, desc):
    pred = int(probs.argmax())
    ok = names[pred] == true
    col = GREEN if ok else RED
    top = frame.copy()
    cv2.rectangle(top, (0, 0), (W, 215), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(top, 0.65, frame, 0.35, 0)
    put(frame, f"TRUE  {true}", (20, 42), 0.85, WHITE)
    put(frame, f"PRED  {names[pred]}  {probs[pred]:.2f}", (20, 88), 1.05, col, 3)
    put(frame, "correct" if ok else "wrong", (W - 135, 88), 0.75, col)
    for i, n in enumerate(names):
        y = 118 + i * 23
        put(frame, n, (20, y + 14), 0.5, WHITE, 1)
        cv2.rectangle(frame, (95, y), (95 + 400, y + 16), (70, 70, 70), -1)
        cv2.rectangle(frame, (95, y), (95 + int(400 * probs[i]), y + 16), col if i == pred else GREY, -1)


def title_card(path, lines, seconds=3):
    img = np.zeros((H, W, 3), np.uint8)
    for i, (t, s, c) in enumerate(lines):
        size = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 2)[0]
        put(img, t, ((W - size[0]) // 2, 380 + i * 55), s, c)
    cv2.imwrite(str(path) + ".png", img)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(path) + ".png", "-f", "lavfi",
                    "-i", "anullsrc=r=48000:cl=stereo", "-t", str(seconds), "-r", str(FPS),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(path)], check=True)


def main():
    with open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = build_model("cnn" if "cnn" in MODEL else "mlp", SEQ_LENGTH, 99, len(names))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / MODEL, map_location="cpu", weights_only=True))
    model.eval()

    tmp = Path(tempfile.mkdtemp())
    parts = [tmp / "intro.mp4"]
    title_card(parts[0], [("Classes", 1.2, WHITE),
                          ("Guitar / Bass / Drum / Key", 0.9, GREY)])
    for cls, clip, desc in CLIPS:
        video = IMR / cls / "selftest" / f"{clip}.mov"
        probs = window_probs(ROOT / "data" / "selftest_keypoints" / cls / f"{clip}.npz", model)
        small = tmp / f"{clip}_src.mp4"
        # decode at 30 fps (same timeline as p1_instruments.py), rotate upright, resize
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(START), "-t", str(SECONDS), "-i", str(video),
                        "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease,"
                               f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(small)], check=True)
        cap = cv2.VideoCapture(str(small))
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-ss", str(START), "-t", str(SECONDS),
                                "-i", str(video), "-map", "0:v", "-map", "1:a:0?", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac",
                                "-ar", "48000", "-ac", "2", "-shortest", str(tmp / f"{clip}.mp4")],
                               stdin=subprocess.PIPE)
        f = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = START * FPS + f                                   # frame index in the 30 fps timeline
            k = min(max((t - SEQ_LENGTH // 2) // STRIDE, 0), len(probs) - 1)   # window centred near this frame
            overlay(frame, cls, names, probs[k], desc)
            enc.stdin.write(frame.tobytes())
            f += 1
        enc.stdin.close(); enc.wait(); cap.release()
        parts.append(tmp / f"{clip}.mp4")
        print(f"{clip}: {f} frames")

    (tmp / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"),
                    "-c", "copy", str(OUT)], check=True)
    print("demo ->", OUT)


if __name__ == "__main__":
    main()
