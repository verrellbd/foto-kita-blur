"""Live app: blur the camera while the peace sign is held.

Usage:
    python app.py                 # live webcam (needs a camera + display)
    python app.py --image PATH    # classify+blur a single image, save output
    python app.py --camera 1      # pick a different webcam index

Loads model.joblib, runs MediaPipe on each webcam frame, predicts the
gesture, and applies a Gaussian blur to the displayed frame whenever the
peace sign is detected with enough confidence for a few consecutive frames
(debouncing avoids flicker).

Press q to quit (live mode).
"""

import argparse
import os

import joblib
import cv2

from hand_utils import (
    create_hands,
    landmarks_to_array,
    normalize_landmarks,
    draw_landmarks,
)

MODEL_PATH = "model.joblib"
TARGET_LABEL = "peace"
CONF_THRESHOLD = 0.70   # min predicted probability to count as the sign
ON_FRAMES = 3           # consecutive hits needed to turn blur ON
OFF_FRAMES = 5          # consecutive misses needed to turn blur OFF
BLUR_KERNEL = (55, 55)  # Gaussian blur strength (odd numbers)


def apply_blur(frame):
    return cv2.GaussianBlur(frame, BLUR_KERNEL, 0)


def predict_prob(clf, hands, frame, target_idx):
    """Return (peace_probability, hand_landmarks_or_None) for a BGR frame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return 0.0, None
    hl = results.multi_hand_landmarks[0]
    feature = normalize_landmarks(landmarks_to_array(hl))
    prob = float(clf.predict_proba([feature])[0][target_idx])
    return prob, hl


def run_image(clf, hands, target_idx, path):
    """Headless demo: classify one image and write a blurred-or-not result."""
    frame = cv2.imread(path)
    if frame is None:
        raise RuntimeError(f"Could not read image: {path}")
    prob, hl = predict_prob(clf, hands, frame, target_idx)
    is_peace = prob >= CONF_THRESHOLD
    display = apply_blur(frame) if is_peace else frame.copy()
    if not is_peace and hl is not None:
        draw_landmarks(display, hl)
    color = (0, 0, 255) if is_peace else (0, 255, 0)
    cv2.putText(display, f"peace p={prob:.2f} -> {'BLUR' if is_peace else 'clear'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    out = "out_" + os.path.basename(path)
    cv2.imwrite(out, display)
    print(f"{path}: peace p={prob:.3f} -> {'BLUR' if is_peace else 'clear'}; saved {out}")


def run_live(clf, hands, target_idx, camera):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    hands = create_hands(static=False, max_hands=1)

    blur_on = False
    hit_streak = 0
    miss_streak = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        prob, hand_landmarks = predict_prob(clf, hands, frame, target_idx)

        # Debounce: update streaks and flip state at thresholds.
        if prob >= CONF_THRESHOLD:
            hit_streak += 1
            miss_streak = 0
        else:
            miss_streak += 1
            hit_streak = 0

        if not blur_on and hit_streak >= ON_FRAMES:
            blur_on = True
        elif blur_on and miss_streak >= OFF_FRAMES:
            blur_on = False

        # Build the display frame.
        display = apply_blur(frame) if blur_on else frame.copy()

        # Overlay status (drawn on top so it stays readable even when blurred).
        if not blur_on and hand_landmarks is not None:
            draw_landmarks(display, hand_landmarks)
        color = (0, 0, 255) if blur_on else (0, 255, 0)
        cv2.putText(display, f"peace p={prob:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, "BLUR ON" if blur_on else "BLUR OFF", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Peace-sign blur (q to quit)", display)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="classify+blur a single image (headless)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    args = ap.parse_args()

    clf = joblib.load(MODEL_PATH)
    target_idx = list(clf.classes_).index(TARGET_LABEL)
    hands = create_hands(static=bool(args.image), max_hands=1)

    if args.image:
        run_image(clf, hands, target_idx, args.image)
    else:
        run_live(clf, hands, target_idx, args.camera)


if __name__ == "__main__":
    main()
