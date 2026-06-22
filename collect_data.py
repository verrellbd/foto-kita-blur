"""Collect labeled hand-landmark samples for training.

Usage:
    python collect_data.py

Controls (with the webcam window focused):
    p  -> record the current frame as label "peace"
    o  -> record the current frame as label "other"
    h  -> toggle continuous recording (holds the current label key's mode)
    q  -> quit and save to data.csv

Tip: collect a few hundred samples per class, varying hand angle, distance,
and lighting. Record "other" with a relaxed hand, fist, open palm, no hand
pose you don't want to trigger blur, etc.
"""

import csv
import os

import cv2

from hand_utils import (
    create_hands,
    landmarks_to_array,
    normalize_landmarks,
    draw_landmarks,
    FEATURE_DIM,
)

DATA_PATH = "data.csv"


def load_existing_counts(path):
    counts = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            for row in reader:
                if row:
                    counts[row[-1]] = counts.get(row[-1], 0) + 1
    return counts


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    hands = create_hands(static=False, max_hands=1)

    # Open CSV in append mode; write header only if the file is new.
    new_file = not os.path.exists(DATA_PATH)
    f = open(DATA_PATH, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        header = [f"f{i}" for i in range(FEATURE_DIM)] + ["label"]
        writer.writerow(header)

    counts = load_existing_counts(DATA_PATH)
    print("Starting counts:", counts)
    print("Keys: [p]=peace  [o]=other  [q]=quit & save")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror for natural interaction
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        feature = None
        if results.multi_hand_landmarks:
            hl = results.multi_hand_landmarks[0]
            draw_landmarks(frame, hl)
            feature = normalize_landmarks(landmarks_to_array(hl))

        # HUD
        y = 30
        for label, c in counts.items():
            cv2.putText(frame, f"{label}: {c}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y += 30
        status = "HAND DETECTED" if feature is not None else "no hand"
        cv2.putText(frame, status, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)

        cv2.imshow("Collect data - [p]eace [o]ther [q]uit", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key in (ord("p"), ord("o")) and feature is not None:
            label = "peace" if key == ord("p") else "other"
            writer.writerow(list(feature) + [label])
            counts[label] = counts.get(label, 0) + 1

    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Saved to", DATA_PATH, "final counts:", counts)


if __name__ == "__main__":
    main()
