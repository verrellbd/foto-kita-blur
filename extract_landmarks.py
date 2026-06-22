"""Extract MediaPipe hand landmarks from the HaGRID dataset into data.csv.

HaGRID gives real RGB photos plus JSON annotations with a normalized hand
bounding box [x, y, w, h] and a gesture label. For each image we crop to the
labeled hand (with padding), run MediaPipe, normalize the landmarks, and write
one row per detected hand.

Positive class ("peace") = the `peace` and `peace_inverted` gestures.
Negative class ("other") = a balanced sample of the remaining gestures.

Usage:
    python extract_landmarks.py            # uses default kagglehub cache path
    python extract_landmarks.py --root /path/to/hagrid-sample-30k-384p
"""

import argparse
import csv
import glob
import json
import os
import random

import cv2

from hand_utils import (
    create_hands,
    landmarks_to_array,
    normalize_landmarks,
    FEATURE_DIM,
)

DEFAULT_ROOT = os.path.expanduser(
    "~/.cache/kagglehub/datasets/innominate817/hagrid-sample-30k-384p/"
    "versions/5/hagrid-sample-30k-384p"
)
DATA_PATH = "data.csv"

POSITIVE_GESTURES = ["peace", "peace_inverted"]
# Negatives are every other class; we sample to keep the dataset balanced.
PAD = 0.25  # fraction of bbox size to pad the crop on each side


def crop_to_bbox(img, bbox, pad=PAD):
    """Crop img (BGR) to a normalized [x, y, w, h] bbox with padding."""
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    x0 = int((x - pad * bw) * w)
    y0 = int((y - pad * bh) * h)
    x1 = int((x + bw + pad * bw) * w)
    y1 = int((y + bh + pad * bh) * h)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return img[y0:y1, x0:x1]


def iter_class_images(root, gesture):
    """Yield (image_path, bbox) for a gesture using its JSON annotations."""
    ann_path = os.path.join(root, "ann_train_val", f"{gesture}.json")
    img_dir = os.path.join(root, "hagrid_30k", f"train_val_{gesture}")
    if not os.path.exists(ann_path):
        return
    ann = json.load(open(ann_path))
    for uid, meta in ann.items():
        labels = meta.get("labels", [])
        bboxes = meta.get("bboxes", [])
        # Pick the bbox whose label matches this gesture (the target hand).
        bbox = None
        for lab, bb in zip(labels, bboxes):
            if lab == gesture:
                bbox = bb
                break
        if bbox is None:
            continue
        img_path = os.path.join(img_dir, f"{uid}.jpg")
        if os.path.exists(img_path):
            yield img_path, bbox


def extract_for_gesture(hands, root, gesture, limit):
    """Return a list of feature vectors extracted from one gesture's images."""
    feats = []
    items = list(iter_class_images(root, gesture))
    random.shuffle(items)
    for img_path, bbox in items:
        if len(feats) >= limit:
            break
        img = cv2.imread(img_path)
        if img is None:
            continue
        crop = crop_to_bbox(img, bbox)
        if crop is None or crop.size == 0:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            continue
        feats.append(normalize_landmarks(
            landmarks_to_array(res.multi_hand_landmarks[0])))
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--pos-limit", type=int, default=1500,
                    help="max samples per positive gesture")
    ap.add_argument("--neg-total", type=int, default=3000,
                    help="total negative samples across other gestures")
    args = ap.parse_args()

    all_gestures = sorted(
        os.path.basename(p)[:-5]
        for p in glob.glob(os.path.join(args.root, "ann_train_val", "*.json"))
    )
    neg_gestures = [g for g in all_gestures if g not in POSITIVE_GESTURES]
    print("Positive:", POSITIVE_GESTURES)
    print("Negative classes:", neg_gestures)

    hands = create_hands(static=True, max_hands=1, det_conf=0.4)

    rows = []  # (feature_list, label)

    # Positives
    for g in POSITIVE_GESTURES:
        feats = extract_for_gesture(hands, args.root, g, args.pos_limit)
        print(f"  [pos] {g}: {len(feats)} samples")
        rows += [(f, "peace") for f in feats]

    # Negatives, evenly across the remaining classes
    per_neg = max(1, args.neg_total // max(1, len(neg_gestures)))
    for g in neg_gestures:
        feats = extract_for_gesture(hands, args.root, g, per_neg)
        print(f"  [neg] {g}: {len(feats)} samples")
        rows += [(f, "other") for f in feats]

    random.shuffle(rows)
    with open(DATA_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"f{i}" for i in range(FEATURE_DIM)] + ["label"])
        for feat, label in rows:
            w.writerow(list(feat) + [label])

    n_pos = sum(1 for _, l in rows if l == "peace")
    print(f"\nWrote {len(rows)} rows to {DATA_PATH} "
          f"(peace={n_pos}, other={len(rows) - n_pos})")


if __name__ == "__main__":
    main()
