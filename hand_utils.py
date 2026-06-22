"""Shared helpers for hand-landmark extraction and feature normalization.

We use MediaPipe Hands to get 21 (x, y, z) landmarks per hand. Raw pixel
coordinates depend on where the hand is and how big it appears, so we
normalize them into a translation/scale-invariant feature vector before
feeding them to the classifier.
"""

import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# 21 landmarks x 3 coords = 63 features
NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3


def create_hands(static=False, max_hands=1, det_conf=0.6, track_conf=0.6):
    """Build a MediaPipe Hands detector."""
    return mp_hands.Hands(
        static_image_mode=static,
        max_num_hands=max_hands,
        min_detection_confidence=det_conf,
        min_tracking_confidence=track_conf,
    )


def landmarks_to_array(hand_landmarks):
    """Convert a MediaPipe hand_landmarks object to a (21, 3) numpy array."""
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )
    return pts


def normalize_landmarks(pts):
    """Make landmarks invariant to position and scale.

    - Translate so the wrist (landmark 0) is at the origin.
    - Scale by the distance from wrist to the middle-finger MCP (landmark 9),
      which is a stable reference for overall hand size.
    Returns a flat (63,) feature vector.
    """
    pts = pts.copy()
    wrist = pts[0]
    pts -= wrist  # translation invariance

    ref = np.linalg.norm(pts[9])  # wrist -> middle finger base
    if ref < 1e-6:
        ref = 1.0
    pts /= ref  # scale invariance

    return pts.flatten()


def draw_landmarks(image, hand_landmarks):
    """Draw the hand skeleton onto an image (in place)."""
    mp_drawing.draw_landmarks(
        image,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )
