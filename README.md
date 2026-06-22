# foto-kita-blur

Blur the webcam feed while a **peace sign** ✌️ is held in front of the camera.

It uses [MediaPipe Hands](https://google.github.io/mediapipe/) to extract 21
hand landmarks per frame, a small **scikit-learn SVM** trained on those
landmarks to recognize the peace sign, and OpenCV to apply a Gaussian blur to
the display while the sign is detected.

## Why landmarks (and why this dataset)

Landmarks are **appearance-invariant**: the classifier sees normalized hand
geometry, not pixels, so a model trained on dataset photos transfers to a live
webcam. We train on the [HaGRID 30k sample](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p)
dataset — real RGB photos of 18 gestures, including `peace` and
`peace_inverted` — because MediaPipe can read real hands from them
(silhouette/mask datasets don't work: MediaPipe detects 0% on those).

## Pipeline

1. **`extract_landmarks.py`** — crop each HaGRID image to its labeled hand
   bbox, run MediaPipe, save normalized landmarks → `data.csv`
   (positives = `peace` + `peace_inverted`; negatives = balanced sample of the
   other 16 gestures).
2. **`train_model.py`** — train the SVM classifier → `model.joblib`
   (~99% test accuracy).
3. **`app.py`** — live webcam; blur while the peace sign is held.

`hand_utils.py` holds the shared landmark extraction + normalization logic.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Download HaGRID (once) and extract landmarks
python -c "import kagglehub; print(kagglehub.dataset_download('innominate817/hagrid-sample-30k-384p'))"
python extract_landmarks.py          # writes data.csv
#   --root PATH   point at the dataset if not in the default kagglehub cache

# 2. Train
python train_model.py                # writes model.joblib

# 3. Run
python app.py                        # live webcam; show peace sign to blur, q to quit
python app.py --image some_hand.jpg  # headless: classify + blur one image -> out_*.jpg
python app.py --camera 1             # use a different webcam index
```

### Web app (live camera in the browser)

The model also runs **entirely client-side** in the browser: MediaPipe Hands
(JS) extracts landmarks, and the SVM runs via onnxruntime-web — no frame
streaming, no Python inference at runtime.

```bash
# 1. Export the trained model to ONNX (writes web/model.onnx)
python export_onnx.py

# 2. Serve the web/ folder
python serve.py                # http://localhost:8000
```

Open **http://localhost:8000** and click *Start camera*. Show a peace sign and
the video blurs while it's held.

> Browser camera access needs a **secure context** (localhost or HTTPS). On a
> remote server, forward the port so it looks local:
> `ssh -L 8000:localhost:8000 user@server`, then open http://localhost:8000.

Web app files live in `web/` (`index.html`, `app.js`, `model.onnx`). The JS
landmark normalization in `app.js` mirrors `hand_utils.normalize_landmarks`
exactly, so browser predictions match the Python model.

### Collecting your own data

There is also `collect_data.py` to record your **own** landmark samples from a
webcam (keys: `p`=peace, `o`=other) if you want to extend or replace the
HaGRID-derived data.

## Tuning (`app.py`)

- `CONF_THRESHOLD` — confidence needed to count as the sign (raise to reduce false triggers)
- `ON_FRAMES` / `OFF_FRAMES` — debounce frames before blur turns on/off
- `BLUR_KERNEL` — blur strength (larger odd numbers = blurrier)
