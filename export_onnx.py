"""Export the trained sklearn pipeline to ONNX for in-browser inference.

The web app runs the model client-side with onnxruntime-web, so we convert
the StandardScaler + SVC pipeline (model.joblib) into model.onnx and copy it
into the web/ folder. We also print the class order so the JS knows which
output index is "peace".

Usage:
    python export_onnx.py
"""

import os
import shutil

import joblib
import numpy as np
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

from hand_utils import FEATURE_DIM

MODEL_PATH = "model.joblib"
ONNX_PATH = "model.onnx"
WEB_DIR = "web"


def main():
    clf = joblib.load(MODEL_PATH)
    print("Classes:", clf.classes_)

    initial_type = [("input", FloatTensorType([None, FEATURE_DIM]))]
    # zipmap=False -> probabilities come out as a plain float tensor, which is
    # much easier to read from onnxruntime-web than a list of maps.
    onx = to_onnx(
        clf,
        initial_types=initial_type,
        options={id(clf): {"zipmap": False}},
        target_opset=12,
    )
    with open(ONNX_PATH, "wb") as f:
        f.write(onx.SerializeToString())
    print("Wrote", ONNX_PATH)

    # Sanity check: ONNX probs should match sklearn probs.
    sess = ort.InferenceSession(ONNX_PATH)
    rng = np.random.RandomState(0)
    x = rng.randn(3, FEATURE_DIM).astype(np.float32)
    outs = sess.run(None, {"input": x})
    onnx_probs = outs[1]  # [label, probabilities]
    skl_probs = clf.predict_proba(x)
    print("Output names:", [o.name for o in sess.get_outputs()])
    print("Max prob diff vs sklearn:", float(np.abs(onnx_probs - skl_probs).max()))
    peace_idx = list(clf.classes_).index("peace")
    print("peace is output column index:", peace_idx)

    os.makedirs(WEB_DIR, exist_ok=True)
    shutil.copy(ONNX_PATH, os.path.join(WEB_DIR, ONNX_PATH))
    print("Copied model.onnx into", WEB_DIR + "/")


if __name__ == "__main__":
    main()
