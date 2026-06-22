// Client-side peace-sign blur.
// MediaPipe Hands -> 21 landmarks -> normalize (same as Python hand_utils) ->
// onnxruntime-web SVM -> peace probability -> debounce -> blur the video.

const CONF_THRESHOLD = 0.70; // min peace probability to count as the sign
const ON_FRAMES = 3;         // consecutive hits to turn blur ON
const OFF_FRAMES = 5;        // consecutive misses to turn blur OFF
const PEACE_INDEX = 1;       // output column for "peace" (classes: [other, peace])

const camEl = document.getElementById("cam");
const badgeEl = document.getElementById("badge");
const probEl = document.getElementById("prob");
const statusEl = document.getElementById("status");
const startBtn = document.getElementById("startBtn");

let session = null;     // ONNX inference session
let hands = null;       // MediaPipe Hands
let blurOn = false, hitStreak = 0, missStreak = 0;
let running = false;

// --- Landmark normalization: must match hand_utils.normalize_landmarks ---
// Translate so wrist (lm 0) is origin; scale by distance wrist->middle MCP (lm 9);
// flatten to [x0,y0,z0, x1,y1,z1, ...] (63 floats).
function normalizeLandmarks(lm) {
  const wrist = lm[0];
  const pts = lm.map((p) => [p.x - wrist.x, p.y - wrist.y, p.z - wrist.z]);
  const mid = pts[9];
  let ref = Math.hypot(mid[0], mid[1], mid[2]);
  if (ref < 1e-6) ref = 1.0;
  const out = new Float32Array(63);
  for (let i = 0; i < 21; i++) {
    out[i * 3] = pts[i][0] / ref;
    out[i * 3 + 1] = pts[i][1] / ref;
    out[i * 3 + 2] = pts[i][2] / ref;
  }
  return out;
}

async function peaceProbability(features) {
  const tensor = new ort.Tensor("float32", features, [1, 63]);
  const out = await session.run({ input: tensor });
  const probs = out.probabilities.data; // [p_other, p_peace]
  return probs[PEACE_INDEX];
}

function updateBlur(prob) {
  if (prob >= CONF_THRESHOLD) { hitStreak++; missStreak = 0; }
  else { missStreak++; hitStreak = 0; }

  if (!blurOn && hitStreak >= ON_FRAMES) blurOn = true;
  else if (blurOn && missStreak >= OFF_FRAMES) blurOn = false;

  camEl.classList.toggle("blurred", blurOn);
  badgeEl.textContent = blurOn ? "BLUR ON" : "BLUR OFF";
  badgeEl.classList.toggle("on", blurOn);
  probEl.textContent = ` peace p=${prob.toFixed(2)}`;
}

// MediaPipe calls this with detection results each processed frame.
async function onResults(results) {
  let prob = 0.0;
  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    const feats = normalizeLandmarks(results.multiHandLandmarks[0]);
    prob = await peaceProbability(feats);
  }
  updateBlur(prob);
}

async function loadModel() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/";
  session = await ort.InferenceSession.create("model.onnx");
  statusEl.textContent = "Model loaded. Click “Start camera”.";
}

function setupHands() {
  hands = new Hands({
    locateFile: (file) =>
      `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`,
  });
  hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1,
    minDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6,
  });
  hands.onResults(onResults);
}

// Pull frames from the webcam and feed them to MediaPipe one at a time.
async function frameLoop() {
  if (!running) return;
  if (camEl.readyState >= 2) {
    await hands.send({ image: camEl });
  }
  requestAnimationFrame(frameLoop);
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 }, audio: false,
    });
    camEl.srcObject = stream;
    await camEl.play();
    if (!hands) setupHands();
    running = true;
    statusEl.textContent = "Running — show a peace sign ✌️";
    startBtn.textContent = "Stop";
    frameLoop();
  } catch (err) {
    statusEl.textContent = "Camera error: " + err.message;
  }
}

function stopCamera() {
  running = false;
  const s = camEl.srcObject;
  if (s) s.getTracks().forEach((t) => t.stop());
  camEl.srcObject = null;
  camEl.classList.remove("blurred");
  badgeEl.textContent = "BLUR OFF";
  badgeEl.classList.remove("on");
  startBtn.textContent = "Start camera";
  statusEl.textContent = "Stopped.";
}

startBtn.addEventListener("click", () => {
  if (running) stopCamera(); else startCamera();
});

loadModel().catch((e) => { statusEl.textContent = "Model load failed: " + e.message; });
