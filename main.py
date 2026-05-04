#!/usr/bin/env python3
"""
SoundCV – Hand-gesture music synthesizer.
Uses OpenCV + MediaPipe Tasks for video/hand tracking, sounddevice for audio,
and Flask for browser-based UI (auto-opens at http://127.0.0.1:5000).

Browser keyboard shortcuts: S  W  +  -  Q
"""

import json
import logging
import math
import os
import queue
import subprocess
import threading
import time
import webbrowser

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
from flask import Flask, Response, render_template_string
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ──────────────────────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model() -> None:
    if not os.path.exists(MODEL_PATH):
        print("[SoundCV] Downloading hand landmark model (~8 MB)…")
        result = subprocess.run(
            ["curl", "-L", "--progress-bar", "-o", MODEL_PATH, MODEL_URL],
            check=False,
        )
        if result.returncode != 0 or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Failed to download model — check your internet connection.")
        print("[SoundCV] Model downloaded.")

# ──────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────

SAMPLE_RATE = 44100
CHANNELS    = 2
BLOCKSIZE   = 512
PORT        = 5000

SCALES = {
    "Major":     [0, 2, 4, 5, 7, 9, 11],
    "Minor":     [0, 2, 3, 5, 7, 8, 10],
    "Blues":     [0, 3, 5, 6, 7, 10],
    "Pentatonic":[0, 2, 4, 7, 9],
    "Dim":       [0, 2, 3, 5, 6, 8, 9, 11],   # octatonic / diminished
    "Aug":       [0, 3, 4, 7, 8, 11],           # hexatonic / augmented
}
WAVEFORMS   = ["sine", "triangle", "sawtooth", "square"]
ROOT_MIDI   = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "B": 71}
NOTE_NAMES  = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# ── Radial wheel definitions ──────────────────────────────────
ROOT_LABELS    = ["C", "D", "E", "F", "G", "A", "B"]
QUALITY_LABELS = ["Maj", "Min", "7th", "Sus", "Dim", "Aug"]
QUALITY_TO_SCALE = {
    "Maj": "Major",
    "Min": "Minor",
    "7th": "Blues",
    "Sus": "Pentatonic",
    "Dim": "Dim",
    "Aug": "Aug",
}
DWELL_TIME = 0.65   # seconds of hover before a segment is selected

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(0,17),(17,18),(18,19),(19,20),
]

C_WHITE = (255, 255, 255)
C_GREY  = (150, 150, 150)
C_CYAN  = (255, 220,   0)
C_GREEN = (  0, 200,  80)
C_RED   = (  0,  60, 255)

# ──────────────────────────────────────────────────────────────
# SHARED STATE  (main loop ↔ Flask threads)
# ──────────────────────────────────────────────────────────────

_latest_frame: np.ndarray | None = None  # always holds the newest processed frame
_frame_lock   = threading.Lock()         # guards _latest_frame
control_queue = queue.Queue()            # browser keystrokes → main loop
stop_event    = threading.Event()

_state_lock = threading.Lock()
shared_state: dict = {
    "note": "—", "freq": 0.0, "volume": 0.0,
    "root": "C", "quality": "Maj", "waveform": "sine",
    "octaves": 2, "hand_detected": False,
}

def update_state(**kw) -> None:
    with _state_lock:
        shared_state.update(kw)

def read_state() -> dict:
    with _state_lock:
        return dict(shared_state)

# ──────────────────────────────────────────────────────────────
# FLASK WEB SERVER
# ──────────────────────────────────────────────────────────────

logging.getLogger("werkzeug").setLevel(logging.ERROR)
flask_app = Flask(__name__)

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SoundCV</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --accent: #00e5a0;
    --accent2: #00b4d8;
    --bg: #07070f;
    --panel: rgba(255,255,255,0.03);
    --border: rgba(255,255,255,0.08);
    --text: #d0d0d0;
    --sub: #666;
  }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'SF Mono', 'Fira Code', 'Courier New', monospace;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  /* ── HEADER ── */
  header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 10px 22px;
    border-bottom: 1px solid var(--border);
    background: rgba(0,0,0,0.3);
    flex-shrink: 0;
  }
  .spacer { flex: 1; }
  #quit-btn {
    background: transparent;
    border: 1px solid rgba(255,60,60,0.4);
    color: rgba(255,100,100,0.8);
    border-radius: 6px;
    padding: 5px 14px;
    font-family: inherit;
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    cursor: pointer;
    transition: background 0.2s, color 0.2s, border-color 0.2s;
  }
  #quit-btn:hover {
    background: rgba(255,60,60,0.15);
    border-color: rgba(255,80,80,0.8);
    color: #ff6060;
  }
  #quit-btn:disabled { opacity: 0.4; cursor: default; }
  .logo {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 3px;
    color: var(--accent);
    text-shadow: 0 0 16px rgba(0,229,160,0.4);
  }
  .separator { color: var(--border); }
  #hand-dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    background: #333;
    transition: background 0.3s, box-shadow 0.3s;
    flex-shrink: 0;
  }
  #hand-dot.live {
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
  }
  #hand-label {
    font-size: 0.72rem;
    color: var(--sub);
    transition: color 0.3s;
    letter-spacing: 1px;
  }
  #hand-label.live { color: var(--accent); }

  /* ── MAIN AREA ── */
  .main {
    flex: 1;
    display: flex;
    min-height: 0;
  }

  /* ── VIDEO ── */
  .video-wrap {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 14px;
    min-width: 0;
    position: relative;
  }
  .video-wrap img {
    max-width: 100%;
    max-height: 100%;
    border-radius: 10px;
    border: 1px solid var(--border);
    box-shadow: 0 0 60px rgba(0,229,160,0.06);
    display: block;
  }
  .no-feed {
    color: var(--sub);
    font-size: 0.85rem;
    letter-spacing: 1px;
  }

  /* ── SIDEBAR ── */
  .sidebar {
    width: 210px;
    flex-shrink: 0;
    border-left: 1px solid var(--border);
    background: rgba(0,0,0,0.25);
    padding: 18px 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .card-label {
    font-size: 0.58rem;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    color: var(--sub);
    margin-bottom: 6px;
  }
  .card-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1.1;
  }
  .card-sub {
    font-size: 0.75rem;
    color: #777;
    margin-top: 3px;
  }

  .vol-track {
    height: 6px;
    background: rgba(255,255,255,0.07);
    border-radius: 3px;
    margin-top: 8px;
    overflow: hidden;
  }
  .vol-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    width: 0%;
    transition: width 0.08s linear;
  }

  /* ── KEYBOARD HINTS ── */
  .keys-title {
    font-size: 0.58rem;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    color: #3a3a4a;
    margin-bottom: 8px;
  }
  .key-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 0.75rem;
    color: #555;
  }
  kbd {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 0.7rem;
    font-family: inherit;
    color: #999;
    min-width: 22px;
    text-align: center;
  }
  .keys-section { margin-top: auto; }
</style>
</head>
<body>

<header>
  <span class="logo">SOUNDCV</span>
  <span class="separator">|</span>
  <div id="hand-dot"></div>
  <span id="hand-label">NO HAND</span>
  <div class="spacer"></div>
  <button id="quit-btn" onclick="quitApp()">■ QUIT</button>
</header>

<div class="main">
  <div class="video-wrap">
    <img id="video-img" alt="camera feed">
  </div>

  <div class="sidebar">
    <div class="card">
      <div class="card-label">Note</div>
      <div class="card-value" id="note">—</div>
      <div class="card-sub" id="freq">— Hz</div>
    </div>

    <div class="card">
      <div class="card-label">Volume</div>
      <div class="card-sub" id="vol-pct">0%</div>
      <div class="vol-track"><div class="vol-fill" id="vol-fill"></div></div>
    </div>

    <div class="card">
      <div class="card-label">Root</div>
      <div id="root" style="font-size:.95rem;color:#bbb;margin-top:4px">C</div>
    </div>

    <div class="card">
      <div class="card-label">Quality</div>
      <div id="quality" style="font-size:.95rem;color:#bbb;margin-top:4px">Maj</div>
    </div>

    <div class="card">
      <div class="card-label">Waveform</div>
      <div id="waveform" style="font-size:.95rem;color:#bbb;margin-top:4px">sine</div>
    </div>

    <div class="card">
      <div class="card-label">Octaves</div>
      <div id="octaves" style="font-size:.95rem;color:#bbb;margin-top:4px">2</div>
    </div>

    <div class="keys-section">
      <div class="keys-title">Keyboard</div>
      <div class="key-row"><kbd>R</kbd> cycle root</div>
      <div class="key-row"><kbd>S</kbd> cycle quality</div>
      <div class="key-row"><kbd>W</kbd> cycle waveform</div>
      <div class="key-row"><kbd>+</kbd> more octaves</div>
      <div class="key-row"><kbd>-</kbd> fewer octaves</div>
      <div class="key-row"><kbd>Q</kbd> quit</div>
      <div style="margin-top:8px;font-size:0.65rem;color:#333;letter-spacing:1px">or hover finger on wheel</div>
    </div>
  </div>
</div>

<script>
  // ── Video: chained snapshot polling (works in Safari + all browsers) ──
  const videoImg = document.getElementById('video-img');
  function fetchFrame() {
    const next = new Image();
    next.onload = () => { videoImg.src = next.src; fetchFrame(); };
    next.onerror = () => setTimeout(fetchFrame, 200);
    next.src = '/snapshot?t=' + Date.now();
  }
  fetchFrame();

  // ── Live stats via SSE ──
  const es = new EventSource('/stats');
  es.onmessage = ({ data }) => {
    const d = JSON.parse(data);
    document.getElementById('note').textContent    = d.note;
    document.getElementById('freq').textContent    = d.freq.toFixed(1) + ' Hz';
    document.getElementById('vol-pct').textContent = Math.round(d.volume * 100) + '%';
    document.getElementById('vol-fill').style.width = (d.volume * 100) + '%';
    document.getElementById('root').textContent    = d.root;
    document.getElementById('quality').textContent = d.quality;
    document.getElementById('waveform').textContent = d.waveform;
    document.getElementById('octaves').textContent  = d.octaves + ' oct';

    const dot   = document.getElementById('hand-dot');
    const label = document.getElementById('hand-label');
    if (d.hand_detected) {
      dot.classList.add('live');
      label.classList.add('live');
      label.textContent = 'HAND LIVE';
    } else {
      dot.classList.remove('live');
      label.classList.remove('live');
      label.textContent = 'NO HAND';
    }
  };

  // ── Keyboard → server ──
  document.addEventListener('keydown', e => {
    const map = { r:'r', s:'s', w:'w', '=':'+', '+':'+', '-':'-', q:'q' };
    const action = map[e.key.toLowerCase()];
    if (action) {
      e.preventDefault();
      if (action === 'q') { quitApp(); return; }
      fetch('/control/' + encodeURIComponent(action), { method: 'POST' });
    }
  });

  // ── Quit ──
  function quitApp() {
    const btn = document.getElementById('quit-btn');
    btn.textContent = 'stopping…';
    btn.disabled = true;
    es.close();
    fetch('/quit', { method: 'POST' }).finally(() => {
      document.body.innerHTML =
        '<div style="display:flex;align-items:center;justify-content:center;' +
        'height:100vh;background:#07070f;color:#333;font-family:monospace;' +
        'font-size:1.1rem;letter-spacing:3px">SOUNDCV STOPPED</div>';
    });
  }
</script>
</body>
</html>
"""


@flask_app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@flask_app.route("/snapshot")
def snapshot():
    """Returns the latest processed frame as a single JPEG (cache-busted by caller)."""
    with _frame_lock:
        frame = _latest_frame
    if frame is None:
        return "", 204
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return "", 500
    resp = Response(buf.tobytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return resp


@flask_app.route("/stats")
def stats():
    def generate():
        while not stop_event.is_set():
            yield f"data: {json.dumps(read_state())}\n\n"
            time.sleep(0.05)
    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@flask_app.route("/control/<action>", methods=["POST"])
def control(action: str):
    control_queue.put(action)
    if action == "q":
        stop_event.set()
    return "", 204


@flask_app.route("/quit", methods=["POST"])
def quit_app():
    stop_event.set()
    control_queue.put("q")
    return "", 204


def start_flask(port: int) -> None:
    flask_app.run(host="127.0.0.1", port=port, threaded=True, use_reloader=False)


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────

def midi_to_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def build_notes(scale_name: str, root: str = "C", octaves: int = 2) -> list[int]:
    scale     = SCALES[scale_name]
    root_midi = ROOT_MIDI[root]
    start     = root_midi - 12
    notes: set[int] = set()
    for oct_off in range(octaves + 1):
        for interval in scale:
            n = start + oct_off * 12 + interval
            if 36 <= n <= 96:
                notes.add(n)
    return sorted(notes)


def pitch_to_bgr(x_norm: float) -> tuple[int, int, int]:
    x     = max(0.0, min(1.0, x_norm))
    hue   = int((1.0 - x) * 179)          # OpenCV HSV hue: 0-179
    hsv   = np.uint8([[[hue, 230, 220]]])
    bgr   = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


# ──────────────────────────────────────────────────────────────
# AUDIO ENGINE
# ──────────────────────────────────────────────────────────────

class AudioEngine:
    def __init__(self) -> None:
        self._lock         = threading.Lock()
        # Hand 1
        self._tgt_freq1    = 261.63
        self._tgt_vol1     = 0.0
        self._phase1       = 0.0
        self._s_freq1      = 261.63
        self._s_vol1       = 0.0
        # Hand 2
        self._tgt_freq2    = 261.63
        self._tgt_vol2     = 0.0
        self._phase2       = 0.0
        self._s_freq2      = 261.63
        self._s_vol2       = 0.0
        self.waveform      = "sine"
        self._stream: sd.OutputStream | None = None
        self._sr  = SAMPLE_RATE
        self._ch  = 1

    def set_notes(self, freq1: float, vol1: float,
                  freq2: float = 0.0, vol2: float = 0.0) -> None:
        with self._lock:
            self._tgt_freq1 = float(freq1)
            self._tgt_vol1  = float(max(0.0, min(1.0, vol1)))
            self._tgt_freq2 = float(freq2)
            self._tgt_vol2  = float(max(0.0, min(1.0, vol2)))

    def start(self) -> None:
        dev  = sd.query_devices(sd.default.device["output"])
        self._ch = max(1, min(2, int(dev["max_output_channels"])))
        # Prefer 44100; fall back to 48000, then the device's own default
        for sr in (44100, 48000, int(dev["default_samplerate"])):
            try:
                self._stream = sd.OutputStream(
                    samplerate=sr, channels=self._ch,
                    dtype="float32", blocksize=BLOCKSIZE,
                    callback=self._callback,
                )
                self._stream.start()
                self._sr = sr
                print(f"[SoundCV] Audio: {sr} Hz, {self._ch} ch  ({dev['name']})")
                return
            except sd.PortAudioError:
                continue
        raise RuntimeError("Could not open any audio output stream.")

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def _callback(self, outdata, frames, *_) -> None:
        with self._lock:
            tf1, tv1 = self._tgt_freq1, self._tgt_vol1
            tf2, tv2 = self._tgt_freq2, self._tgt_vol2

        def _osc(prev_f, prev_v, tf, tv, phase):
            pf = prev_f + 0.25 * (tf - prev_f)
            pv = prev_v + 0.10 * (tv - prev_v)
            freqs  = np.linspace(prev_f, pf, frames)
            vols   = np.linspace(prev_v, pv, frames)
            phases = phase + np.cumsum(2.0 * np.pi * freqs / self._sr)
            new_phase = float(phases[-1] % (2.0 * np.pi))
            return pf, pv, phases, vols, new_phase

        self._s_freq1, self._s_vol1, ph1, v1, self._phase1 = _osc(
            self._s_freq1, self._s_vol1, tf1, tv1, self._phase1)
        self._s_freq2, self._s_vol2, ph2, v2, self._phase2 = _osc(
            self._s_freq2, self._s_vol2, tf2, tv2, self._phase2)

        def _wave(phases):
            wf = self.waveform
            if wf == "sine":
                return np.sin(phases)
            elif wf == "triangle":
                return 1.0 - 2.0 * np.abs(phases % (2*np.pi) / np.pi - 1.0)
            elif wf == "sawtooth":
                return phases % (2*np.pi) / np.pi - 1.0
            else:
                return np.where(np.sin(phases) >= 0, 1.0, -1.0)

        # Mix both oscillators at 0.16 each (total headroom same as single at 0.28)
        samples = (_wave(ph1)*v1*0.16 + _wave(ph2)*v2*0.16).astype(np.float32)
        outdata[:, 0] = samples
        if self._ch > 1:
            outdata[:, 1] = samples


# ──────────────────────────────────────────────────────────────
# HAND TRACKER
# ──────────────────────────────────────────────────────────────

class HandTracker:
    def __init__(self) -> None:
        ensure_model()
        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        opts = vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.70,
            min_hand_presence_confidence=0.60,
            min_tracking_confidence=0.50,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int):
        rgb      = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self._landmarker.detect_for_video(mp_image, timestamp_ms)

    def parse(self, result) -> list[tuple]:
        """Return list (0–2 items) of (palm_x, palm_y, pinch_norm, landmarks)."""
        hands = []
        for lm in (result.hand_landmarks or []):
            idxs       = [0, 5, 9, 13, 17]
            palm_x     = float(np.mean([lm[i].x for i in idxs]))
            palm_y     = float(np.mean([lm[i].y for i in idxs]))
            pinch_dist = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
            pinch_norm = max(0.0, min(1.0, (pinch_dist - 0.02) / 0.12))
            hands.append((max(0.,min(1.,palm_x)), max(0.,min(1.,1.-palm_y)),
                          pinch_norm, lm))
        return hands


# ──────────────────────────────────────────────────────────────
# DRAWING
# ──────────────────────────────────────────────────────────────

def draw_landmarks(frame, lm, W, H) -> None:
    pts = [(int(p.x * W), int(p.y * H)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (80, 200, 120), 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, C_WHITE, -1)
        cv2.circle(frame, pt, 5, (80, 200, 120), 1)


def draw_hud(frame, freq, volume, note_name, root, quality, waveform, octaves) -> None:
    panel = frame.copy()
    cv2.rectangle(panel, (10, 10), (295, 148), (10, 10, 10), -1)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (10, 10), (295, 148), (60, 60, 60), 1)
    cv2.putText(frame, note_name,           (22, 58),  cv2.FONT_HERSHEY_DUPLEX,   1.4, C_CYAN,  2)
    cv2.putText(frame, f"{freq:.1f} Hz",    (22, 83),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1)
    cv2.putText(frame, f"Vol {volume:.0%}", (22, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_WHITE, 1)
    cv2.putText(frame, f"{root} {quality}  |  {waveform}  |  {octaves} oct",
                (22, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_GREEN, 1)


def draw_volume_bar(frame, volume) -> None:
    h, w = frame.shape[:2]
    bx = w - 42; bt, bb = 60, h - 60; bh = bb - bt; fill = int(bh * volume)
    panel = frame.copy()
    cv2.rectangle(panel, (bx, bt), (bx+22, bb), (20,20,20), -1)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (bx, bt), (bx+22, bb), (60,60,60), 1)
    if fill > 0:
        hue = int((1-volume)*120)
        bgr = cv2.cvtColor(np.uint8([[[hue,220,200]]]), cv2.COLOR_HSV2BGR)[0][0]
        cv2.rectangle(frame, (bx+1,bb-fill), (bx+21,bb-1), tuple(map(int,bgr)), -1)
    cv2.putText(frame, "VOL", (bx-4, bt-8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GREY, 1)


def draw_pitch_bar(frame, x_norm, note_name) -> None:
    h, w = frame.shape[:2]
    bl, br = 50, w-65; by = h-28; bw = br-bl
    panel = frame.copy()
    cv2.rectangle(panel, (bl,by-11), (br,by+11), (20,20,20), -1)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (bl,by-11), (br,by+11), (60,60,60), 1)
    col = pitch_to_bgr(x_norm); px = bl + int(bw * x_norm)
    cv2.rectangle(frame, (bl+1,by-10), (px,by+10), col, -1)
    cv2.circle(frame, (px,by), 13, C_WHITE, 2)
    cv2.circle(frame, (px,by), 5,  col,    -1)
    cv2.putText(frame, "PITCH",   (bl,    by+28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_GREY,  1)
    cv2.putText(frame, note_name, (px-12, by-18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_WHITE, 1)


def draw_waveform_preview(frame, waveform) -> None:
    _, w = frame.shape[:2]
    ox, oy = w-160, 10; pw, ph = 148, 60
    panel = frame.copy()
    cv2.rectangle(panel, (ox,oy), (ox+pw,oy+ph), (10,10,10), -1)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (ox,oy), (ox+pw,oy+ph), (60,60,60), 1)
    t = np.linspace(0, 4*np.pi, pw)
    if waveform == "sine":       y = np.sin(t)
    elif waveform == "triangle": y = 1.0 - 2.0*np.abs(t%(2*np.pi)/np.pi - 1.0)
    elif waveform == "sawtooth": y = t%(2*np.pi)/np.pi - 1.0
    else:                        y = np.where(np.sin(t)>=0, 1.0, -1.0)
    margin = 6
    pts = [(ox+i, int(oy+ph//2 - y[i]*(ph//2-margin))) for i in range(pw)]
    for i in range(len(pts)-1):
        cv2.line(frame, pts[i], pts[i+1], C_CYAN, 1)
    cv2.putText(frame, waveform, (ox+4, oy+ph+14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_GREY, 1)


def draw_glow_ring(frame, cx, cy, radius, col, volume) -> None:
    alpha = 0.4 + 0.6*volume; thickness = max(1, int(2 + volume*4))
    overlay = frame.copy()
    cv2.circle(overlay, (cx,cy), radius, col, thickness)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
    cv2.circle(overlay, (cx,cy), radius+8, col, 1)
    cv2.addWeighted(overlay, alpha*0.25, frame, 1-alpha*0.25, 0, frame)


def draw_no_hand(frame) -> None:
    h, w = frame.shape[:2]
    msg = "Show your hand to play"
    sz  = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0]
    cv2.putText(frame, msg, ((w-sz[0])//2, h//2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90,90,90), 2)


def draw_browser_hint(frame) -> None:
    h, w = frame.shape[:2]
    msg  = f"http://127.0.0.1:{PORT}"
    cv2.putText(frame, msg, (w//2 - 100, h-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80,80,80), 1)


# ──────────────────────────────────────────────────────────────
# RADIAL WHEELS
# ──────────────────────────────────────────────────────────────

def _annulus_sector(
    img: np.ndarray,
    cx: int, cy: int,
    r_in: int, r_out: int,
    a_start: float, a_end: float,
    color: tuple, alpha: float = 0.72,
) -> None:
    """Fill a donut sector with semi-transparency."""
    steps = max(10, int(r_out * abs(a_end - a_start)))
    angles = np.linspace(a_start, a_end, steps)
    ox = (cx + r_out * np.cos(angles)).astype(np.int32)
    oy = (cy + r_out * np.sin(angles)).astype(np.int32)
    ix = (cx + r_in  * np.cos(angles[::-1])).astype(np.int32)
    iy = (cy + r_in  * np.sin(angles[::-1])).astype(np.int32)
    pts = np.stack([np.concatenate([ox, ix]), np.concatenate([oy, iy])], axis=1)
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _arc(
    img: np.ndarray,
    cx: int, cy: int, r: int,
    a_start: float, a_end: float,
    color: tuple, thickness: int = 2,
) -> None:
    steps = max(8, int(r * abs(a_end - a_start)))
    angles = np.linspace(a_start, a_end, steps)
    pts = np.stack([
        (cx + r * np.cos(angles)).astype(np.int32),
        (cy + r * np.sin(angles)).astype(np.int32),
    ], axis=1).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)


def get_wheel_hover(
    px: int, py: int,
    cx: int, cy: int,
    r_in: int, r_out: int,
    n: int,
) -> int:
    """Return segment index [0..n-1] whose arc contains (px,py), or -1."""
    dist = math.hypot(px - cx, py - cy)
    if dist < r_in or dist > r_out:
        return -1
    angle = (math.atan2(py - cy, px - cx) + math.pi / 2) % (2 * math.pi)
    return int(angle / (2 * math.pi / n)) % n


def get_segment_angle(px: int, py: int, cx: int, cy: int, n: int) -> int:
    """Map the direction from wheel centre (cx,cy) toward (px,py) to a segment index.
    Works regardless of distance — the whole half-plane belongs to a segment."""
    angle = (math.atan2(py - cy, px - cx) + math.pi / 2) % (2 * math.pi)
    return int(angle / (2 * math.pi / n)) % n


def draw_radial_wheel(
    frame: np.ndarray,
    cx: int, cy: int,
    r_in: int, r_out: int,
    labels: list[str],
    selected: int,
    hover: int,
    dwell_prog: float,
    title: str = "",
) -> None:
    n     = len(labels)
    step  = 2 * math.pi / n
    HALF  = math.pi / 2   # offset so first segment starts at top

    for i, label in enumerate(labels):
        a0 = -HALF + i * step
        a1 = a0 + step

        if i == selected:
            fill = (30, 180, 90)
            tc   = (230, 255, 230)
        elif i == hover:
            fill = (20,  70, 45)
            tc   = (180, 220, 180)
        else:
            fill = (12,  18, 14)
            tc   = (110, 120, 110)

        _annulus_sector(frame, cx, cy, r_in, r_out, a0, a1, fill)

        # divider line
        for a in (a0, a1):
            p1 = (cx + int(r_in  * math.cos(a)), cy + int(r_in  * math.sin(a)))
            p2 = (cx + int(r_out * math.cos(a)), cy + int(r_out * math.sin(a)))
            cv2.line(frame, p1, p2, (35, 45, 38), 1, cv2.LINE_AA)

        # label centred in sector
        mid  = a0 + step / 2
        lx   = cx + int((r_in + r_out) / 2 * math.cos(mid))
        ly   = cy + int((r_in + r_out) / 2 * math.sin(mid))
        fs   = 0.48 if len(label) > 2 else 0.60
        tsz  = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0]
        cv2.putText(frame, label,
                    (lx - tsz[0] // 2, ly + tsz[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, tc, 1, cv2.LINE_AA)

        # dwell progress arc on outer edge
        if i == hover and dwell_prog > 0:
            _arc(frame, cx, cy, r_out + 5,
                 a0, a0 + step * dwell_prog,
                 (0, 255, 140), 3)

    # rings
    cv2.circle(frame, (cx, cy), r_out, (50, 60, 52), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r_in,  (50, 60, 52), 1, cv2.LINE_AA)

    # centre: show selected label
    if 0 <= selected < n:
        sl   = labels[selected]
        fs   = 0.42 if len(sl) > 2 else 0.52
        tsz  = cv2.getTextSize(sl, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0]
        cv2.putText(frame, sl,
                    (cx - tsz[0] // 2, cy + tsz[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 210, 120), 1, cv2.LINE_AA)

    # title above wheel
    if title:
        tsz = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
        cv2.putText(frame, title,
                    (cx - tsz[0] // 2, cy - r_out - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 90, 82), 1)


def draw_octave_buttons(
    frame: np.ndarray,
    oct_btns: list,
    r: int,
    hover_btn: str,
    hover_prog: float,
) -> None:
    """Draw +/- octave buttons above/below each radial wheel."""
    for bx, by, btype in oct_btns:
        is_hov = (hover_btn == btype)
        if is_hov:
            col_fill = (0, 170, 70) if btype == "+" else (0, 90, 200)
            cv2.circle(frame, (bx, by), r, col_fill, -1)
            if hover_prog > 0:
                steps   = max(8, int(r * 2 * math.pi * hover_prog))
                start_a = -math.pi / 2
                end_a   = start_a + 2 * math.pi * hover_prog
                angles  = np.linspace(start_a, end_a, steps)
                pts = np.stack([
                    (bx + r * np.cos(angles)).astype(np.int32),
                    (by + r * np.sin(angles)).astype(np.int32),
                ], axis=1).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, C_WHITE, 3, cv2.LINE_AA)
        else:
            cv2.circle(frame, (bx, by), r, (25, 38, 28), -1)
            cv2.circle(frame, (bx, by), r, (55, 70, 58), 1, cv2.LINE_AA)
        sym_col = (0, 0, 0) if is_hov else (130, 155, 135)
        tsz = cv2.getTextSize(btype, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.putText(frame, btype,
                    (bx - tsz[0] // 2, by + tsz[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, sym_col, 2, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────
# MAIN APP
# ──────────────────────────────────────────────────────────────

class SoundCVApp:
    def __init__(self) -> None:
        self.audio   = AudioEngine()
        self.tracker = HandTracker()
        self.root_idx    = 0   # index into ROOT_LABELS
        self.quality_idx = 0   # index into QUALITY_LABELS
        self.wave_idx    = 0
        self.octaves     = 2
        self.notes       = build_notes(QUALITY_TO_SCALE["Maj"], "C", self.octaves)

        # Wheel hover/dwell state (separate timers for each wheel)
        self._hover_root       = -1
        self._hover_qual       = -1
        self._root_hover_start = 0.0
        self._qual_hover_start = 0.0

        # Octave button hover state
        self._oct_hover_start  = 0.0
        self._oct_hover_btn    = ""   # "+" / "-" / ""

    def _rebuild_notes(self) -> None:
        root  = ROOT_LABELS[self.root_idx]
        scale = QUALITY_TO_SCALE[QUALITY_LABELS[self.quality_idx]]
        self.notes = build_notes(scale, root, self.octaves)
        print(f"[SoundCV] {root} {QUALITY_LABELS[self.quality_idx]}")

    def _handle_key(self, key: str) -> bool:
        """Returns True if app should quit."""
        if key in ("q", "\x1b"):
            return True
        elif key == "r":
            self.root_idx = (self.root_idx + 1) % len(ROOT_LABELS)
            self._rebuild_notes()
        elif key == "s":
            self.quality_idx = (self.quality_idx + 1) % len(QUALITY_LABELS)
            self._rebuild_notes()
        elif key == "w":
            self.wave_idx = (self.wave_idx + 1) % len(WAVEFORMS)
            self.audio.waveform = WAVEFORMS[self.wave_idx]
            print(f"[SoundCV] Waveform → {WAVEFORMS[self.wave_idx]}")
        elif key in ("+", "="):
            self.octaves = min(4, self.octaves + 1)
            self._rebuild_notes()
        elif key == "-":
            self.octaves = max(1, self.octaves - 1)
            self._rebuild_notes()
        return False

    def run(self) -> None:
        # Start Flask in background thread
        flask_thread = threading.Thread(
            target=start_flask, args=(PORT,), daemon=True
        )
        flask_thread.start()
        print(f"[SoundCV] Web UI → http://127.0.0.1:{PORT}")

        # Open browser after Flask has had a moment to bind
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Cannot open webcam.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[SoundCV] Camera {W}×{H}  |  Press Q in browser or OpenCV window to quit")

        self.audio.start()
        t0        = time.monotonic()
        cur_freq  = 261.63; cur_note = "C4"; cur_vol = 0.0; x_norm = 0.5
        harm_freq = 261.63; harm_vol  = 0.0

        # ── Wheel geometry (fixed relative to frame size) ────────
        WR_IN  = max(28, W // 28)    # inner radius  (~45 px at 1280)
        WR_OUT = max(75, W // 11)    # outer radius  (~116 px at 1280)
        LWX    = WR_OUT + 8          # left wheel centre x
        RWX    = W - WR_OUT - 8      # right wheel centre x
        WY     = H // 2              # both wheels share the same y

        OCT_BTN_R = max(18, W // 60)   # octave button radius (~21 px at 1280)
        OCT_DWELL = 0.40               # seconds to hold for octave change
        OCT_BTNS  = [                  # (cx, cy, "+"/"-") for all four buttons
            (LWX, WY - WR_OUT - OCT_BTN_R - 6, "+"),
            (LWX, WY + WR_OUT + OCT_BTN_R + 6, "-"),
            (RWX, WY - WR_OUT - OCT_BTN_R - 6, "+"),
            (RWX, WY + WR_OUT + OCT_BTN_R + 6, "-"),
        ]

        try:
            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break
                frame  = cv2.flip(frame, 1)
                ts_ms  = int((time.monotonic() - t0) * 1000)
                result = self.tracker.process(frame, ts_ms)
                hands  = self.tracker.parse(result)

                # ── Split detected hands by screen side ──────────────
                # palm_x < 0.5 → left side  → controls ROOT wheel
                # palm_x ≥ 0.5 → right side → controls QUALITY wheel
                left_hand  = next((h for h in hands if h[0] < 0.5),  None)
                right_hand = next((h for h in hands if h[0] >= 0.5), None)

                # ── LEFT HAND → root selection + melody note ──────────
                root_seg = self.root_idx   # default: keep current
                if left_hand:
                    _, palm_y, pinch_norm, lm = left_hand

                    tip_x = int(lm[8].x * W)
                    tip_y = int(lm[8].y * H)
                    root_seg = get_segment_angle(tip_x, tip_y, LWX, WY,
                                                 len(ROOT_LABELS))
                    if root_seg != self.root_idx:
                        self.root_idx = root_seg
                        self._rebuild_notes()

                    # Y position → note in scale (top of screen = higher pitch)
                    n_notes  = len(self.notes)
                    note_idx = max(0, min(n_notes - 1,
                                         int((1.0 - palm_y) * n_notes)))
                    cur_midi = self.notes[note_idx]
                    cur_freq = midi_to_freq(cur_midi)
                    cur_note = NOTE_NAMES[cur_midi % 12] + str(cur_midi // 12 - 1)
                    cur_vol  = pinch_norm          # open hand = loud, pinched = silent
                    x_norm   = note_idx / max(1, n_notes - 1)

                    draw_landmarks(frame, lm, W, H)
                    t_pt  = (int(lm[4].x*W), int(lm[4].y*H))
                    i_pt  = (int(lm[8].x*W), int(lm[8].y*H))
                    p_col = C_RED if pinch_norm < 0.25 else C_GREEN
                    cv2.line(frame, t_pt, i_pt, p_col, 2)
                    cv2.circle(frame, ((t_pt[0]+i_pt[0])//2,(t_pt[1]+i_pt[1])//2),
                               7, p_col, -1)
                    kx = int(np.mean([lm[i].x for i in [0,5,9,13,17]])*W)
                    ky = int(np.mean([lm[i].y for i in [0,5,9,13,17]])*H)
                    draw_glow_ring(frame, kx, ky, 50, pitch_to_bgr(x_norm), cur_vol)
                else:
                    cur_vol = 0.0

                # ── RIGHT HAND → quality selection + harmony note ─────
                qual_seg = self.quality_idx   # default: keep current (Maj)
                if right_hand:
                    _, palm_y_r, pinch_norm_r, lm = right_hand

                    tip_x = int(lm[8].x * W)
                    tip_y = int(lm[8].y * H)
                    qual_seg = get_segment_angle(tip_x, tip_y, RWX, WY,
                                                 len(QUALITY_LABELS))
                    if qual_seg != self.quality_idx:
                        self.quality_idx = qual_seg
                        self._rebuild_notes()

                    # Y position → harmony note in same scale
                    n_notes  = len(self.notes)
                    harm_idx = max(0, min(n_notes - 1,
                                         int((1.0 - palm_y_r) * n_notes)))
                    harm_midi = self.notes[harm_idx]
                    harm_freq = midi_to_freq(harm_midi)
                    harm_vol  = pinch_norm_r

                    draw_landmarks(frame, lm, W, H)
                    kx = int(np.mean([lm[i].x for i in [0,5,9,13,17]])*W)
                    ky = int(np.mean([lm[i].y for i in [0,5,9,13,17]])*H)
                    draw_glow_ring(frame, kx, ky, 50,
                                   pitch_to_bgr(self.quality_idx / max(1, len(QUALITY_LABELS)-1)),
                                   harm_vol)
                else:
                    harm_vol = 0.0

                # ── Send audio (both oscillators) ─────────────────────
                self.audio.set_notes(cur_freq, cur_vol, harm_freq, harm_vol)

                # ── Octave buttons (hover index finger ~0.4 s) ────────
                now     = time.monotonic()
                hit_btn = ""
                for _h in hands:
                    _, _, _, _lm = _h
                    tip_x = int(_lm[8].x * W)
                    tip_y = int(_lm[8].y * H)
                    for bx, by, btype in OCT_BTNS:
                        if math.hypot(tip_x - bx, tip_y - by) < OCT_BTN_R:
                            hit_btn = btype
                            break
                    if hit_btn:
                        break

                oct_hover_prog = 0.0
                if hit_btn:
                    if hit_btn == self._oct_hover_btn:
                        oct_hover_prog = min(1.0,
                            (now - self._oct_hover_start) / OCT_DWELL)
                        if oct_hover_prog >= 1.0:
                            if hit_btn == "+":
                                self.octaves = min(4, self.octaves + 1)
                            else:
                                self.octaves = max(1, self.octaves - 1)
                            self._rebuild_notes()
                            self._oct_hover_start = now   # reset — need full dwell again
                    else:
                        self._oct_hover_btn   = hit_btn
                        self._oct_hover_start = now
                    oct_hover_prog = min(1.0,
                        (now - self._oct_hover_start) / OCT_DWELL)
                else:
                    self._oct_hover_btn = ""

                if not hands:
                    draw_no_hand(frame)

                # ── Draw octave buttons + wheels ──────────────────────
                draw_octave_buttons(frame, OCT_BTNS, OCT_BTN_R,
                                    self._oct_hover_btn, oct_hover_prog)
                draw_radial_wheel(
                    frame, LWX, WY, WR_IN, WR_OUT,
                    ROOT_LABELS, self.root_idx,
                    root_seg, 0.0, "ROOT",
                )
                draw_radial_wheel(
                    frame, RWX, WY, WR_IN, WR_OUT,
                    QUALITY_LABELS, self.quality_idx,
                    qual_seg, 0.0, "QUALITY",
                )

                # ── Other overlays ────────────────────────────────
                draw_hud(frame, cur_freq, cur_vol, cur_note,
                         ROOT_LABELS[self.root_idx],
                         QUALITY_LABELS[self.quality_idx],
                         WAVEFORMS[self.wave_idx], self.octaves)
                draw_volume_bar(frame, cur_vol)
                draw_pitch_bar(frame, x_norm, cur_note)
                draw_waveform_preview(frame, WAVEFORMS[self.wave_idx])
                draw_browser_hint(frame)

                # Share latest frame
                global _latest_frame
                with _frame_lock:
                    _latest_frame = frame.copy()

                # Update shared state for SSE
                update_state(
                    note=cur_note, freq=round(cur_freq, 1),
                    volume=round(cur_vol, 3),
                    root=ROOT_LABELS[self.root_idx],
                    quality=QUALITY_LABELS[self.quality_idx],
                    waveform=WAVEFORMS[self.wave_idx],
                    octaves=self.octaves,
                    hand_detected=bool(hands),
                )

                # Process browser keyboard controls
                while not control_queue.empty():
                    action = control_queue.get_nowait()
                    if self._handle_key(action):
                        stop_event.set()

                # Also handle OpenCV window keyboard
                cv2.imshow("SoundCV", frame)
                raw_key = cv2.waitKey(1) & 0xFF
                if raw_key != 255:
                    char = chr(raw_key) if raw_key < 128 else ""
                    if self._handle_key(char):
                        break

        finally:
            self.audio.stop()
            cap.release()
            cv2.destroyAllWindows()
            print("[SoundCV] Bye!")


if __name__ == "__main__":
    app = SoundCVApp()
    app.run()
