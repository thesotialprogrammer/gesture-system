# Gesture Control System

Control your Mac with hand gestures and facial movements via your webcam. No mouse, no keyboard — just your hands and face.

Built with [MediaPipe](https://developers.google.com/mediapipe) and OpenCV. Runs entirely on-device.

---

## What's included

| Script | Purpose |
|---|---|
| `main.py` | Full gesture controller — right hand, left hand, and face all active simultaneously |
| `scroll.py` | Standalone scroll controller — peace sign toggles continuous scroll mode |

---

## Gestures — `main.py`

### Right hand

| Gesture | How to do it | Action |
|---|---|---|
| **Fist toggle** | Open or close your fist | Play / Pause (via an Apple Shortcut named `playpause`) |
| **Wave** | Rotate your wrist back and forth 3 times within 2 seconds | Toggle **Brainrot Mode** on/off |
| **Swipe right** | Fold ring + pinky fingers down, keep index + middle extended | Switch to the next macOS desktop (`Ctrl + →`) |
| **Swipe left** | Fold index + middle fingers down, keep ring + pinky extended | Switch to the previous macOS desktop (`Ctrl + ←`) |

### Left hand

| Gesture | How to do it | Action |
|---|---|---|
| **Pinch volume** | Pinch thumb and index finger together, then raise/lower your hand | Sets system volume — hand height maps to 0–100% |

### Face

| Gesture | How to do it | Action |
|---|---|---|
| **Eyes closed (5 s)** | Keep both eyes fully closed for 5 seconds | Put Mac to sleep |
| **Mouth open (2 s)** | Hold your mouth open for 2 seconds | Toggle Caps Lock |
| **Head nod up** | Tilt head up past threshold | Scroll / arrow up (Brainrot Mode only) |
| **Head nod down** | Tilt head down past threshold | Scroll / arrow down (Brainrot Mode only) |

> **Brainrot Mode** uses head tilts to send Up/Down arrow keys continuously — useful for scrolling feeds hands-free.

---

## Gestures — `scroll.py`

| Gesture | How to do it | Action |
|---|---|---|
| **Peace sign → release** | Hold ✌️ then lower your fingers | Toggle scroll mode on/off |
| **Hand height** | While scroll mode is on, raise hand above wrist = scroll up; lower = scroll down | Continuous scroll — distance from wrist scales speed |
| **Fist** | Make a fist while scroll mode is on | Pause scrolling |

---

## Requirements

- **macOS** (uses `osascript` / AppleScript and the Quartz framework for system events)
- **Python 3.10+**
- A webcam (external camera at index 1 preferred; falls back to built-in at index 0)

### Python dependencies

```
mediapipe>=0.10
opencv-python
numpy
```

For `scroll.py` only: the `pyobjc-framework-Quartz` package is required for scroll wheel events.

```
pyobjc-framework-Quartz
```

### Apple Shortcut (for play/pause)

`main.py` triggers a Shortcut named exactly **`playpause`**. Create it in the Shortcuts app with a single action that plays/pauses media. If you don't want this, you can replace the `osascript` call in `main.py` with a direct key event.

---

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd gesture-system

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install mediapipe opencv-python numpy pyobjc-framework-Quartz
```

MediaPipe model files (`hand_landmarker.task` and `face_landmarker.task`) are downloaded automatically on the first run. They are not stored in the repo (~30 MB each).

---

## Running

### Full gesture controller
```bash
python main.py
```

### Scroll-only mode
```bash
python scroll.py
```

Press **Q** in the preview window to quit either script.

---

## How detection works

Both scripts use MediaPipe's **Tasks API** in `VIDEO` mode. Each frame from the webcam is passed through:

- `HandLandmarker` — detects up to 2 hands, returning 21 3D landmark points per hand (wrist, knuckles, fingertips)
- `FaceLandmarker` (`main.py` only) — detects 1 face, returning 478 landmarks used to compute Eye Aspect Ratio (EAR), mouth height ratio, and nose position for head tracking

Gesture logic runs purely on the landmark coordinates — no separate ML classifier for gestures. Folds, pinches, and head tilts are geometric rules applied to those points each frame.

System actions are fired via `subprocess` calling `osascript` (AppleScript) for keyboard/volume/sleep events, and `Quartz.CGEventCreateScrollWheelEvent` for scroll wheel events in `scroll.py`.

---

## Safety features

- **Appear lockout** — gestures are ignored for 0.5 s after a hand first enters the frame (prevents accidental triggers)
- **Face-distance gate** — right-hand gestures only fire when the wrist is sufficiently far from your face
- **Per-gesture cooldowns** — each gesture has an independent cooldown to prevent rapid re-firing

---

## Tuning

All thresholds and timing constants are defined at the top of each script under `# ── tunables ──`. Adjust them without touching gesture logic:

| Constant | What it controls |
|---|---|
| `PINCH_THRESHOLD` | How close thumb+index must be to count as a pinch |
| `EYES_CLOSED_SLEEP_DURATION` | Seconds of closed eyes before sleep triggers |
| `BRAINROT_UP_THRESHOLD` / `_DOWN_THRESHOLD` | Head tilt sensitivity |
| `WAVE_MIN_ROTATION` / `WAVE_REVERSALS_NEEDED` | Wave detection sensitivity |
| `SWIPE_FOLD_MARGIN` | How far fingers must fold for a swipe |

---

## License

MIT
