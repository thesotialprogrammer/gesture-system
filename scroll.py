"""
Scroll controller — peace-sign toggles scroll mode, index fingertip y-position drives speed.

Gesture model (right hand):
  Peace sign (index + middle extended, ring + pinky curled) → toggle scroll mode on/off
  While scroll mode is active and hand is not a fist:
    Index fingertip (landmark 8) above wrist (landmark 0) → scroll up
    Index fingertip below wrist → scroll down
    Distance from wrist scales scroll speed.

Camera: index 1, fallback to 0. Press Q to quit.
Uses MediaPipe Tasks API (0.10.x) — no mp.solutions dependency.
"""

import os
import time
import urllib.request
import subprocess

import cv2
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ── tunables ──────────────────────────────────────────────────────────────────
CAMERA_INDEX_PRIMARY  = 1
CAMERA_INDEX_FALLBACK = 0
MODEL_PATH            = "hand_landmarker.task"
MODEL_URL             = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

TARGET_HANDEDNESS  = "Right"

PEACE_COOLDOWN     = 0.5   # seconds between peace-sign toggle events
SCROLL_INTERVAL    = 0.1   # seconds between scroll wheel events
SCROLL_SPEED_FACTOR = 80   # pixels per normalised y-unit per scroll event
HAND_APPEAR_LOCKOUT = 0.5  # seconds to ignore gestures after hand enters frame
# ─────────────────────────────────────────────────────────────────────────────

FINGERTIPS   = [8, 12, 16, 20]
PIP_KNUCKLES = [6, 10, 14, 18]

HAND_CONNECTIONS = [
    (0, 1),  (1, 2),  (2, 3),  (3, 4),
    (0, 5),  (5, 6),  (6, 7),  (7, 8),
    (0, 9),  (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9),  (9, 13), (13, 17),
]


def ensure_model() -> None:
    if not os.path.exists(MODEL_PATH):
        print(f"[model] downloading {MODEL_PATH} …")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[model] download complete")


def open_camera() -> cv2.VideoCapture:
    for idx in (CAMERA_INDEX_PRIMARY, CAMERA_INDEX_FALLBACK):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            print(f"[camera] opened index {idx}")
            return cap
        cap.release()
    raise RuntimeError("No camera found at index 1 or 0.")


def build_landmarker() -> mp_vision.HandLandmarker:
    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def find_target_hand(result):
    for i, handedness_list in enumerate(result.handedness):
        if handedness_list[0].category_name == TARGET_HANDEDNESS:
            return result.hand_landmarks[i]
    return None


def is_fist(lm) -> bool:
    return all(lm[tip].y > lm[pip].y for tip, pip in zip(FINGERTIPS, PIP_KNUCKLES))


def is_peace(lm) -> bool:
    return (lm[8].y < lm[6].y and lm[12].y < lm[10].y
            and lm[16].y > lm[14].y and lm[20].y > lm[18].y)


def draw_landmarks(frame, lm, h: int, w: int) -> None:
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in range(21)]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 220, 90), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 4, (0, 180, 60), 1)
    cv2.circle(frame, pts[8], 9, (0, 200, 255), -1)   # index fingertip — scroll controller
    cv2.circle(frame, pts[0], 9, (255, 200, 0),  -1)   # wrist — reference


def draw_hud(frame, scroll_mode: bool, scroll_dir: str, dy: float) -> None:
    h, w = frame.shape[:2]

    mode_text  = "SCROLL ON" if scroll_mode else "scroll off"
    mode_color = (0, 255, 180) if scroll_mode else (100, 100, 100)
    cv2.putText(frame, mode_text, (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, mode_color, 2, cv2.LINE_AA)

    if scroll_mode and scroll_dir:
        arrow = "↑ UP" if scroll_dir == "up" else "↓ DOWN"
        cv2.putText(frame, f"{arrow}  (dy={dy:.3f})", (12, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 1, cv2.LINE_AA)

    cv2.putText(frame, "Q: quit", (w - 85, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

    if scroll_mode:
        cv2.putText(frame, "SCROLL", (w // 2 - 60, h - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 180), 2, cv2.LINE_AA)


def main() -> None:
    ensure_model()
    cap = open_camera()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    landmarker    = build_landmarker()
    frame_counter = 0
    start_time    = time.monotonic()

    scroll_mode = False
    prev_peace  = None
    last_peace  = 0.0
    last_scroll = 0.0
    scroll_dir  = ""
    dy_live     = 0.0

    hand_present     = False
    hand_appeared_at = 0.0

    print("[info] running — press Q in the preview window to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[warn] dropped frame")
            continue

        frame_counter += 1
        now          = time.monotonic()
        timestamp_ms = int((now - start_time) * 1000)
        h, w         = frame.shape[:2]

        if frame_counter % 2 == 0:
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
            result   = landmarker.detect_for_video(mp_image, timestamp_ms)

            lm = find_target_hand(result)

            if lm is None:
                if hand_present:
                    hand_present = False
                prev_peace = None
                scroll_dir = ""
                dy_live    = 0.0
            else:
                if not hand_present:
                    hand_present     = True
                    hand_appeared_at = now
                in_lockout = (now - hand_appeared_at) < HAND_APPEAR_LOCKOUT

                draw_landmarks(frame, lm, h, w)

                # ── peace sign toggle ─────────────────────────────────────
                curr_peace = is_peace(lm)
                if (not curr_peace and prev_peace and not in_lockout
                        and (now - last_peace) >= PEACE_COOLDOWN):
                    scroll_mode = not scroll_mode
                    last_peace  = now
                    scroll_dir  = ""
                    dy_live     = 0.0
                    print(f"[gesture] peace released → scroll mode {'ON' if scroll_mode else 'OFF'}")
                prev_peace = curr_peace
                # ─────────────────────────────────────────────────────────

                # ── scroll execution ──────────────────────────────────────
                if scroll_mode and not is_fist(lm):
                    dy_live = lm[0].y - lm[8].y   # positive = finger above wrist = up
                    scroll_dir = "up" if dy_live > 0 else "down"
                    if (now - last_scroll) >= SCROLL_INTERVAL:
                        amount = int(dy_live * SCROLL_SPEED_FACTOR)
                        if amount != 0:
                            subprocess.run([
                                'python3', '-c',
                                f'import Quartz; e = Quartz.CGEventCreateScrollWheelEvent('
                                f'None, Quartz.kCGScrollEventUnitPixel, 1, {amount}); '
                                f'Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)'
                            ])
                            last_scroll = now
                else:
                    scroll_dir = ""
                    dy_live    = 0.0
                # ─────────────────────────────────────────────────────────

        draw_hud(frame, scroll_mode, scroll_dir, dy_live)
        cv2.imshow("Scroll Controller", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[info] quit")
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
