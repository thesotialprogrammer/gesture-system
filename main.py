"""
Gesture controller — face + two-hand tracking via MediaPipe.

Right hand : fist toggle → play/pause | wave → brainrot mode toggle
             ring+pinky folded → swipe right
             index+middle folded → swipe left
Left hand  : pinch → volume
Face       : both eyes closed 5 s → sleep
Brainrot   : head up/down → arrow keys (scroll anywhere)
"""

import math
import os
import time
import urllib.request
import subprocess

import cv2
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as _FLC

# ── tunables ──────────────────────────────────────────────────────────────────
CAMERA_INDEX_PRIMARY  = 1
CAMERA_INDEX_FALLBACK = 0
MODEL_PATH            = "hand_landmarker.task"
MODEL_URL             = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_MODEL_PATH = "face_landmarker.task"
FACE_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

FACE_HAND_MIN_DIST         = 0.25   # normalised wrist-to-nose dist to allow gestures
PLAYPAUSE_COOLDOWN         = 0.5    # s between play/pause triggers
PINCH_THRESHOLD            = 0.1    # normalised thumb-index dist = pinch
PINCH_VOLUME_DELAY         = 0.15   # s pinch must be held before volume activates
VOLUME_UPDATE_INTERVAL     = 0.2    # s between volume osascript calls
VOLUME_FADE_DURATION       = 1.0    # s to fade volume indicator after release
HAND_APPEAR_LOCKOUT        = 0.5    # s to block gestures after hand first appears
HAND_FADE_DELAY            = 1.0    # s before hand skeleton starts fading
HAND_FADE_DURATION         = 0.5    # s the fade-out takes
EYES_CLOSED_THRESHOLD      = 0.15   # avg EAR below this = both eyes closed
EYES_CLOSED_SLEEP_DURATION = 5.0    # s eyes closed to trigger sleep
MOUTH_OPEN_THRESHOLD       = 0.06   # mouth height / face height ratio to count as open
MOUTH_OPEN_CAPSLOCK_DURATION = 2.0  # s mouth must stay open to toggle caps lock
SWIPE_HOLD_DURATION        = 0.01   # s pose must be held before firing
SWIPE_COOLDOWN             = 0.5    # s between swipe triggers
SWIPE_FOLD_MARGIN          = 0.04   # how far tip must exceed PIP to count as folded
BRAINROT_UP_THRESHOLD      = 0.06   # normalised y-shift up from baseline to fire up key
BRAINROT_DOWN_THRESHOLD    = 0.035  # normalised y-shift down from baseline to fire down key
BRAINROT_COOLDOWN          = 1.0   # s after a key press before baseline resets and re-arms
WAVE_MIN_ROTATION          = 0.25   # radians of wrist-to-MCP angle change per reversal
WAVE_REVERSALS_NEEDED      = 3      # reversals within window to trigger wave
WAVE_WINDOW                = 2.0    # s rolling window for reversals
WAVE_COOLDOWN              = 2.0    # s between wave triggers
SWIPE_FLASH_DURATION       = 0.5    # s swipe indicator stays on screen
ACCENT                     = (60, 180, 255)  # BGR warm amber — active state colour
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

FACE_STRUCTURE = [
    (c.start, c.end) for c in (
        _FLC.FACE_LANDMARKS_FACE_OVAL +
        _FLC.FACE_LANDMARKS_NOSE +
        _FLC.FACE_LANDMARKS_LIPS
    )
]
_EYE_CONNS = (
    _FLC.FACE_LANDMARKS_LEFT_EYE   + _FLC.FACE_LANDMARKS_RIGHT_EYE   +
    _FLC.FACE_LANDMARKS_LEFT_IRIS  + _FLC.FACE_LANDMARKS_RIGHT_IRIS  +
    _FLC.FACE_LANDMARKS_LEFT_EYEBROW + _FLC.FACE_LANDMARKS_RIGHT_EYEBROW
)
FACE_EYE_DETAIL   = [(c.start, c.end) for c in _EYE_CONNS]
FACE_EYE_INDICES  = sorted({i for c in _EYE_CONNS for i in (c.start, c.end)})
FACE_OVAL_INDICES = sorted({i for c in _FLC.FACE_LANDMARKS_FACE_OVAL for i in (c.start, c.end)})
FACE_LIPS_INDICES = sorted({i for c in _FLC.FACE_LANDMARKS_LIPS      for i in (c.start, c.end)})
FACE_NOSE_INDICES = sorted({i for c in _FLC.FACE_LANDMARKS_NOSE      for i in (c.start, c.end)})

RIGHT_EYE_EAR_PTS = [33,  160, 158, 133, 153, 144]
LEFT_EYE_EAR_PTS  = [362, 385, 387, 263, 373, 380]


def ensure_model() -> None:
    if not os.path.exists(MODEL_PATH):
        print(f"[model] downloading {MODEL_PATH} …")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[model] download complete")


def ensure_face_model() -> None:
    if not os.path.exists(FACE_MODEL_PATH):
        print(f"[model] downloading {FACE_MODEL_PATH} …")
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
        print("[model] download complete")


def open_camera() -> cv2.VideoCapture:
    for idx in (CAMERA_INDEX_PRIMARY, CAMERA_INDEX_FALLBACK):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            print(f"[camera] opened index {idx}")
            return cap
        cap.release()
    raise RuntimeError("No camera found at index 1 or 0.")


def build_face_landmarker() -> mp_vision.FaceLandmarker:
    options = mp_vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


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


def find_hand(result, label: str):
    for i, h_list in enumerate(result.handedness):
        if h_list[0].category_name == label:
            return result.hand_landmarks[i]
    return None


def find_target_face(result):
    if result.face_landmarks:
        return result.face_landmarks[0]
    return None


def is_fist(lm) -> bool:
    return all(lm[tip].y > lm[pip].y for tip, pip in zip(FINGERTIPS, PIP_KNUCKLES))


def is_swipe_right_pose(lm) -> bool:
    # ring + pinky folded
    return (lm[16].y > lm[14].y + SWIPE_FOLD_MARGIN and
            lm[20].y > lm[18].y + SWIPE_FOLD_MARGIN)


def is_swipe_left_pose(lm) -> bool:
    # index + middle folded
    return (lm[8].y > lm[6].y + SWIPE_FOLD_MARGIN and
            lm[12].y > lm[10].y + SWIPE_FOLD_MARGIN)


def eye_aspect_ratio(lm, pts) -> float:
    p = [lm[i] for i in pts]
    def d(a, b): return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
    return (d(p[1], p[5]) + d(p[2], p[4])) / (2.0 * d(p[0], p[3]))


def mouth_open_ratio(lm) -> float:
    mouth_h = lm[14].y - lm[13].y
    face_h  = lm[152].y - lm[10].y
    return mouth_h / (face_h + 1e-6)


def is_pinching(lm) -> bool:
    dx = lm[4].x - lm[8].x
    dy = lm[4].y - lm[8].y
    return (dx * dx + dy * dy) ** 0.5 < PINCH_THRESHOLD


def face_hand_dist(lm, ref) -> float:
    dx = lm[0].x - ref[4].x
    dy = lm[0].y - ref[4].y
    return (dx * dx + dy * dy) ** 0.5


def draw_volume_indicator(frame, volume_pct: int, alpha: float = 1.0) -> None:
    h, w   = frame.shape[:2]
    ov     = frame.copy()
    x      = w - 20
    top    = 32
    bot    = h - 56
    fill_y = int(bot - (bot - top) * volume_pct / 100)
    cv2.line(ov, (x, top), (x, bot), (55, 55, 55), 1, cv2.LINE_AA)
    cv2.line(ov, (x, fill_y), (x, bot), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.circle(ov, (x, fill_y), 4, ACCENT, -1, cv2.LINE_AA)
    cv2.putText(ov, f"{volume_pct}", (x - 22, fill_y - 8),
                cv2.FONT_HERSHEY_PLAIN, 0.9, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, frame, 1.0 - alpha, 0, frame)


def draw_face_landmarks(frame, face_lm, h: int, w: int) -> None:
    pts = [(int(face_lm[i].x * w), int(face_lm[i].y * h)) for i in range(len(face_lm))]
    for a, b in FACE_STRUCTURE:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 1, cv2.LINE_AA)
    for a, b in FACE_EYE_DETAIL:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 1, cv2.LINE_AA)
    for i in FACE_EYE_INDICES:
        cv2.circle(frame, pts[i], 2, (255, 255, 255), -1, cv2.LINE_AA)
    s = 3
    for i in FACE_OVAL_INDICES + FACE_LIPS_INDICES + FACE_NOSE_INDICES:
        cx, cy = pts[i]
        cv2.line(frame, (cx, cy - s), (cx + s, cy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (cx + s, cy), (cx, cy + s), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + s), (cx - s, cy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (cx - s, cy), (cx, cy - s), (255, 255, 255), 1, cv2.LINE_AA)


def draw_landmarks(frame, lm, h: int, w: int, alpha: float = 1.0) -> None:
    target = frame.copy() if alpha < 1.0 else frame
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in range(21)]
    for a, b in HAND_CONNECTIONS:
        cv2.line(target, pts[a], pts[b], (190, 190, 190), 1, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(target, (x, y), 2, (255, 255, 255), -1, cv2.LINE_AA)
    if alpha < 1.0:
        cv2.addWeighted(target, alpha, frame, 1.0 - alpha, 0, frame)


def draw_hud(frame, now: float,
             active_gesture: str, in_lockout: bool, hand_present: bool,
             brainrot_mode: bool,
             swipe_left_at: float, swipe_right_at: float,
             center_label: str, center_label_at: float) -> None:
    h, w  = frame.shape[:2]
    bar_h = 48
    mid_y = h - bar_h // 2

    ov = frame.copy()
    cv2.rectangle(ov, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)

    def faded(color, alpha):
        return tuple(int(c * alpha) for c in color)

    # Left zone — swipe left flash
    left_elapsed = now - swipe_left_at
    if left_elapsed < SWIPE_FLASH_DURATION:
        a = 1.0 - left_elapsed / SWIPE_FLASH_DURATION
        text = "<  SWIPE LEFT"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.4, 1)
        cv2.putText(frame, text, (16, mid_y + th // 2),
                    cv2.FONT_HERSHEY_PLAIN, 1.4, faded(ACCENT, a), 1, cv2.LINE_AA)

    # Right zone — swipe right flash
    right_elapsed = now - swipe_right_at
    if right_elapsed < SWIPE_FLASH_DURATION:
        a = 1.0 - right_elapsed / SWIPE_FLASH_DURATION
        text = "SWIPE RIGHT  >"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.4, 1)
        cv2.putText(frame, text, (w - tw - 16, mid_y + th // 2),
                    cv2.FONT_HERSHEY_PLAIN, 1.4, faded(ACCENT, a), 1, cv2.LINE_AA)

    # Center zone — brief gesture label, then brainrot status
    c_elapsed = now - center_label_at
    if center_label and c_elapsed < 1.5:
        a     = max(0.0, 1.0 - c_elapsed / 1.5)
        ctext = center_label
        ccol  = faded(ACCENT, a)
    elif brainrot_mode:
        ctext = "SCROLLING"
        ccol  = ACCENT
    else:
        ctext = None

    if ctext:
        (tw, th), _ = cv2.getTextSize(ctext, cv2.FONT_HERSHEY_PLAIN, 1.4, 1)
        cv2.putText(frame, ctext, ((w - tw) // 2, mid_y + th // 2),
                    cv2.FONT_HERSHEY_PLAIN, 1.4, ccol, 1, cv2.LINE_AA)

    # Brainrot indicator dot — top left
    if brainrot_mode:
        cv2.circle(frame, (20, 20), 6, ACCENT, -1, cv2.LINE_AA)

    # Status dot — top right
    if not hand_present:
        dot_color = (70, 70, 70)
    elif in_lockout:
        dot_color = (0, 200, 255)
    elif active_gesture:
        dot_color = (50, 50, 200)
    else:
        dot_color = (60, 200, 60)
    cv2.circle(frame, (w - 20, 20), 6, dot_color, -1, cv2.LINE_AA)


def main() -> None:
    ensure_model()
    ensure_face_model()
    cap = open_camera()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    landmarker      = build_landmarker()
    face_landmarker = build_face_landmarker()
    start_time      = time.monotonic()

    # ── face / eye state ──────────────────────────────────────────────────────
    last_face_lm        = None
    eyes_closed_since   = None
    mouth_open_since    = None
    mouth_capslock_used = False

    # ── brainrot ──────────────────────────────────────────────────────────────
    brainrot_mode     = False
    brainrot_nose_y   = None
    last_brainrot_key = 0.0   # timestamp of last arrow key press; 0 = never fired / baseline fresh

    # ── HUD state ─────────────────────────────────────────────────────────────
    swipe_left_at   = 0.0
    swipe_right_at  = 0.0
    center_label    = ""
    center_label_at = 0.0

    # ── right hand ────────────────────────────────────────────────────────────
    last_lm          = None
    hand_last_seen   = 0.0
    hand_present     = False
    hand_appeared_at = 0.0
    active_gesture   = ""
    last_playpause   = 0.0
    prev_fist        = None

    swipe_right_since = None;  swipe_right_used = False;  last_swipe_right = 0.0
    swipe_left_since  = None;  swipe_left_used  = False;  last_swipe_left  = 0.0

    wave_anchor_angle = None
    wave_dir          = None
    wave_reversals    = []
    last_wave         = 0.0

    # ── left hand (volume) ────────────────────────────────────────────────────
    last_lm_left          = None
    hand_last_seen_left   = 0.0
    hand_present_left     = False
    hand_appeared_at_left = 0.0
    pinching_left         = False
    pinch_started_at_left = None
    current_volume        = 50
    last_volume_set       = 0.0
    volume_last_active    = 0.0

    print("[info] running — press Q in the preview window to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[warn] dropped frame")
            continue

        now          = time.monotonic()
        timestamp_ms = int((now - start_time) * 1000)
        h, w         = frame.shape[:2]

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)

        # ── face ──────────────────────────────────────────────────────────────
        face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
        face_lm     = find_target_face(face_result)

        if face_lm is not None:
            last_face_lm = face_lm
            ear_r = eye_aspect_ratio(face_lm, RIGHT_EYE_EAR_PTS)
            ear_l = eye_aspect_ratio(face_lm, LEFT_EYE_EAR_PTS)

            # sleep
            if (ear_r + ear_l) / 2.0 < EYES_CLOSED_THRESHOLD:
                if eyes_closed_since is None:
                    eyes_closed_since = now
                elif now - eyes_closed_since >= EYES_CLOSED_SLEEP_DURATION:
                    print("[gesture] eyes closed → sleep")
                    cap.release()
                    landmarker.close()
                    face_landmarker.close()
                    cv2.destroyAllWindows()
                    subprocess.run(['osascript', '-e',
                                    'tell application "System Events" to sleep'])
                    return
            else:
                eyes_closed_since = None

            # mouth open → caps lock
            if mouth_open_ratio(face_lm) > MOUTH_OPEN_THRESHOLD:
                if mouth_open_since is None:
                    mouth_open_since    = now
                    mouth_capslock_used = False
                elif not mouth_capslock_used and now - mouth_open_since >= MOUTH_OPEN_CAPSLOCK_DURATION:
                    subprocess.run(['osascript', '-e',
                                    'tell application "System Events" to key code 57'])
                    mouth_capslock_used = True
                    center_label        = "CAPS LOCK"
                    center_label_at     = now
                    print("[gesture] mouth open → caps lock")
            else:
                mouth_open_since    = None
                mouth_capslock_used = False

            # brainrot head scroll
            if brainrot_mode:
                nose_y   = face_lm[4].y
                elapsed  = now - last_brainrot_key
                if brainrot_nose_y is None:
                    brainrot_nose_y = nose_y
                elif last_brainrot_key > 0 and elapsed < BRAINROT_COOLDOWN:
                    pass  # cooling down — wait
                else:
                    if last_brainrot_key > 0 and elapsed >= BRAINROT_COOLDOWN:
                        # cooldown just ended — adopt current position as new baseline
                        brainrot_nose_y   = nose_y
                        last_brainrot_key = 0.0
                    dy = nose_y - brainrot_nose_y
                    if dy < -BRAINROT_UP_THRESHOLD:
                        subprocess.run(['osascript', '-e',
                                        'tell application "System Events" to key code 126'])
                        last_brainrot_key = now
                    elif dy > BRAINROT_DOWN_THRESHOLD:
                        subprocess.run(['osascript', '-e',
                                        'tell application "System Events" to key code 125'])
                        last_brainrot_key = now
        else:
            eyes_closed_since   = None
            mouth_open_since    = None
            mouth_capslock_used = False
            brainrot_nose_y     = None;  last_brainrot_key = 0.0

        # ── hand detection (both hands share one landmarker call) ─────────────
        result  = landmarker.detect_for_video(mp_image, timestamp_ms)
        lm      = find_hand(result, "Right")
        lm_left = find_hand(result, "Left")

        ref = last_face_lm   # stable face reference for distance checks

        # ── right hand ────────────────────────────────────────────────────────
        if lm is None:
            if hand_present:
                hand_present   = False
                active_gesture = ""
            prev_fist         = None
            wave_anchor_angle = None
            wave_dir          = None
            wave_reversals    = []
            swipe_right_since = None;  swipe_right_used = False
            swipe_left_since  = None;  swipe_left_used  = False
        else:
            last_lm        = lm
            hand_last_seen = now
            if not hand_present:
                hand_present     = True
                hand_appeared_at = now
            in_lockout     = (now - hand_appeared_at) < HAND_APPEAR_LOCKOUT
            in_active_zone = (face_hand_dist(lm, ref) >= FACE_HAND_MIN_DIST
                              if ref is not None else True)

            # fist → play/pause
            curr_fist = is_fist(lm)
            if (in_active_zone and not in_lockout and active_gesture == ""
                    and prev_fist is not None and curr_fist != prev_fist
                    and now - last_playpause >= PLAYPAUSE_COOLDOWN):
                subprocess.run(['osascript', '-e',
                                'tell application "Shortcuts Events" to run shortcut "playpause"'])
                center_label    = "PLAY / PAUSE"
                center_label_at = now
                last_playpause  = now
                active_gesture  = "playpause"
                print(f"[gesture] fist {'closed' if curr_fist else 'open'} → play/pause")
            prev_fist = curr_fist

            # wave → toggle brainrot
            angle = math.atan2(lm[9].y - lm[0].y, lm[9].x - lm[0].x)
            if wave_anchor_angle is None:
                wave_anchor_angle = angle
            else:
                delta = angle - wave_anchor_angle
                if wave_dir is None:
                    if abs(delta) >= WAVE_MIN_ROTATION:
                        wave_dir = 1 if delta > 0 else -1;  wave_anchor_angle = angle
                elif wave_dir > 0 and delta < -WAVE_MIN_ROTATION:
                    wave_reversals.append(now);  wave_dir = -1;  wave_anchor_angle = angle
                elif wave_dir < 0 and delta > WAVE_MIN_ROTATION:
                    wave_reversals.append(now);  wave_dir =  1;  wave_anchor_angle = angle
            wave_reversals = [t for t in wave_reversals if now - t <= WAVE_WINDOW]
            if len(wave_reversals) >= WAVE_REVERSALS_NEEDED and now - last_wave >= WAVE_COOLDOWN:
                brainrot_mode     = not brainrot_mode
                brainrot_nose_y   = None
                last_brainrot_key = 0.0
                last_wave         = now
                wave_reversals    = []
                wave_anchor_angle = None
                wave_dir          = None
                center_label      = "BRAINROT ON" if brainrot_mode else "BRAINROT OFF"
                center_label_at   = now
                print(f"[gesture] wave → brainrot {'ON' if brainrot_mode else 'OFF'}")

            # swipe right — pinky folded, index/middle/ring extended
            if is_swipe_right_pose(lm) and in_active_zone and not in_lockout:
                if swipe_right_since is None:
                    swipe_right_since = now;  swipe_right_used = False
                elif (not swipe_right_used
                        and now - swipe_right_since >= SWIPE_HOLD_DURATION
                        and now - last_swipe_right  >= SWIPE_COOLDOWN):
                    subprocess.run(['osascript', '-e',
                                    'tell application "System Events" to key code 124 using control down'])
                    swipe_right_at    = now
                    last_swipe_right  = now
                    swipe_right_used  = True
                    print("[gesture] pinky fold → swipe right")
            else:
                swipe_right_since = None;  swipe_right_used = False

            # swipe left — index folded, middle/ring/pinky extended
            if is_swipe_left_pose(lm) and in_active_zone and not in_lockout:
                if swipe_left_since is None:
                    swipe_left_since = now;  swipe_left_used = False
                elif (not swipe_left_used
                        and now - swipe_left_since >= SWIPE_HOLD_DURATION
                        and now - last_swipe_left  >= SWIPE_COOLDOWN):
                    subprocess.run(['osascript', '-e',
                                    'tell application "System Events" to key code 123 using control down'])
                    swipe_left_at    = now
                    last_swipe_left  = now
                    swipe_left_used  = True
                    print("[gesture] index fold → swipe left")
            else:
                swipe_left_since = None;  swipe_left_used = False

        # cooldown release
        if active_gesture == "playpause" and now - last_playpause >= PLAYPAUSE_COOLDOWN:
            active_gesture = ""

        # ── left hand (volume) ────────────────────────────────────────────────
        if lm_left is None:
            hand_present_left     = False
            pinching_left         = False
            pinch_started_at_left = None
        else:
            last_lm_left        = lm_left
            hand_last_seen_left = now
            if not hand_present_left:
                hand_present_left     = True
                hand_appeared_at_left = now
            in_lockout_left = (now - hand_appeared_at_left) < HAND_APPEAR_LOCKOUT
            in_active_left  = (face_hand_dist(lm_left, ref) >= FACE_HAND_MIN_DIST
                               if ref is not None else True)

            pinching_left = is_pinching(lm_left)
            if pinching_left and in_active_left and not in_lockout_left:
                if pinch_started_at_left is None:
                    pinch_started_at_left = now
                elif now - pinch_started_at_left >= PINCH_VOLUME_DELAY:
                    volume_last_active = now
                    current_volume     = max(0, min(100, int((1.0 - lm_left[8].y) * 100)))
                    if now - last_volume_set >= VOLUME_UPDATE_INTERVAL:
                        subprocess.run(['osascript', '-e',
                                        f'set volume output volume {current_volume}'])
                        last_volume_set = now
            else:
                pinch_started_at_left = None

        # ── draw ──────────────────────────────────────────────────────────────
        if last_face_lm is not None:
            draw_face_landmarks(frame, last_face_lm, h, w)

        for lm_draw, seen_at in ((last_lm, hand_last_seen), (last_lm_left, hand_last_seen_left)):
            if lm_draw is not None and seen_at > 0:
                elapsed = now - seen_at
                if elapsed < HAND_FADE_DELAY + HAND_FADE_DURATION:
                    alpha = 1.0 - max(0.0, (elapsed - HAND_FADE_DELAY) / HAND_FADE_DURATION)
                    draw_landmarks(frame, lm_draw, h, w, alpha)

        vol_elapsed = now - volume_last_active
        if vol_elapsed < VOLUME_FADE_DURATION:
            draw_volume_indicator(frame, current_volume,
                                  1.0 - vol_elapsed / VOLUME_FADE_DURATION)

        in_lockout_hud = hand_present and (now - hand_appeared_at) < HAND_APPEAR_LOCKOUT
        draw_hud(frame, now,
                 active_gesture, in_lockout_hud, hand_present,
                 brainrot_mode, swipe_left_at, swipe_right_at,
                 center_label, center_label_at)

        cv2.imshow("Gesture Controls", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[info] quit")
            break

    cap.release()
    landmarker.close()
    face_landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
