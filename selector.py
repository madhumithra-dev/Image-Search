"""
selector.py
───────────
OpenCV-based interactive window for pausing a video stream and selecting
a region of interest (ROI) containing a person's face.

Controls
--------
  SPACE   → pause / resume
  S       → take snapshot of current frame (opens ROI selector)
  Q / ESC → quit
  ENTER   → confirm selection (when ROI selector is open)
  C       → cancel selection

Returns the selected face crop as a NumPy array (BGR) ready for downstream use.
"""

import cv2
import numpy as np
from pathlib import Path


# Overlay style constants
OVERLAY_BG      = (15, 15, 20)
ACCENT_COLOR    = (0, 200, 120)   # green
PAUSE_COLOR     = (50, 180, 255)  # amber
TEXT_COLOR      = (220, 220, 220)
FONT            = cv2.FONT_HERSHEY_SIMPLEX


def run_selector(cap, source_label: str = "") -> np.ndarray | None:
    """
    Open an interactive OpenCV window for the given VideoCapture.
    User pauses the stream, draws a box, and confirms the face crop.

    Returns
    -------
    np.ndarray | None
        The selected face crop (BGR), or None if the user quit without selecting.
    """
    paused      = False
    current_frame = None
    selected_crop = None

    window = "Face Search  |  SPACE=pause  S=select  Q=quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended or cannot read frame.")
                break
            current_frame = frame.copy()

        # Draw status bar on a copy so we never modify the clean frame
        display = _draw_status_bar(current_frame.copy(), paused, source_label)
        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):   # Q or ESC
            break

        elif key == ord(" "):       # SPACE — toggle pause
            paused = not paused

        elif key == ord("s"):       # S — open ROI selector on current frame
            if current_frame is None:
                continue
            paused = True
            crop = _select_roi(current_frame, window)
            if crop is not None:
                selected_crop = crop
                break   # got a selection — exit the viewer

    cv2.destroyAllWindows()
    return selected_crop


def run_selector_image(frame: np.ndarray) -> np.ndarray | None:
    """
    For static image inputs — open the ROI selector immediately (no playback).
    """
    window = "Face Search  |  Draw box then ENTER to confirm, C to cancel"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)

    crop = _select_roi(frame, window)
    cv2.destroyAllWindows()
    return crop


# ── Internal helpers ──────────────────────────────────────────────────────────

def _select_roi(frame: np.ndarray, window_name: str) -> np.ndarray | None:
    """
    Display frame and let user draw a rectangle with the mouse.
    Returns the cropped region or None if cancelled.
    """
    instructions = frame.copy()
    _draw_text(
        instructions,
        "Draw a box around the face  |  ENTER=confirm  C=cancel",
        (10, 30), scale=0.7, color=ACCENT_COLOR, thickness=2
    )
    cv2.imshow(window_name, instructions)

    roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
    x, y, w, h = roi

    if w < 10 or h < 10:
        print("    Selection too small — cancelled.")
        return None

    crop = frame[y:y+h, x:x+w]
    _show_crop_preview(crop)
    return crop


def _show_crop_preview(crop: np.ndarray):
    """Flash the cropped region in a small preview window briefly."""
    preview = cv2.resize(crop, (300, 300))
    cv2.imshow("Selected Face (searching...)", preview)
    cv2.waitKey(800)
    cv2.destroyWindow("Selected Face (searching...)")


def _draw_status_bar(frame: np.ndarray, paused: bool, label: str) -> np.ndarray:
    """Draw a semi-transparent status bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    bar_h = 44

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), OVERLAY_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    status = "⏸  PAUSED" if paused else "▶  LIVE"
    color  = PAUSE_COLOR if paused else ACCENT_COLOR

    _draw_text(frame, status, (12, h - 14), scale=0.65, color=color, thickness=2)

    if label:
        _draw_text(frame, label, (160, h - 14), scale=0.55, color=TEXT_COLOR, thickness=1)

    hint = "SPACE=pause  S=snapshot & select  Q=quit"
    tw, _ = cv2.getTextSize(hint, FONT, 0.5, 1)[0], None
    _draw_text(frame, hint, (w - 400, h - 14), scale=0.5, color=(140, 140, 140), thickness=1)

    return frame


def _draw_text(img, text, pos, scale=0.6, color=(255, 255, 255), thickness=1):
    cv2.putText(img, text, pos, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, FONT, scale, color,    thickness,     cv2.LINE_AA)


def save_crop(crop: np.ndarray, path: str = "face_crop.jpg") -> str:
    """Save the face crop to disk and return the path."""
    cv2.imwrite(path, crop)
    print(f"    Saved crop → {path}")
    return path
