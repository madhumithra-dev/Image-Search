"""
main.py
───────
Face identification pipeline using Google Lens + Claude summarization.
Integrates with the existing input_handler and selector modules.

Usage
-----
  python main.py 0                            # webcam
  python main.py video.mp4                    # local video
  python main.py photo.jpg                    # local image
  python main.py rtsp://192.168.1.10/stream   # RTSP
  python main.py "https://youtu.be/xxx"       # YouTube
  python main.py --debug video.mp4            # show browser window too
"""

import sys
import asyncio
import argparse
import cv2

from input_handler import InputSource
from selector import run_selector, run_selector_image, save_crop
from google_lens import run as lens_search


def main():
    parser = argparse.ArgumentParser(description="Face Search via Google Lens")
    parser.add_argument("source", nargs="?", help="Input source")
    parser.add_argument("--debug", action="store_true", help="Show Playwright browser")
    args = parser.parse_args()

    source_str = args.source
    if not source_str:
        print("\n Face Search — Google Lens + Claude")
        print(" ───────────────────────────────────")
        print("  webcam / 0 / 1        → webcam")
        print("  video.mp4             → local video")
        print("  photo.jpg             → local image")
        print("  rtsp://...            → IP camera")
        print("  https://youtu.be/...  → YouTube")
        print()
        source_str = input(" Enter source: ").strip()
        if not source_str:
            sys.exit(0)

    # ── Resolve input source ──────────────────────────────────────────────
    print(f"\n Resolving: '{source_str}'")
    try:
        src = InputSource.from_string(source_str)
    except ValueError as e:
        print(f" Error: {e}")
        sys.exit(1)

    print(f" Type  : {src.kind}")
    print(f" Label : {src.label}\n")

    # ── Get face crop ─────────────────────────────────────────────────────
    crop = None

    if src.is_image:
        frame = src.get_frame()
        print(" Draw a box around the face in the window.")
        crop = run_selector_image(frame)
    else:
        print(" SPACE=pause  S=select face  Q=quit")
        cap = src.open()
        try:
            crop = run_selector(cap, source_label=src.label)
        finally:
            cap.release()

    if crop is None:
        print("\n No selection made.")
        return

    # ── Save crop and run Google Lens ─────────────────────────────────────
    crop_path = save_crop(crop, "face_crop.jpg")
    print()

    output = asyncio.run(lens_search(crop_path, debug=args.debug))

    # ── Show result overlay ───────────────────────────────────────────────
    if output.get("results"):
        top = output["results"][0]
        _show_overlay(crop, top.get("title", "Unknown"), output.get("summary", ""))


def _show_overlay(crop, title: str, summary: str):
    display = cv2.resize(crop, (420, 420))
    h, w = display.shape[:2]

    overlay = display.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (10, 10, 15), -1)
    cv2.addWeighted(overlay, 0.85, display, 0.15, 0, display)

    # Title line
    short_title = title[:45] + "..." if len(title) > 45 else title
    cv2.putText(display, short_title, (10, h - 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(display, short_title, (10, h - 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 210, 130), 2, cv2.LINE_AA)

    # Summary first line
    first_line = summary.split("\n")[0][:55] if summary else ""
    cv2.putText(display, first_line, (10, h - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(display, first_line, (10, h - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)

    cv2.imshow("Result  (any key to close)", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
