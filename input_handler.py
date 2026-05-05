"""
input_handler.py
────────────────
Resolves any supported input source into an OpenCV VideoCapture or a single
frame, so the rest of the pipeline never needs to know where the image came from.

Supported sources
-----------------
  webcam      → integer index or "webcam" / "cam"         e.g. 0, "webcam"
  local file  → path to video or image on disk            e.g. "video.mp4", "photo.jpg"
  RTSP        → rtsp:// URL (IP cameras, NVRs)            e.g. "rtsp://192.168.1.10/stream"
  RTMP        → rtmp:// URL (streaming servers)           e.g. "rtmp://live.example.com/app/key"
  HLS         → http/https .m3u8 URL                      e.g. "https://example.com/stream.m3u8"
  YouTube     → any youtube.com / youtu.be URL            e.g. "https://youtube.com/watch?v=..."
  direct URL  → any direct http/https video/image URL     e.g. "https://example.com/clip.mp4"
"""

import re
import cv2
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".ts", ".webm"}


class InputSource:
    """
    Wraps any input type into a unified interface.

    Usage
    -----
        src = InputSource.from_string("rtsp://192.168.1.10/stream1")
        src = InputSource.from_string("https://youtube.com/watch?v=xxx")
        src = InputSource.from_string("0")          # webcam index
        src = InputSource.from_string("video.mp4")

        if src.is_image:
            frame = src.get_frame()
        else:
            cap = src.open()
            while cap.isOpened():
                ret, frame = cap.read()
                ...
            cap.release()
    """

    def __init__(self, kind: str, target, label: str):
        self.kind   = kind      # "webcam" | "file_video" | "file_image" | "rtsp" |
                                # "rtmp"   | "hls"        | "youtube"    | "url"
        self.target = target    # the resolved OpenCV-compatible path / index
        self.label  = label     # human-readable description for UI display
        self.is_image = kind == "file_image"

    # ── Public API ────────────────────────────────────────────────────────────

    def open(self) -> cv2.VideoCapture:
        """Return an opened VideoCapture. Call .release() when done."""
        if self.is_image:
            raise TypeError("This source is a single image. Use get_frame() instead.")

        cap = cv2.VideoCapture(self.target)

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open source: {self.label}\n"
                f"  Target : {self.target}\n"
                f"  Kind   : {self.kind}"
            )

        # Reduce internal buffer to minimise latency for live streams
        if self.kind in ("rtsp", "rtmp", "hls", "youtube"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return cap

    def get_frame(self):
        """For image sources — load and return the single frame directly."""
        import cv2 as _cv2
        frame = _cv2.imread(str(self.target))
        if frame is None:
            raise RuntimeError(f"Could not read image: {self.target}")
        return frame

    # ── Factory ───────────────────────────────────────────────────────────────

    @staticmethod
    def from_string(source: str) -> "InputSource":
        """
        Auto-detect the source type from a string and return an InputSource.
        Raises ValueError for unrecognised inputs.
        """
        source = source.strip()

        # ── Webcam (integer index or keyword) ─────────────────────────────
        if source.lower() in ("webcam", "cam", "camera"):
            return InputSource("webcam", 0, "Webcam (index 0)")

        if re.fullmatch(r"\d+", source):
            idx = int(source)
            return InputSource("webcam", idx, f"Webcam (index {idx})")

        # ── RTSP ──────────────────────────────────────────────────────────
        if source.lower().startswith("rtsp://"):
            return InputSource("rtsp", source, f"RTSP stream: {source}")

        # ── RTMP ──────────────────────────────────────────────────────────
        if source.lower().startswith("rtmp://"):
            return InputSource("rtmp", source, f"RTMP stream: {source}")

        # ── HLS (m3u8) ────────────────────────────────────────────────────
        if source.lower().endswith(".m3u8") or (
            source.lower().startswith(("http://", "https://"))
            and "m3u8" in source.lower()
        ):
            return InputSource("hls", source, f"HLS stream: {source}")

        # ── YouTube ───────────────────────────────────────────────────────
        if _is_youtube(source):
            resolved = _resolve_youtube(source)
            return InputSource("youtube", resolved, f"YouTube: {source}")

        # ── Local file ────────────────────────────────────────────────────
        path = Path(source)
        if path.exists():
            ext = path.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                return InputSource("file_image", path, f"Image: {path.name}")
            if ext in VIDEO_EXTENSIONS:
                return InputSource("file_video", str(path), f"Video: {path.name}")
            # Unknown extension — let OpenCV try it as video
            return InputSource("file_video", str(path), f"File: {path.name}")

        # ── Direct HTTP/HTTPS URL ─────────────────────────────────────────
        if source.lower().startswith(("http://", "https://")):
            # Check if it looks like a direct media URL
            ext = Path(source.split("?")[0]).suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                # Download image to temp file
                tmp = _download_to_tmp(source)
                return InputSource("file_image", tmp, f"Remote image: {source}")
            # Treat as video URL (OpenCV can stream many direct video URLs)
            return InputSource("url", source, f"Direct URL: {source}")

        raise ValueError(
            f"Unrecognised source: '{source}'\n"
            f"  Supported: webcam index, local file path, rtsp://, rtmp://, "
            f"http(s)://*.m3u8, YouTube URL, direct video/image URL"
        )

    def __repr__(self):
        return f"<InputSource kind={self.kind!r} label={self.label!r}>"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_youtube(url: str) -> bool:
    return bool(re.search(
        r"(youtube\.com/watch|youtu\.be/|youtube\.com/live|youtube\.com/shorts)",
        url, re.IGNORECASE
    ))


def _resolve_youtube(url: str) -> str:
    """
    Use yt-dlp to extract the best direct video stream URL from a YouTube link.
    Returns a URL that OpenCV's VideoCapture can open directly.
    """
    try:
        import yt_dlp
    except ImportError:
        raise ImportError("yt-dlp is required for YouTube support. Run: pip install yt-dlp")

    ydl_opts = {
        "format": "best[ext=mp4]/best",   # prefer mp4, fall back to best available
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        stream_url = info.get("url") or info["formats"][-1]["url"]

    return stream_url


def _download_to_tmp(url: str) -> Path:
    """Download a remote image URL to a temp file and return its path."""
    import requests
    import tempfile

    resp = requests.get(url, timeout=15, stream=True)
    resp.raise_for_status()

    ext = Path(url.split("?")[0]).suffix or ".jpg"
    tmp = Path(tempfile.mktemp(suffix=ext))
    tmp.write_bytes(resp.content)
    return tmp
