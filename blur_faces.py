#!/usr/bin/env python3
"""
Blur faces in a video (.mov, .mp4, etc.) using OpenCV Haar cascades.
Optionally preserves original audio using ffmpeg if available.

Usage (basic):
  python blur_faces.py input.mov

See README.md for more examples and options.
"""
import argparse
import os
import sys
import shutil
import subprocess
import time
import tempfile
from typing import Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blur faces in a video using OpenCV's Haar cascades"
    )
    parser.add_argument("input", help="Path to input video file (.mov, .mp4, etc.)")
    parser.add_argument(
        "-o",
        "--output",
        help=(
            "Path to output video. Default: <input_basename>_blurred.mp4 (video only, or audio preserved if --keep-audio and ffmpeg is available)"
        ),
    )
    parser.add_argument(
        "--shape",
        choices=["rectangle", "ellipse"],
        default="rectangle",
        help="Mask shape to blur within (default: rectangle)",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.1,
        help="Haar cascade scaleFactor (default: 1.1)",
    )
    parser.add_argument(
        "--min-neighbors",
        type=int,
        default=5,
        help="Haar cascade minNeighbors (default: 5)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=30,
        help="Minimum face size in pixels (default: 30)",
    )
    parser.add_argument(
        "--hold-misses",
        type=int,
        default=5,
        help="If a frame has no detections, keep blurring the last detected boxes for N frames (default: 5)",
    )
    parser.add_argument(
        "--blur-k",
        type=float,
        default=0.25,
        help="Blur kernel size as fraction of face width (0.05-0.5, default: 0.25)",
    )
    parser.add_argument(
        "--expand-pct",
        type=float,
        default=0.15,
        help="Expand detected face box by this fraction on each side to reduce flicker (default: 0.15)",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotate input frames in degrees before processing (default: 0)",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Attempt to preserve original audio via ffmpeg if available",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Preview while processing (press 'q' to quit early)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Process only the first N frames (0 = all)",
    )
    return parser.parse_args()


def ensure_output_path(input_path: str, output_path: str | None) -> str:
    if output_path:
        return output_path
    base, _ = os.path.splitext(os.path.basename(input_path))
    # Default to mp4 container for broad compatibility
    return os.path.join(os.getcwd(), f"{base}_blurred.mp4")


def get_writer_fourcc(out_path: str) -> int:
    ext = os.path.splitext(out_path)[1].lower()
    # 'mp4v' tends to work well for .mp4; for .mov try 'avc1' if available, else fallback
    if ext == ".mov":
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        if fourcc == 0:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return fourcc
    return cv2.VideoWriter_fourcc(*"mp4v")


def odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def compute_kernel(face_w: int, frac: float) -> int:
    frac = max(0.05, min(0.5, frac))
    k = int(face_w * frac)
    k = max(15, k)
    return odd(k)


def rotate_frame(frame: np.ndarray, deg: int) -> np.ndarray:
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def blur_roi_inplace(frame: np.ndarray, x: int, y: int, w: int, h: int, shape: str, k: int) -> None:
    roi = frame[y:y+h, x:x+w]
    blurred = cv2.GaussianBlur(roi, (k, k), 0)
    if shape == "rectangle":
        frame[y:y+h, x:x+w] = blurred
        return
    # ellipse mask blending
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    axes = (w // 2, h // 2)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, thickness=-1)
    mask3 = cv2.merge([mask, mask, mask])
    np.copyto(roi, np.where(mask3 == 255, blurred, roi))


def expand_and_clamp_box(
    x: int, y: int, w: int, h: int, frame_w: int, frame_h: int, expand_pct: float
) -> tuple[int, int, int, int]:
    expand_pct = max(0.0, min(0.5, float(expand_pct)))
    dx = int(w * expand_pct)
    dy = int(h * expand_pct)
    nx = max(0, x - dx)
    ny = max(0, y - dy)
    nw = min(frame_w - nx, w + 2 * dx)
    nh = min(frame_h - ny, h + 2 * dy)
    return nx, ny, nw, nh


def mux_audio_with_ffmpeg(video_no_audio: str, input_src: str, output_path: str) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[info] ffmpeg not found on PATH; output will be video-only. Install ffmpeg to preserve audio.")
        try:
            os.replace(video_no_audio, output_path)
        except Exception as e:
            print(f"[error] Failed to finalize output: {e}")
            return False
        return True

    # First attempt: take video from processed file and audio from original; transcode audio to AAC for compatibility
    cmd1 = [
        ffmpeg,
        "-y",
        "-i",
        video_no_audio,
        "-i",
        input_src,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        output_path,
    ]
    proc = subprocess.run(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode == 0 and os.path.exists(output_path):
        os.remove(video_no_audio)
        return True

    # Fallback: just write the processed video (keep as-is)
    print("[warn] Couldn't mux audio with ffmpeg (maybe no audio track in source?). Writing video-only output.")
    try:
        if os.path.exists(output_path):
            os.remove(output_path)
        os.replace(video_no_audio, output_path)
        return True
    except Exception as e:
        print(f"[error] Failed to finalize output: {e}")
        return False


def _find_haar_cascade() -> str | None:
    """Return absolute path to haarcascade_frontalface_default.xml or None if not found."""
    # Preferred: cv2.data.haarcascades
    try:
        base = getattr(cv2.data, "haarcascades", None)
        if isinstance(base, str):
            p = os.path.join(base, "haarcascade_frontalface_default.xml")
            if os.path.exists(p):
                return os.path.abspath(p)
    except Exception:
        pass

    # Fallback: try relative to the cv2 package location
    try:
        cv2_dir = os.path.dirname(cv2.__file__)
        candidates = [
            os.path.join(cv2_dir, "data", "haarcascades", "haarcascade_frontalface_default.xml"),
            os.path.join(cv2_dir, "data", "haarcascade_frontalface_default.xml"),
            os.path.join(os.path.dirname(cv2_dir), "data", "haarcascades", "haarcascade_frontalface_default.xml"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return os.path.abspath(p)
    except Exception:
        pass
    return None


def _needs_safe_copy(path: str) -> bool:
    # OpenCV FileStorage may choke on wildcard-like characters in the path on some builds
    # Keep it conservative and sanitize for '?', '*', '[' and ']'
    return any(ch in path for ch in ("?", "*", "[", "]"))


def _copy_to_safe_tmp(path: str) -> str | None:
    try:
        tmpdir = tempfile.gettempdir()
        safe_name = "haarcascade_frontalface_default.xml"
        # Make it unique per run to avoid races
        dst = os.path.join(tmpdir, f"{int(time.time())}_{os.getpid()}_{safe_name}")
        shutil.copyfile(path, dst)
        return dst
    except Exception as e:
        print(f"[warn] Failed to copy cascade to a safe temp path: {e}")
        return None


def main() -> int:
    args = parse_args()

    if not os.path.isfile(args.input):
        print(f"[error] Input file not found: {args.input}")
        return 2

    out_path = ensure_output_path(args.input, args.output)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"[error] Could not open video: {args.input}")
        return 2

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Adjust output dimensions if rotation swaps orientation
    out_w, out_h = (height, width) if args.rotate in (90, 270) else (width, height)

    fourcc = get_writer_fourcc(out_path)

    # If keeping audio, write to a temp file first (video-only), then mux
    tmp_out = out_path
    if args.keep_audio:
        base, ext = os.path.splitext(out_path)
        tmp_out = base + "__video_only" + (ext or ".mp4")

    writer = cv2.VideoWriter(tmp_out, fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        print("[error] Failed to open video writer. Try changing output extension to .mp4 or removing --keep-audio.")
        cap.release()
        return 2

    cascade_path = _find_haar_cascade()
    if not cascade_path:
        print("[error] Could not locate Haar cascade file (haarcascade_frontalface_default.xml). Is OpenCV installed correctly?")
        cap.release()
        writer.release()
        return 2

    # If cascade path contains characters that might break OpenCV's FileStorage, copy to a safe tmp path.
    load_path = cascade_path
    if _needs_safe_copy(cascade_path):
        tmp_path = _copy_to_safe_tmp(cascade_path)
        if tmp_path:
            load_path = tmp_path

    face_cascade = cv2.CascadeClassifier(load_path)
    if face_cascade.empty():
        print(f"[error] Could not load Haar cascade for face detection from: {load_path}")
        cap.release()
        writer.release()
        return 2

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    processed = 0
    last_log = time.time()
    log_every_s = 1.0
    # Keep last detected faces to reduce flicker when detection momentarily fails
    last_faces: list[tuple[int, int, int, int]] = []
    miss_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if args.rotate:
                frame = rotate_frame(frame, args.rotate)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=args.scale_factor,
                minNeighbors=args.min_neighbors,
                minSize=(args.min_size, args.min_size),
            )
            faces_to_blur: list[tuple[int, int, int, int]] = []
            if len(faces) > 0:
                # Update last known faces
                last_faces = [tuple(map(int, f)) for f in faces]
                miss_count = 0
                faces_to_blur = last_faces
            else:
                if last_faces and miss_count < args.hold_misses:
                    faces_to_blur = last_faces
                    miss_count += 1
                else:
                    faces_to_blur = []

            fh, fw = frame.shape[:2]
            for (x, y, w, h) in faces_to_blur:
                x, y, w, h = expand_and_clamp_box(x, y, w, h, fw, fh, args.expand_pct)
                k = compute_kernel(w, args.blur_k)
                blur_roi_inplace(frame, x, y, w, h, args.shape, k)

            writer.write(frame)
            processed += 1

            # Preview handling
            if args.show:
                cv2.imshow("Blurring faces (press 'q' to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[info] Stopped early by user.")
                    break

            # Periodic progress log
            now = time.time()
            if now - last_log >= log_every_s:
                if total_frames > 0:
                    pct = processed / total_frames * 100.0
                    print(f"[info] Processed {processed}/{total_frames} frames ({pct:.1f}%)")
                else:
                    print(f"[info] Processed {processed} frames")
                last_log = now

            if args.max_frames and processed >= args.max_frames:
                print("[info] Reached max-frames limit, stopping.")
                break
    finally:
        cap.release()
        writer.release()
        if args.show:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    # If requested, attempt to mux original audio
    if args.keep_audio:
        ok = mux_audio_with_ffmpeg(tmp_out, args.input, out_path)
        if not ok:
            return 2
    else:
        print(f"[info] Wrote video to: {out_path}")

    print("[done] Face blurring complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
