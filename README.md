# Face Blur for Videos

A simple Python script to blur faces in a video (`.mov`, `.mp4`, etc.) using OpenCV Haar cascades. Optionally preserves the original audio (requires ffmpeg).

## Quick start (macOS, zsh)

1) Create/activate a Python environment (optional but recommended):

```zsh
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```zsh
pip install -r requirements.txt
```

3) (Optional) Install ffmpeg to preserve audio:

```zsh
brew install ffmpeg
```

4) Run the script:

```zsh
python blur_faces.py /path/to/input.mov --keep-audio
```

By default, the output will be written next to your working directory as `<input_basename>_blurred.mp4`.

## Usage

```zsh
python blur_faces.py INPUT [options]
```

Key options:
- `-o, --output PATH` — Output video path (default: `<basename>_blurred.mp4`).
- `--keep-audio` — Try to preserve the original audio using ffmpeg.
- `--shape rectangle|ellipse` — Blur shape within each detected face (default: rectangle).
- `--blur-k FLOAT` — Blur kernel size as a fraction of face width (0.05–0.5, default: 0.25).
- `--hold-misses N` — If a frame has no detections, keep blurring the last boxes for N frames (default: 5).
- `--expand-pct P` — Expand detected boxes by P on each side to reduce flicker (default: 0.15).
- `--rotate 0|90|180|270` — Rotate frames before processing (helpful for rotated `.mov` files).
- `--show` — Preview while processing; press `q` to quit.
- `--max-frames N` — Process only the first N frames (debug/quick test).

Example:

```zsh
python blur_faces.py input.mov -o output_blurred.mp4 --keep-audio --shape ellipse --blur-k 0.3 --hold-misses 8 --expand-pct 0.2
```

## Notes and tips

- The script uses OpenCV's built-in Haar cascade (`haarcascade_frontalface_default.xml`). This works best for clear, frontal faces. For tougher conditions (angles, occlusions), consider switching to a DNN-based detector (future enhancement).
- If your output looks rotated or sideways, try `--rotate 90` (or 180/270) to correct orientation.
- If `--keep-audio` is set but ffmpeg is not available, the script will produce a video-only output and let you know.
- Output defaults to H.264-compatible in an MP4 container for broad playback compatibility. If you specify a `.mov` output, the script will try `avc1` for that container; if it fails on your system, prefer `.mp4`.

## Troubleshooting

- "Import could not be resolved (cv2/numpy)": install dependencies with `pip install -r requirements.txt` and ensure your virtual environment is activated.
- Writer failed to open: try using an `.mp4` output, and ensure you have proper codec support. On macOS, `.mp4` generally works well.
- No faces detected: try lowering `--scale-factor` slightly (e.g., 1.05) or reducing `--min-size`.
- If your project path contains special characters like `?` or `*`, OpenCV may fail to load the Haar cascade. The script now auto-copies the cascade to a safe temporary path. If you still hit errors, consider moving the project to a path without these characters.

### Use the latest Python

If you want to use the latest Python instead of 3.11:

```zsh
brew install python@3.13
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then in VS Code, select the interpreter: Command Palette → "Python: Select Interpreter" → choose the `.venv` based on Python 3.13.

## License

MIT
