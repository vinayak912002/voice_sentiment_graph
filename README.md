# Sentiment Graph

Project: sentiment_graph

This repository contains a Jupyter notebook (`sentiment_graph.ipynb`) that extracts per-speaker emotion valence (and arousal) from audio using a pretrained wav2vec2 model and visualizes it as an ECG-like time series for each speaker. The notebook includes debugging aids, a sliding-window mode for higher temporal resolution, and code to export JSON ready for a backend API.

Contents
- `sentiment_graph.ipynb` — main notebook to run end-to-end.
- `diarization.json` — input diarization segments used in examples.
- `sentiment_graph_data.json` — example output produced by the notebook (written by the final cell).
- `README_ERRORS.md` — collection of errors and fixes encountered while developing.
- `requirements.txt` — Python dependencies.

Requirements
- Python 3.8+
- See `requirements.txt` for a minimal list (e.g., numpy, torch, transformers, librosa, scipy, matplotlib).

Quickstart
1. Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Open the notebook and run cells sequentially (or run the full notebook in Jupyter Lab/Notebook):

```bash
jupyter lab  # or jupyter notebook
```

How it works
- The notebook loads `test.wav` (resampled to 16 kHz) and a diarization JSON describing speaker segments.
- It uses a pretrained model (`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`) to predict continuous `[valence, arousal]` per input window.
- Two modes:
  - Segment-level: one valence per diarization segment (simple, piecewise-constant plot).
  - Sliding-window: overlapped short windows (e.g., 0.5s window, 0.1s hop) producing a high-resolution time series suitable for ECG-like visualization.
- Post-processing: low-pass filtering (Butterworth) and Savitzky-Golay smoothing are applied to create smooth ECG-like traces.

Output format (for backend/frontend)
- The notebook writes `sentiment_graph_data.json` containing:
  - `meta`: metadata (model name, sampling rates, window/hop sizes, filter params)
  - `speakers`: per-speaker `t` (timestamps) and `v` (valence) arrays
  - `diarization`: original diarization list (speaker ids, start/end)
  - `logits_windows` (optional): per-window raw model outputs for reproducibility

Example JSON schema
```json
{
  "meta": {"model":"...","sr":16000,"fs_sent":25},
  "speakers": {
    "SPEAKER_01": {"t": [...], "v": [...]},
    "SPEAKER_02": {"t": [...], "v": [...]} 
  },
  "diarization": [...]
}
```

Frontend integration
- Serve the JSON from an API endpoint (e.g., `/api/sentiment/<id>`).
- In the frontend use a plotting library (Plotly, Chart.js, D3) and plot `t` vs `v` per speaker. Add interactive features: zoom, pan, tooltips with raw logits, and speaker-region overlays using diarization timestamps.
- Optionally serve a pre-rendered PNG/SVG for fallback clients.

Common issues & fixes (short)
- Flat-looking plot: caused by per-segment constants or small logits. Use sliding-window mode or increase window length.
- Processor typo: `paddding` → fixed to `padding=True` in the notebook.
- Model conv RuntimeError for short windows: very short windows are padded or skipped in sliding-window mode (notebook handles this).
- Small dynamic range hidden by smoothing: notebook includes an optional visibility amplifier for plotting only (doesn't modify saved data).

Notes & next steps
- For production, move model inference out of the notebook to a lightweight backend service and call it via a REST endpoint. Export the JSON directly from the backend after inference.
- Consider caching or downsampling long time series for efficient frontend rendering and paging/tiling for very long audio.

License
- Add your preferred license here (MIT/Apache-2.0/etc.).

Contact
- Open an issue or PR on the repository if something needs improvement.
