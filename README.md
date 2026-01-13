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
 - Sliding-window: overlapped short windows (e.g., 0.5s window, 0.1s hop) producing a high-resolution time series suitable for ECG-like visualization.
- Post-processing: low-pass filtering (Butterworth) and Savitzky-Golay smoothing are applied to create smooth ECG-like traces.

### Valence (definition & interpretation)

- **Definition:** Valence is the emotional polarity dimension that indicates how pleasant/positive or unpleasant/negative an utterance sounds. The notebook plots a continuous valence trace over time for each speaker.
- **How it's obtained:** The notebook runs a pretrained wav2vec2 emotion model on overlapped short audio windows. For each window the model returns a continuous `[valence, arousal]` prediction; we extract the valence component, then apply the optional low-pass filtering and smoothing before saving it to `speakers[<id>].v` (raw per-window outputs are available in `logits_windows`/`meta`).
- **Interpretation:** Higher valence values indicate more positive/pleasant vocal affect (e.g., happiness, pleasantness); lower values indicate more negative/unpleasant affect (e.g., sadness, anger); values near zero are neutral or emotionally ambiguous.
- **Scale & categorization:** Numeric range and calibration depend on the model and preprocessing. Check `meta` and `logits_windows` in `sentiment_graph_data.json` for the model-scale. If you need simple categorical labels, a common approach is to map valence>0 → positive, valence≈0 → neutral, valence<0 → negative, but you should calibrate thresholds for your data and model.

### Arousal (definition & interpretation)

- **Definition:** Arousal (activation) measures the emotional intensity or energy level of an utterance — how activated/excited versus calm/suppressed the voice sounds.
- **How it's obtained:** The pretrained wav2vec2 emotion model returns a continuous `[valence, arousal]` prediction for each analysis window. The arousal component is the second value; per-window raw outputs are available in `logits_windows` and can be saved per-speaker (for example as `speakers[<id>].a`) if desired. By default the notebook focuses on saving `speakers[<id>].v` (valence) while retaining raw logits for reproducibility.
- **Interpretation:** Higher arousal indicates increased intensity or activation (e.g., excitement, agitation, anger); lower arousal indicates low-energy or calm states (e.g., relaxed, sleepy, subdued).
- **Why we don't plot it as the main trace:** Arousal describes intensity, not emotional polarity — it doesn't tell you whether the emotion is positive or negative. Plotting a single ECG-like trace for arousal alone would show how energetic the speech is but not what kind of affect it represents. For clear polarity visualization we plot valence; arousal is preserved in the JSON (or can be exported) for combined analyses (e.g., dual-axis plots, color/opacity overlays, or 2D valence–arousal scatter plots).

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


Contact
- Open an issue or PR on the repository if something needs improvement.
