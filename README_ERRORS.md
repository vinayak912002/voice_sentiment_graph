# Sentiment Graph — Errors and Solutions

This README collects the issues found while plotting the speaker valence signal, the root causes, fixes applied in the notebook, and recommended next steps.

## Concise Issues and Solutions

### 1) Flat / straight-line plot
1. Issue: Segment-level valence is constant per diarization segment, producing piecewise-flat traces.
2. Solution: Use sliding-window predictions (short windows with overlap) and interpolate to get a high-resolution time series.

### 2) Processor typo (`paddding=True`)
1. Issue: Misspelled keyword prevented proper padding and produced unexpected model inputs.
2. Solution: Fix the typo to `padding=True` in the `wav2vec2_emotion` function (already applied).

### 3) Model outputs near zero for many segments
1. Issue: Small logits / near-zero valence reduces visible variation after smoothing.
2. Solution: Increase input window length, check for silent audio, and inspect `outputs.logits` debug prints; adjust preprocessing if needed.

### 4) Plot flattening due to smoothing and fixed limits
1. Issue: Aggressive low-pass filtering and fixed y-limits can hide small fluctuations.
2. Solution: Reduce filter strength or Savitzky-Golay smoothing; or use the provided visibility amplifier for visualization only.

### 5) Crash when concatenating empty lists
1. Issue: `np.concatenate([])` raises an error when no segments exist for a speaker.
2. Solution: Added guards to skip concatenation and print a message when no segments are present.

### 6) RuntimeError for very short windows (model conv kernel > input)
1. Issue: Short sliding windows produce too-few samples for model convolution layers, raising RuntimeError.
2. Solution: Skip empty windows, pad very short windows to a safe minimum length, and catch RuntimeErrors so the loop continues (implemented in the notebook).

