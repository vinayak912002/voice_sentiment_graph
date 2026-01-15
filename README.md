# Sentiment Graph - Voice Emotion Analysis

**Project:** sentiment_graph

A Python-based emotion analysis system that extracts per-speaker emotion (valence, arousal, dominance) from audio using a pretrained wav2vec2 model and visualizes it as ECG-like time series for each speaker.

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [Theory & Background](#theory--background)
3. [Model Architecture](#model-architecture)
4. [Implementation Details](#implementation-details)
5. [Output Format](#output-format)
6. [Common Issues & Solutions](#common-issues--solutions)
7. [Future Improvements](#future-improvements)

---

## Quick Start

### Installation
```bash
# Create environment
conda create -n sentiment_graph python=3.8+
conda activate sentiment_graph

# Install dependencies
pip install numpy torch transformers librosa scipy matplotlib
```

### Run Analysis
```bash
python fixed_emotion_analysis.py
```

### Files
- `fixed_emotion_analysis.py` — main script with correct model architecture
- `sentiment_graph.ipynb` — original notebook (has architecture issues)
- `diarization.json` — speaker segment timestamps (optional)
- `sentiment_graph_data.json` — output JSON for API/frontend
- `requirements.txt` — Python dependencies

---

## Theory & Background

### Russell's Circumplex Model of Affect

The model uses the **VAD (Valence-Arousal-Dominance)** dimensional model of emotion:

```
        High Arousal (Excited/Active)
                    |
        Angry  😠   |   😊  Happy
        Fearful     |       Excited
                    |
Low ────────────────┼──────────────── High
Valence             |              Valence
(Negative)          |            (Positive)
                    |
        Sad    😢   |   😌  Calm
        Bored       |       Relaxed
                    |
        Low Arousal (Calm/Passive)
```

### Three Dimensions

1. **Valence (V)**: Emotional positivity/negativity
   - **0.0 → very negative** (sad, angry, unpleasant)
   - **0.5 → neutral**
   - **1.0 → very positive** (happy, joyful, pleasant)

2. **Arousal (A)**: Emotional intensity/energy
   - **0.0 → very calm** (bored, relaxed, sleepy)
   - **0.5 → moderate**
   - **1.0 → very excited** (alert, agitated, energetic)

3. **Dominance (D)**: Sense of control
   - **0.0 → submissive** (weak, controlled, influenced)
   - **0.5 → neutral**
   - **1.0 → dominant** (powerful, in-control, influential)

### Emotion Interpretation Matrix

| Valence | Arousal | Emotion |
|---------|---------|---------|
| High (>0.6) | High (>0.6) | 😊 Happy/Excited |
| High (>0.6) | Low (<0.4) | 😌 Calm/Relaxed |
| Low (<0.4) | High (>0.6) | 😠 Angry/Fearful |
| Low (<0.4) | Low (<0.4) | 😢 Sad/Depressed |
| Mid (0.4-0.6) | High (>0.6) | 😲 Surprised/Alert |
| Mid (0.4-0.6) | Low (<0.4) | 😐 Calm/Neutral |
| Mid (0.4-0.6) | Mid (0.4-0.6) | 😐 Neutral |

---

## Model Architecture

### The Critical Issue: Wrong Model Class

**Problem:** Using standard `Wav2Vec2ForSequenceClassification` causes this error:
```
Some weights were not initialized from the model checkpoint...
You should probably TRAIN this model...
```

This happens because the audeering emotion model uses a **custom regression head** architecture that doesn't match the default classification head.

### Correct Architecture

The model consists of:

1. **Wav2Vec2 Base Model**: Pretrained feature extractor
2. **Custom Regression Head**: 
   ```python
   class RegressionHead(nn.Module):
       def __init__(self, config):
           super().__init__()
           self.dense = nn.Linear(config.hidden_size, config.hidden_size)
           self.dropout = nn.Dropout(config.final_dropout)
           self.out_proj = nn.Linear(config.hidden_size, config.num_labels)
   
       def forward(self, features, **kwargs):
           x = features
           x = self.dropout(x)
           x = self.dense(x)
           x = torch.tanh(x)  # Tanh activation for 0-1 output
           x = self.dropout(x)
           x = self.out_proj(x)
           return x
   ```

3. **Full Model Wrapper**:
   ```python
   class EmotionModel(Wav2Vec2PreTrainedModel):
       def __init__(self, config):
           super().__init__(config)
           self.wav2vec2 = Wav2Vec2Model(config)
           self.classifier = RegressionHead(config)
   
       def forward(self, input_values):
           outputs = self.wav2vec2(input_values)
           hidden_states = outputs[0]
           hidden_states = torch.mean(hidden_states, dim=1)  # Pool over time
           logits = self.classifier(hidden_states)
           return logits
   ```

### Model Details

- **Model:** `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`
- **Training Dataset:** MSP-Podcast (emotional speech corpus)
- **Output:** 3 values [arousal, dominance, valence] in range 0-1
- **Note:** Output order is **[arousal, dominance, valence]**, not [valence, arousal, dominance]!

---

## Implementation Details

### Audio Preprocessing

```python
# Load and resample to 16kHz (model requirement)
audio, sr = librosa.load("audio.wav")
audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
sr = 16000
```

### Sliding Window Analysis

**Why sliding windows?**
- Short clips (<2s) don't provide enough prosodic context
- Model needs speech patterns that develop over time
- Sliding windows create high-resolution time series

**Parameters:**
```python
win_s = 1.5    # Window size in seconds (1.5-3.0 recommended)
hop_s = 0.5    # Hop size in seconds (0.3-0.5 recommended)
```

**Trade-offs:**
- **Larger window** (2-3s): More context, better accuracy, lower time resolution
- **Smaller window** (1-1.5s): Higher time resolution, may miss long patterns
- **Smaller hop** (0.1-0.3s): Smoother curves, more computation
- **Larger hop** (0.5-1.0s): Faster processing, more discrete

### Emotion Prediction Function

```python
def wav2vec2_emotion(audio_segment, sr):
    """Get VAD predictions from audio segment."""
    inputs = processor(
        audio_segment,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True
    )
    
    with torch.no_grad():
        logits = model(inputs.input_values)
    
    emotion = logits.squeeze().cpu().numpy()
    
    # IMPORTANT: Model outputs [arousal, dominance, valence]
    arousal = float(emotion[0])
    dominance = float(emotion[1])
    valence = float(emotion[2])
    
    return valence, arousal, dominance
```

### Processing Pipeline

1. **Load Audio** → resample to 16kHz
2. **Segment Audio** → sliding windows or diarization segments
3. **Extract Features** → wav2vec2 feature extraction
4. **Predict Emotions** → regression head outputs VAD
5. **Interpolate** → create continuous time series
6. **Smooth** (optional) → filters for visualization
7. **Export** → JSON format for API/frontend

### Smoothing (Optional)

**⚠️ Warning:** Over-smoothing can hide real emotion variations!

```python
from scipy.signal import butter, filtfilt, savgol_filter

# Light low-pass filter (emotional inertia)
b, a = butter(2, 0.4)  # Don't use <0.2, too aggressive
v_smooth = filtfilt(b, a, v_raw)

# Savitzky-Golay smoothing (shape-preserving)
window_len = 11  # Small window (0.44s at 25Hz)
v_smooth = savgol_filter(v_smooth, window_len, 3)
```

**Recommendations:**
- For **analysis**: Use raw values, minimal smoothing
- For **visualization**: Light smoothing for cleaner plots
- For **very short audio** (<5s): Skip smoothing entirely

---

## Output Format

### JSON Schema

```json
{
  "meta": {
    "model": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
    "sr": 16000,
    "fs_sent": 25,
    "win_s": 1.5,
    "hop_s": 0.5,
    "filter": {
      "butter_Wn": 0.4,
      "savgol_window": 11,
      "savgol_poly": 3
    }
  },
  "speakers": {
    "SPEAKER_01": {
      "t": [0.0, 0.04, 0.08, ...],
      "v": [0.523, 0.531, 0.545, ...],
      "a": [0.612, 0.608, 0.615, ...],
      "d": [0.445, 0.448, 0.441, ...]
    },
    "SPEAKER_02": {
      "t": [...],
      "v": [...],
      "a": [...],
      "d": [...]
    }
  },
  "diarization": [
    {
      "speaker": "SPEAKER_01",
      "start_time": 0.0,
      "end_time": 5.2
    }
  ],
  "logits_windows": [
    {
      "time": 1.0,
      "speaker": "SPEAKER_01",
      "arousal": 0.612,
      "dominance": 0.445,
      "valence": 0.523
    }
  ]
}
```

### Frontend Integration

**Using Plotly (Recommended):**
```javascript
// Fetch data
const data = await fetch('/api/sentiment/recording_123').then(r => r.json());

// Plot valence
const trace = {
  x: data.speakers.SPEAKER_01.t,
  y: data.speakers.SPEAKER_01.v,
  type: 'scatter',
  mode: 'lines',
  name: 'Valence'
};

Plotly.newPlot('emotion-chart', [trace], {
  title: 'Voice Sentiment Analysis',
  xaxis: {title: 'Time (seconds)'},
  yaxis: {title: 'Valence (0=negative, 1=positive)', range: [0, 1]}
});
```

**Interactive Features:**
- Zoom/pan timeline
- Hover tooltips showing exact VAD values
- Speaker region highlighting from diarization
- Toggle valence/arousal/dominance traces
- Emotion label annotations

---

## Common Issues & Solutions

### Issue 1: All Emotions Show as Neutral

**Symptoms:**
```
Valence:   -0.021
Arousal:   +0.008
Interpretation: 😐 Neutral/Mixed
```

**Cause:** Using wrong model architecture (standard `Wav2Vec2ForSequenceClassification`)

**Solution:** Use the custom `EmotionModel` class with `RegressionHead`

**Verification:** You should see values in 0-1 range, not near zero:
```
Valence:   0.652  ✓ (not -0.021)
Arousal:   0.723  ✓ (not +0.008)
```

### Issue 2: Audio Too Short

**Symptoms:** Only 2-3 data points, flat graphs

**Cause:** Audio clips <2s don't provide enough context

**Solutions:**
1. Use longer audio samples (3-10s minimum)
2. For short clips: analyze whole clip at once (no windowing)
3. Reduce hop size for more overlapping windows

### Issue 3: Graphs Look Too Smooth/Flat

**Cause:** Over-aggressive smoothing or interpolation

**Solutions:**
1. Check raw predictions first (before smoothing)
2. Reduce filter cutoff: `butter(2, 0.4)` instead of `butter(2, 0.15)`
3. Use smaller Savitzky-Golay window: 11 instead of 51
4. Lower interpolation rate: 10Hz instead of 25Hz

### Issue 4: Model Runtime Errors

**Symptoms:** 
```
RuntimeError: Given groups=1, expected weight to be ...
```

**Cause:** Audio window too short for conv layers

**Solution:** Pad short windows to minimum length:
```python
min_samples = int(1.0 * sr)  # 1 second minimum
if audio_win.size < min_samples:
    pad_len = min_samples - audio_win.size
    audio_win = np.pad(audio_win, (0, pad_len), mode='constant')
```

### Issue 5: Happy and Angry Sound the Same

**Possible Causes:**
1. Audio quality issues (too quiet, clipping)
2. Audio not expressive enough
3. Model may not work well for your specific audio type
4. Need longer samples with prosodic variation

**Debugging Steps:**
```python
# Check audio characteristics
print(f"Max amplitude: {np.max(np.abs(audio)):.3f}")  # Should be >0.1
print(f"RMS energy: {np.sqrt(np.mean(audio**2)):.3f}")  # Should be >0.05

# Check both valence AND arousal
print(f"Valence: {val:.3f}, Arousal: {aro:.3f}")
# Angry: low valence + high arousal
# Happy: high valence + high arousal
```

---

## Performance Optimization

### For Long Audio Files (>5 minutes)

1. **Batch Processing:**
```python
# Process in chunks, save intermediate results
chunk_duration = 60  # 1 minute chunks
for start in range(0, total_duration, chunk_duration):
    process_chunk(start, start + chunk_duration)
```

2. **Downsample Output:**
```python
# Save at lower resolution for frontend
fs_output = 5  # 5Hz instead of 25Hz
t_downsampled = t_all[::5]
v_downsampled = v_all[::5]
```

3. **Progressive Loading:**
```javascript
// Load overview first, fetch details on zoom
fetch('/api/sentiment/overview')  // Low-res (1Hz)
fetch('/api/sentiment/detail?start=10&end=20')  // High-res (25Hz)
```

---

## Future Improvements

### Model Improvements
- Fine-tune on domain-specific data
- Try other emotion models (HuBERT, Whisper-based)
- Multi-model ensemble for better accuracy

### Features
- Real-time streaming analysis
- Multi-language support
- Emotion event detection (sudden changes)
- Speaker emotion profiling

### Output
- Video synchronization with subtitles
- Emotion heatmaps
- Comparative analytics (speaker A vs B)
- Emotion trajectory clustering

---

## Technical Notes

### Why 16kHz Sampling Rate?
Wav2Vec2 models are pretrained on 16kHz audio. Resampling ensures compatibility.

### Why Mean Pooling?
The model processes variable-length audio. Mean pooling over the time dimension creates a fixed-size representation for the regression head.

### Why Tanh Activation?
Tanh squashes outputs to approximately 0-1 range, matching the emotion annotation scale in the training data.

### Output Order: [A, D, V]
The model was trained with this specific order. Don't assume alphabetical order!

---

## Citation

If using this model in research:

```bibtex
@inproceedings{triantafyllopoulos2022audeering,
  title={audeering's approach to the Multimodal Sentiment Analysis Challenge},
  author={Triantafyllopoulos, Andreas and others},
  booktitle={Proceedings of the 2nd Multimodal Sentiment Analysis Challenge},
  year={2022}
}
```

**Model:** [audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)

---

## Contact & Contributing

- Open issues on GitHub for bugs
- PRs welcome for improvements
- Questions: Open a discussion thread

---

## License

Check model license on HuggingFace. This implementation code is provided as-is for educational purposes.