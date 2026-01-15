# FIXED VERSION - Using correct model architecture from audeering

import os
import librosa
import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)
import matplotlib.pyplot as plt

print("Starting FIXED emotion analysis...")
print("="*60)

# Custom model architecture (from audeering documentation)
class RegressionHead(nn.Module):
    """Classification head for emotion regression."""
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class EmotionModel(Wav2Vec2PreTrainedModel):
    """Speech emotion classifier with correct architecture."""
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.init_weights()

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)
        return logits


# Load model with correct architecture
print("\nLoading wav2vec2 emotion model (CORRECT architecture)...")
MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

try:
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    print("  ✓ Processor loaded")
    
    # Use custom model class instead of default
    model = EmotionModel.from_pretrained(MODEL_NAME)
    print("  ✓ Model loaded with CORRECT architecture")
    model.eval()
except Exception as e:
    print(f"  ✗ Error loading model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)


def wav2vec2_emotion(audio_segment, sr):
    """Get emotion predictions using the correct model."""
    inputs = processor(
        audio_segment,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True
    )
    
    with torch.no_grad():
        logits = model(inputs.input_values)
    
    # Model outputs: [arousal, dominance, valence] in range ~0 to 1
    emotion = logits.squeeze().cpu().numpy()
    
    # Extract dimensions
    arousal = float(emotion[0])
    dominance = float(emotion[1])
    valence = float(emotion[2])
    
    return valence, arousal, dominance


def analyze_audio_file(filename, win_s=1.5, hop_s=0.5):
    """Analyze emotion in an audio file."""
    
    print(f"\n{'='*60}")
    print(f"Analyzing: {filename}")
    
    if not os.path.exists(filename):
        print(f"  ✗ File not found!")
        return None
    
    # Load audio
    print("  Loading audio...", end=" ")
    audio, sr_orig = librosa.load(filename)
    audio = librosa.resample(audio, orig_sr=sr_orig, target_sr=16000)
    sr = 16000
    duration = len(audio) / sr
    print(f"✓ ({duration:.2f}s)")
    
    # For short files, analyze whole clip
    if duration < 3.0:
        print(f"  Short file - analyzing whole clip...")
        val, aro, dom = wav2vec2_emotion(audio, sr)
        
        print(f"\n  Raw Model Output:")
        print(f"    Valence:   {val:.3f}")
        print(f"    Arousal:   {aro:.3f}")
        print(f"    Dominance: {dom:.3f}")
        
        print(f"\n  Results (0-1 scale):")
        print(f"    Valence:   {val:.3f} (0=negative, 1=positive)")
        print(f"    Arousal:   {aro:.3f} (0=calm, 1=excited)")
        print(f"    Dominance: {dom:.3f} (0=submissive, 1=dominant)")
        
        return {
            'valence': val,
            'arousal': aro,
            'dominance': dom,
            'duration': duration
        }
    
    # For longer files, use sliding windows
    print(f"  Long file - using sliding windows (win={win_s}s, hop={hop_s}s)...")
    
    centers = []
    valences = []
    arousals = []
    dominances = []
    
    min_samples = int(win_s * sr)
    t0 = 0.0
    window_count = 0
    
    while t0 < duration:
        t1 = min(duration, t0 + win_s)
        
        s = int(t0 * sr)
        e = int(t1 * sr)
        audio_win = audio[s:e]
        
        if audio_win.size < min_samples:
            pad_len = min_samples - audio_win.size
            audio_win = np.pad(audio_win, (0, pad_len), mode='constant')
        
        try:
            val, aro, dom = wav2vec2_emotion(audio_win, sr)
            
            t_center = t0 + (t1 - t0) / 2.0
            centers.append(t_center)
            valences.append(val)
            arousals.append(aro)
            dominances.append(dom)
            
            window_count += 1
            if window_count % 10 == 0:
                print(f"    Processed {window_count} windows ({t0:.1f}s / {duration:.1f}s)...")
            
        except Exception as ex:
            print(f"    ✗ Error at {t0:.2f}s: {ex}")
        
        t0 += hop_s
    
    print(f"  ✓ Processed {window_count} windows")
    
    if len(valences) == 0:
        print("  ✗ No predictions generated!")
        return None
    
    valences = np.array(valences)
    arousals = np.array(arousals)
    dominances = np.array(dominances)
    
    print(f"\n  Results ({len(valences)} windows, 0-1 scale):")
    print(f"    Valence:   {np.mean(valences):.3f} ± {np.std(valences):.3f}  range=[{np.min(valences):.3f}, {np.max(valences):.3f}]")
    print(f"    Arousal:   {np.mean(arousals):.3f} ± {np.std(arousals):.3f}  range=[{np.min(arousals):.3f}, {np.max(arousals):.3f}]")
    print(f"    Dominance: {np.mean(dominances):.3f} ± {np.std(dominances):.3f}  range=[{np.min(dominances):.3f}, {np.max(dominances):.3f}]")
    
    # Plot
    try:
        fig, axes = plt.subplots(3, 1, figsize=(14, 8))
        centers_arr = np.array(centers)
        
        # Valence
        axes[0].plot(centers_arr, valences, 'o-', linewidth=2, markersize=4, alpha=0.7, color='steelblue')
        axes[0].axhline(0.5, linewidth=1, color='gray', linestyle='--', alpha=0.5)
        axes[0].set_ylabel('Valence', fontsize=11)
        axes[0].set_title(f'{filename} - Emotion Analysis (0-1 scale)', fontsize=13, fontweight='bold')
        axes[0].grid(alpha=0.2)
        axes[0].set_ylim(-0.1, 1.1)
        
        # Arousal
        axes[1].plot(centers_arr, arousals, 'o-', linewidth=2, markersize=4, alpha=0.7, color='coral')
        axes[1].axhline(0.5, linewidth=1, color='gray', linestyle='--', alpha=0.5)
        axes[1].set_ylabel('Arousal', fontsize=11)
        axes[1].grid(alpha=0.2)
        axes[1].set_ylim(-0.1, 1.1)
        
        # Dominance
        axes[2].plot(centers_arr, dominances, 'o-', linewidth=2, markersize=4, alpha=0.7, color='mediumseagreen')
        axes[2].axhline(0.5, linewidth=1, color='gray', linestyle='--', alpha=0.5)
        axes[2].set_xlabel('Time (seconds)', fontsize=11)
        axes[2].set_ylabel('Dominance', fontsize=11)
        axes[2].grid(alpha=0.2)
        axes[2].set_ylim(-0.1, 1.1)
        
        plt.tight_layout()
        plt.savefig(f'{filename}_emotion_FIXED.png', dpi=100)
        print(f"  ✓ Saved plot: {filename}_emotion_FIXED.png")
        plt.show()
    except Exception as e:
        print(f"  ✗ Plotting error: {e}")
    
    return {
        'valences': valences,
        'arousals': arousals,
        'dominances': dominances,
        'centers': centers_arr,
        'duration': duration
    }


# Analyze files
results = {}

for audio_file in ['angry.wav', 'happy.wav', 'test.wav']:
    if os.path.exists(audio_file):
        try:
            results[audio_file] = analyze_audio_file(
                audio_file,
                win_s=1.5 if audio_file != 'test.wav' else 2.0,
                hop_s=0.4 if audio_file != 'test.wav' else 0.5
            )
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()


# Summary
print("\n" + "="*60)
print("EMOTION COMPARISON (0-1 SCALE)")
print("="*60)

for filename in ['angry.wav', 'happy.wav', 'test.wav']:
    if filename not in results or results[filename] is None:
        continue
    
    result = results[filename]
    
    print(f"\n{filename}:")
    
    if 'valences' in result:
        v_avg = np.mean(result['valences'])
        a_avg = np.mean(result['arousals'])
        d_avg = np.mean(result['dominances'])
    else:
        v_avg = result['valence']
        a_avg = result['arousal']
        d_avg = result['dominance']
    
    print(f"  Valence:   {v_avg:.3f} (0=negative, 1=positive)")
    print(f"  Arousal:   {a_avg:.3f} (0=calm, 1=excited)")
    print(f"  Dominance: {d_avg:.3f} (0=submissive, 1=dominant)")
    
    # Interpret based on VAD space (Russell's Circumplex Model)
    # High valence + High arousal = Happy/Excited
    # Low valence + High arousal = Angry/Fearful
    # Low valence + Low arousal = Sad/Bored
    # High valence + Low arousal = Calm/Relaxed
    # Mid range = Neutral
    
    if v_avg > 0.6:
        if a_avg > 0.6:
            emotion = "😊 Happy/Excited"
        elif a_avg < 0.4:
            emotion = "😌 Calm/Relaxed"
        else:
            emotion = "🙂 Pleasant"
    elif v_avg < 0.4:
        if a_avg > 0.6:
            emotion = "😠 Angry/Fearful"
        elif a_avg < 0.4:
            emotion = "😢 Sad/Depressed"
        else:
            emotion = "😟 Unpleasant"
    else:
        # Mid-range valence (0.4-0.6)
        if a_avg > 0.6:
            emotion = "😲 Surprised/Alert"
        elif a_avg < 0.4:
            emotion = "😐 Calm/Neutral"
        else:
            emotion = "😐 Neutral"
    
    print(f"  Interpretation: {emotion}")

print("\n" + "="*60)
print("Analysis complete with CORRECT model!")
print("\nNote: Model outputs are in 0-1 range:")
print("  - Valence: 0 (very negative) to 1 (very positive)")
print("  - Arousal: 0 (very calm) to 1 (very excited)")
print("  - Dominance: 0 (very submissive) to 1 (very dominant)")