# app.py — Audio Super-Resolution (BABE-lite) Streamlit Demo
# ---------------------------------------------------------
# What it does
# • Upload audio → create an 8 kHz “telephone” version → restore highs via DSP or Tiny ML
# • NEW: can process **entire tracks** (minutes long) with chunked inference + progress bars
# • Visualize quick preview spectrograms, listen, and download full-length outputs
#
# Research basis: bandwidth extension & audio super-resolution (ICLR/ICASSP/BABE-style)
#
# Quick start
#   pip install streamlit torch librosa soundfile numpy plotly
#   streamlit run app.py

import io
import time
import numpy as np
import streamlit as st
import librosa
import soundfile as sf
import torch
import torch.nn as nn
import plotly.express as px

# -----------------------------
# Globals / constants
# -----------------------------
SR_HI = 16_000
SR_LO = 8_000
N_FFT = 1024
HOP = 256
FRAME = 16384  # ~1.02 s at 16 kHz

# -----------------------------
# Utility functions
# -----------------------------

def load_audio(file, sr=SR_HI):
    data, _ = librosa.load(file, sr=sr, mono=True)
    return data


def pad_to_multiple(y, multiple=FRAME):
    L = len(y)
    target = int(np.ceil(max(1, L) / multiple) * multiple)
    if target > L:
        y = np.pad(y, (0, target - L), mode="constant")
    return y, L  # return original length as well


def to_lowband_upsampled(y, sr_hi=SR_HI, sr_lo=SR_LO):
    y_lo = librosa.resample(y, orig_sr=sr_hi, target_sr=sr_lo)
    y_lo_up = librosa.resample(y_lo, orig_sr=sr_lo, target_sr=sr_hi)
    return y_lo_up


def stft_db(y, n_fft=N_FFT, hop=HOP):
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann")
    return librosa.amplitude_to_db(np.abs(S) + 1e-9, ref=np.max)


def plot_spec(y, title, sr=SR_HI):
    S = stft_db(y)
    fig = px.imshow(S, origin="lower", aspect="auto", color_continuous_scale="magma", title=title)
    st.plotly_chart(fig, use_container_width=True)


def fig_side_by_side(audio_a, title_a, audio_b, title_b, sr=SR_HI):
    colA, colB = st.columns(2)
    with colA:
        plot_spec(audio_a, title_a, sr)
    with colB:
        plot_spec(audio_b, title_b, sr)


def wav_bytes(y, sr=SR_HI):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf

# -----------------------------
# DSP baseline: noise-shaped HF synthesis
# -----------------------------

def dsp_baseline(x16, hf_gain_db=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = librosa.stft(x16, n_fft=N_FFT, hop_length=HOP, window="hann")
    mag = np.abs(X)
    phase = np.angle(X)
    freqs = librosa.fft_frequencies(sr=SR_HI, n_fft=N_FFT)
    lf_mask = (freqs >= 200) & (freqs <= 3500)
    hf_mask = (freqs > 4000) & (freqs <= 8000)
    logf = np.log(np.clip(freqs, 1, None))
    tilt = np.zeros(mag.shape[1])
    intercept = np.zeros_like(tilt)
    for t in range(mag.shape[1]):
        yv = np.log(mag[:, t] + 1e-9)
        xv = logf
        m = np.polyfit(xv[lf_mask], yv[lf_mask], 1)
        tilt[t], intercept[t] = m[0], m[1]
    env_hf = np.zeros_like(mag)
    for t in range(mag.shape[1]):
        env = np.exp(tilt[t] * logf + intercept[t])
        env = env / (env.max() + 1e-9)
        env_hf[:, t] = env
    noise = rng.normal(0.0, 1.0, size=mag.shape)
    noise = librosa.decompose.nn_filter(np.abs(noise), aggregate=np.median)
    shaped = noise * env_hf
    out_mag = mag.copy()
    gain = 10 ** (hf_gain_db / 20)
    out_mag[hf_mask, :] = np.maximum(out_mag[hf_mask, :], shaped[hf_mask, :] * gain)
    Y = out_mag * np.exp(1j * phase)
    y = librosa.istft(Y, hop_length=HOP, window="hann", length=len(x16))
    return y

# -----------------------------
# Tiny 1D CNN model (residual HF prediction)
# -----------------------------

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c, c, 9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv1d(c, c, 9, padding=4),
        )
    def forward(self, x):
        return x + 0.2 * self.net(x)

class TinySR(nn.Module):
    def __init__(self, c=64, blocks=8):
        super().__init__()
        self.head = nn.Conv1d(1, c, 9, padding=4)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(blocks)])
        self.tail = nn.Conv1d(c, 1, 9, padding=4)
    def forward(self, x):
        h = self.head(x)
        h = self.body(h)
        out = self.tail(h)
        return x + out


def stft_l1_loss(yhat, y):
    def stft_mag(x):
        X = torch.stft(x.squeeze(1), n_fft=N_FFT, hop_length=HOP, window=torch.hann_window(N_FFT), return_complex=True)
        return torch.log1p(torch.abs(X))
    l_time = torch.nn.functional.l1_loss(yhat, y)
    l_spec = torch.nn.functional.l1_loss(stft_mag(yhat), stft_mag(y))
    return l_time + 0.5 * l_spec


def make_frames(x16, y16, frame=FRAME):
    T = len(y16)
    starts = np.arange(0, T - frame + 1, frame)
    X = np.stack([x16[s:s+frame] for s in starts])[:, None, :]
    Y = np.stack([y16[s:s+frame] for s in starts])[:, None, :]
    return X, Y


def train_tiny_model(x16, y16, epochs=5, lr=2e-4, bs_frames=16, device="cpu", progress_cb=None, max_frames=None):
    net = TinySR().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X, Y = make_frames(x16, y16)
    N = X.shape[0]
    if max_frames is not None and max_frames < N:
        # random subsample for faster training on long tracks
        idx = np.random.choice(N, size=max_frames, replace=False)
        X = X[idx]
        Y = Y[idx]
    X_t = torch.from_numpy(X).float().to(device)
    Y_t = torch.from_numpy(Y).float().to(device)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(X_t.shape[0])
        X_t = X_t[perm]; Y_t = Y_t[perm]
        losses = []
        for i in range(0, X_t.shape[0], bs_frames):
            xb = X_t[i:i+bs_frames]
            yb = Y_t[i:i+bs_frames]
            opt.zero_grad()
            yhat = net(xb)
            loss = stft_l1_loss(yhat, yb)
            loss.backward(); opt.step()
            losses.append(loss.item())
        if progress_cb:
            progress_cb(ep, float(np.mean(losses)))
    return net


def infer_model_chunked(net, x16, frame=FRAME, progress=None):
    device = next(net.parameters()).device
    y_out = np.zeros_like(x16)
    T = len(x16)
    n_chunks = max(1, (T // frame))
    with torch.no_grad():
        for i, s in enumerate(range(0, T - frame + 1, frame), start=1):
            chunk = torch.from_numpy(x16[s:s+frame]).view(1, 1, -1).float().to(device)
            yhat = net(chunk).cpu().squeeze().numpy()
            y_out[s:s+frame] = yhat
            if progress:
                progress.progress(min(1.0, i / n_chunks))
    return y_out

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Audio Super-Resolution (BABE-lite)", layout="wide")
st.title("🔊 Audio Super-Resolution (BABE-lite)")
st.caption("Upload audio → create 8 kHz telephone version → restore highs via DSP or Tiny ML. Handles full tracks with chunked processing. Research-inspired (bandwidth extension & audio super-resolution).")

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Enhancement mode", ["DSP baseline", "Tiny ML"], index=0)
    scope = st.radio("Processing scope", ["Preview segment", "Entire track"], index=0)
    preview_seconds = st.slider("Preview length (s)", 3, 60, 12)
    hf_gain = st.slider("HF gain (dB, DSP)", -6.0, 12.0, 3.0, step=0.5)
    epochs = st.slider("Epochs (Tiny ML)", 1, 50, 8)
    max_train_frames = st.slider("Max training frames (Tiny ML)", 8, 1024, 128, help="Controls training time for long tracks; 1 frame ≈ 1.02 s")
    device = "cpu"

file = st.file_uploader("Upload WAV/MP3 (mono recommended)", type=["wav", "mp3", "flac", "ogg"]) 

if file is not None:
    y16_full = load_audio(file, sr=SR_HI)
    dur = len(y16_full) / SR_HI
    st.write(f"**Loaded duration:** {dur:.1f} s")

    if scope == "Preview segment":
        max_T = int(preview_seconds * SR_HI)
        y16 = y16_full[:max_T]
    else:
        y16 = y16_full

    # Build low-band upsampled version
    x16 = to_lowband_upsampled(y16)

    # Short preview spectrograms to avoid heavy plotting on long tracks
    prev_show = int(min(len(y16), 12 * SR_HI))
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.audio(wav_bytes(y16), format="audio/wav")
        plot_spec(y16[:prev_show], "Original (preview spec)")
    with col2:
        st.subheader("Telephone (8→16 kHz upsampled)")
        st.audio(wav_bytes(x16), format="audio/wav")
        plot_spec(x16[:prev_show], "Low-band (preview spec)")

    if mode == "DSP baseline":
        st.markdown("### DSP Baseline Result")
        with st.spinner("Synthesizing high band with noise-shaped spectral tilt…"):
            y_dsp = dsp_baseline(x16, hf_gain_db=hf_gain)
        st.audio(wav_bytes(y_dsp), format="audio/wav")
        plot_spec(y_dsp[:prev_show], "DSP Restored (preview spec)")
        label = "restored_dsp_full.wav" if scope == "Entire track" else "restored_dsp.wav"
        st.download_button("Download DSP output (WAV)", data=wav_bytes(y_dsp), file_name=label, mime="audio/wav")

    else:
        st.markdown("### Tiny ML Result")
        prog_train = st.empty()
        msg = st.empty()
        def cb(ep, loss):
            prog_train.progress(min(1.0, ep / max(1, epochs)))
            msg.write(f"Epoch {ep}/{epochs} — loss {loss:.4f}")
        with st.spinner("Training tiny 1D CNN on (low→full) frames…"):
            # Train on a subset of frames for entire-track mode
            # Estimate frames in the chosen scope
            frames_in_audio = max(1, len(y16) // FRAME)
            max_frames = min(max_train_frames, frames_in_audio)
            # Pad both signals to frame multiple during training
            x16_pad, _ = pad_to_multiple(x16)
            y16_pad, _ = pad_to_multiple(y16)
            net = train_tiny_model(x16_pad, y16_pad, epochs=epochs, device=device, progress_cb=cb, max_frames=max_frames)
        st.success("Training complete.")

        st.markdown("**Enhancing audio…**")
        prog_inf = st.progress(0.0)
        y_ml = infer_model_chunked(net, pad_to_multiple(x16)[0], progress=prog_inf)
        # trim back to original length in the chosen scope
        y_ml = y_ml[:len(y16)]

        st.audio(wav_bytes(y_ml), format="audio/wav")
        plot_spec(y_ml[:prev_show], "ML Restored (preview spec)")
        label = "restored_ml_full.wav" if scope == "Entire track" else "restored_ml.wav"
        st.download_button("Download ML output (WAV)", data=wav_bytes(y_ml), file_name=label, mime="audio/wav")

    # quick metrics (preview only, to keep fast)
    st.markdown("### Quick Metrics (preview segment only)")
    def lsd(a, b):
        Sa = np.log1p(np.abs(librosa.stft(a[:prev_show], n_fft=N_FFT, hop_length=HOP)))
        Sb = np.log1p(np.abs(librosa.stft(b[:prev_show], n_fft=N_FFT, hop_length=HOP)))
        return float(np.mean(np.sqrt(np.mean((Sa - Sb) ** 2, axis=0))))

    cols = st.columns(3)
    with cols[0]:
        st.write("**LSD vs Original (low-band)**")
        st.write(f"{lsd(y16, x16):.3f}")
    if mode == "DSP baseline":
        with cols[1]:
            st.write("**LSD vs Original (DSP)**")
            st.write(f"{lsd(y16, y_dsp):.3f}")
    else:
        with cols[1]:
            st.write("**LSD vs Original (ML)**")
            st.write(f"{lsd(y16, y_ml):.3f}")

    st.caption("Lower LSD is better. For full evaluation, run on held-out data and use perceptual tests.")
else:
    st.info("Upload audio to begin. Use ‘Entire track’ to process minutes-long files; training will automatically subsample frames for speed.")