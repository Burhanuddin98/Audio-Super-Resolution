# Audio Super-Resolution (BABE-lite) — Streamlit Demo

**TL;DR:** Upload audio → app makes an 8 kHz “telephone” version → restore highs with either a **DSP baseline** or a **Tiny 1D-CNN**. Built for quick demos and before/after spectrograms.

### Live Demo (local)
```bash
pip install -r requirements.txt
streamlit run app.py
