# 🎙️ VoiceScribe — AI Voice-to-Text Conversion

> LangGraph-powered voice-to-text pipeline with noise reduction, grammar correction, and smart clarification — deployed on Streamlit.

## ✨ Features

- **🔇 Intelligent Noise Removal** — Two-pass spectral gating separates voice from background noise
- **📝 Whisper Transcription** — Accurate speech-to-text with word-level confidence scores
- **✍️ Grammar & Ambiguity Detection** — Catches homophones, incomplete sentences, and transcription errors
- **❓ Human-in-the-Loop Clarification** — Pauses for user input when ambiguities are detected
- **📊 Audio Analysis** — Waveform comparison and SNR metrics before/after noise removal
- **🌊 Beautiful Dark UI** — Glassmorphism design with pipeline progress visualization

## 🏗️ Architecture

```
Audio Input → Preprocessing → Noise Separation → Noise Removal
    → Transcription (Whisper) → Grammar Check → [Clarification Loop] → Final Output
```

Built with **LangGraph** for orchestration, enabling conditional routing, state persistence, and human-in-the-loop interrupts.

## 📦 Project Structure

```
AI_ML_project/
├── app.py                      # Streamlit UI entry point
├── graph/
│   ├── state.py                # LangGraph state definition
│   ├── nodes.py                # Pipeline node functions
│   └── workflow.py             # Graph construction & compilation
├── audio/
│   ├── recorder.py             # Audio loading & format conversion
│   ├── preprocessor.py         # Normalization, trimming, segmentation
│   └── noise_reduction.py      # Noise profiling & removal
├── nlp/
│   ├── transcriber.py          # Whisper-based speech-to-text
│   ├── grammar_checker.py      # Grammar & ambiguity detection
│   └── clarification.py        # Clarification formatting & application
├── utils/
│   └── helpers.py              # Logging, config, utilities
├── .streamlit/config.toml      # Streamlit configuration
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container image
├── docker-compose.yml          # Docker Compose config
└── .env.example                # Environment variable template
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- ffmpeg: `sudo apt install ffmpeg`
- portaudio: `sudo apt install portaudio19-dev`

### Local Setup

```bash
# 1. Clone and enter project
cd AI_ML_project

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your settings

# 5. Run the app
streamlit run app.py
```

### Docker Setup

```bash
# Build and run
docker-compose up --build

# Access at http://localhost:8501
```

## ⚙️ Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL_SIZE` | `base` | Whisper model: tiny, base, small, medium, large-v2 |
| `NOISE_REDUCTION_INTENSITY` | `0.7` | Noise removal aggressiveness (0.0 – 1.0) |
| `CONFIDENCE_THRESHOLD` | `0.7` | Words below this confidence get flagged |
| `OPENAI_API_KEY` | — | Optional, for OpenAI API features |

## 📖 Usage

1. **Upload or Record** audio via the web interface
2. **Watch the pipeline** process your audio through each stage
3. **Review flagged issues** — homophones, low-confidence words, grammar
4. **Provide clarifications** or skip to accept the text as-is
5. **Export** the final text as TXT/JSON, or download the clean audio

## 🛠️ Tech Stack

- **LangGraph** — Pipeline orchestration with state management
- **Streamlit** — Web interface
- **faster-whisper** — Speech-to-text transcription
- **noisereduce** — Spectral noise reduction
- **librosa** — Audio analysis and preprocessing
- **language-tool-python** — Grammar checking
- **Plotly** — Audio waveform visualization
