"""
🎙️ VoiceScribe — AI Voice-to-Text Conversion App

Streamlit-based UI for the LangGraph Voice-to-Text pipeline.
Features: audio upload/record, pipeline visualization, clarification dialog,
waveform display, and export options.
"""

import os
import io
import uuid
import json
import time
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from audio.recorder import (
    load_audio_file,
    load_audio_bytes,
    audio_to_bytes,
    bytes_to_audio,
    save_audio,
)
from audio.preprocessor import preprocess_audio
from audio.noise_reduction import analyze_noise_profile, compute_snr
from graph.workflow import compile_workflow
from graph.state import VoiceToTextState
from utils.helpers import logger, format_duration, get_temp_dir
from nlp.language_config import (
    SIDEBAR_OPTIONS,
    LABEL_TO_CODE,
    AUTO_DETECT_LABEL,
    get_full_name_for_code,
    REGION_EMOJIS,
    get_languages_by_region,
    get_display_label,
)

# ── Page Configuration ───────────────────────────────────────────
st.set_page_config(
    page_title="VoiceScribe — AI Voice-to-Text",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global Font ─────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Main Background ─────────────────────────────────────── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    }

    /* ── Header ──────────────────────────────────────────────── */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0;
        padding-top: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #a0aec0;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* ── Pipeline Step Cards ─────────────────────────────────── */
    .pipeline-container {
        display: flex;
        justify-content: center;
        gap: 8px;
        flex-wrap: wrap;
        margin: 1.5rem 0;
    }
    .pipeline-step {
        padding: 10px 16px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 500;
        text-align: center;
        min-width: 110px;
        transition: all 0.3s ease;
    }
    .step-pending {
        background: rgba(255,255,255,0.05);
        color: #718096;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .step-active {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: 1px solid #667eea;
        box-shadow: 0 0 20px rgba(102,126,234,0.4);
        animation: pulse 2s infinite;
    }
    .step-complete {
        background: rgba(72, 187, 120, 0.15);
        color: #68d391;
        border: 1px solid rgba(72, 187, 120, 0.3);
    }
    .step-error {
        background: rgba(245, 101, 101, 0.15);
        color: #fc8181;
        border: 1px solid rgba(245, 101, 101, 0.3);
    }

    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 20px rgba(102,126,234,0.4); }
        50% { box-shadow: 0 0 30px rgba(102,126,234,0.7); }
    }

    /* ── Glassmorphism Cards ─────────────────────────────────── */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    /* ── Output Box ──────────────────────────────────────────── */
    .output-box {
        background: rgba(102, 126, 234, 0.08);
        border: 1px solid rgba(102, 126, 234, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        font-size: 1.05rem;
        line-height: 1.8;
        color: #e2e8f0;
    }

    /* ── Metrics ─────────────────────────────────────────────── */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #a0aec0;
        margin-top: 4px;
    }

    /* ── Streamlit overrides ─────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Session State Initialization
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if "graph" not in st.session_state:
    st.session_state.graph = compile_workflow()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pipeline_state" not in st.session_state:
    st.session_state.pipeline_state = None
if "processing" not in st.session_state:
    st.session_state.processing = False
if "completed_steps" not in st.session_state:
    st.session_state.completed_steps = set()
if "current_step" not in st.session_state:
    st.session_state.current_step = None
if "awaiting_clarification" not in st.session_state:
    st.session_state.awaiting_clarification = False
if "history" not in st.session_state:
    st.session_state.history = []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Sidebar
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    transcription_backend = st.selectbox(
        "🚀 Transcription Backend",
        ["Auto (Groq if key set)", "Groq (Free Cloud API)", "Local (faster-whisper)"],
        index=0,
        help="Groq: free, fast, uses whisper-large-v3-turbo. Local: offline, uses your CPU.",
    )

    # Map selection to backend value
    backend_map = {
        "Auto (Groq if key set)": "auto",
        "Groq (Free Cloud API)": "groq",
        "Local (faster-whisper)": "local",
    }
    st.session_state["transcription_backend"] = backend_map[transcription_backend]

    whisper_model = st.selectbox(
        "🧠 Whisper Model (local only)",
        ["tiny", "base", "small", "medium", "large-v2"],
        index=1,
        help="Only used when backend is Local. Larger = more accurate but slower",
    )

    # ── Language Selection ────────────────────────────────────────
    st.markdown("### 🗣️ Indian Language Support")
    st.markdown(
        "<small style='color:#a0aec0'>Select a language for accurate transcription. "
        "Auto-Detect works for most inputs.</small>",
        unsafe_allow_html=True,
    )

    # Build grouped selectbox options
    grouped_options: list[str] = [AUTO_DETECT_LABEL, "───────────────"]
    for region, langs in get_languages_by_region().items():
        emoji = REGION_EMOJIS.get(region, "")
        grouped_options.append(f"── {emoji} {region} Indian ──")
        for lang in langs:
            grouped_options.append(get_display_label(lang))

    # Filter out dividers for default index
    selectable = [o for o in grouped_options if not o.startswith("──")]

    language_label = st.selectbox(
        "🌐 Language",
        options=grouped_options,
        index=0,
        format_func=lambda x: x,
        help="Choose the spoken language for best accuracy with Indian scripts.",
    )

    # Resolve to Whisper code (None for auto-detect / dividers)
    selected_lang_code = LABEL_TO_CODE.get(language_label, None)
    st.session_state["selected_language"] = selected_lang_code

    if selected_lang_code:
        st.success(f"✅ Language locked: **{language_label.split('—')[0].strip()}**")
    else:
        st.info("🔍 Auto-detect enabled")

    noise_intensity = st.slider(
        "🔇 Noise Reduction",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Higher = more aggressive noise removal",
    )

    confidence_threshold = st.slider(
        "📊 Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Words below this confidence get flagged",
    )

    st.markdown("---")

    # History section
    if st.session_state.history:
        st.markdown("### 📜 History")
        for i, entry in enumerate(reversed(st.session_state.history[-5:])):
            with st.expander(
                f"🕐 {entry.get('timestamp', 'N/A')[:16]}", expanded=False
            ):
                st.text(entry.get("text", "")[:200] + "...")

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#718096; font-size:0.75rem;'>"
        "Built with LangGraph + Streamlit<br>"
        "VoiceScribe v1.0"
        "</div>",
        unsafe_allow_html=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helper Functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PIPELINE_STEPS = [
    ("voice_input",     "🎤 Input"),
    ("noise_separation", "🔍 Analyze"),
    ("noise_removal",   "🔇 Denoise"),
    ("transcription",   "📝 Transcribe"),
    ("vocab_correction", "📚 Vocab"),
    ("grammar_check",   "✍️ Grammar"),
    ("clarification_check", "❓ Clarify"),
    ("final_output",    "✅ Output"),
]


def render_pipeline(active_step: str = None, completed: set = None, error: bool = False):
    """Render the pipeline progress bar."""
    completed = completed or set()
    steps_html = []

    for step_id, label in PIPELINE_STEPS:
        if error and step_id == active_step:
            css = "step-error"
        elif step_id == active_step:
            css = "step-active"
        elif step_id in completed:
            css = "step-complete"
        else:
            css = "step-pending"

        icon = "✅" if step_id in completed else ""
        steps_html.append(
            f'<div class="pipeline-step {css}">{icon} {label}</div>'
        )

    arrow_html = ' <span style="color:#4a5568;">→</span> '.join(steps_html)
    st.markdown(
        f'<div class="pipeline-container">{arrow_html}</div>',
        unsafe_allow_html=True,
    )


def plot_waveform(audio_data: np.ndarray, sr: int, title: str = "Waveform"):
    """Create a plotly waveform plot."""
    duration = len(audio_data) / sr
    time_axis = np.linspace(0, duration, len(audio_data))

    # Downsample for performance
    if len(audio_data) > 10000:
        step = len(audio_data) // 10000
        time_axis = time_axis[::step]
        audio_data = audio_data[::step]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=audio_data,
        mode="lines",
        line=dict(color="#667eea", width=1),
        fill="tozeroy",
        fillcolor="rgba(102, 126, 234, 0.1)",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e2e8f0", size=14)),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        height=200,
        margin=dict(l=40, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def run_pipeline(audio_path: str = None, audio_bytes_data: bytes = None, audio_format: str = "wav"):
    """Run the full LangGraph pipeline."""
    graph = st.session_state.graph
    thread_id = str(uuid.uuid4())
    st.session_state.thread_id = thread_id
    config = {"configurable": {"thread_id": thread_id}}

    # Build initial state
    initial_state = {
        "raw_audio_path": audio_path or "",
        "raw_audio_data": audio_bytes_data,
        "audio_format": audio_format,
        "selected_language": st.session_state.get("selected_language"),
        "clarification_round": 0,
        "corrections_made": [],
    }

    step_mapping = {
        "voice_input": "voice_input_complete",
        "noise_separation": "noise_separation_complete",
        "noise_removal": "noise_removal_complete",
        "transcription": "transcription_complete",
        "grammar_check": "grammar_check_complete",
    }

    with st.status("🚀 Processing audio...", expanded=True) as status:
        try:
            # Stream through the graph
            for event in graph.stream(initial_state, config, stream_mode="values"):
                current_node = event.get("current_node", "")
                processing_status = event.get("processing_status", "")

                if current_node:
                    st.session_state.current_step = current_node
                    st.write(f"⚡ Processing: **{current_node.replace('_', ' ').title()}**")

                    if "complete" in processing_status:
                        st.session_state.completed_steps.add(current_node)

                if event.get("error_message") and "error" in processing_status:
                    st.error(f"❌ Error: {event['error_message']}")
                    status.update(label="❌ Error occurred", state="error")
                    return

                st.session_state.pipeline_state = event

            # Check if we're paused for clarification
            snapshot = graph.get_state(config)
            if snapshot and snapshot.next:
                st.session_state.awaiting_clarification = True
                status.update(
                    label="⏸️ Awaiting your clarification", state="complete"
                )
            else:
                st.session_state.completed_steps.add("final_output")
                status.update(label="✅ Complete!", state="complete")

        except Exception as e:
            st.error(f"❌ Pipeline error: {str(e)}")
            logger.error(f"Pipeline error: {e}")
            status.update(label="❌ Error", state="error")


def resume_after_clarification(clarification: str):
    """Resume the graph after user provides clarification."""
    graph = st.session_state.graph
    thread_id = st.session_state.thread_id
    config = {"configurable": {"thread_id": thread_id}}

    # Update state with user clarification
    graph.update_state(
        config,
        {
            "user_clarification": clarification,
            "clarification_needed": False,
        },
    )

    with st.status("🔄 Applying clarification...", expanded=True) as status:
        try:
            for event in graph.stream(None, config, stream_mode="values"):
                current_node = event.get("current_node", "")
                processing_status = event.get("processing_status", "")

                if current_node:
                    st.session_state.current_step = current_node
                    st.write(f"⚡ Processing: **{current_node.replace('_', ' ').title()}**")

                    if "complete" in processing_status:
                        st.session_state.completed_steps.add(current_node)

                st.session_state.pipeline_state = event

            # Check if still needs clarification
            snapshot = graph.get_state(config)
            if snapshot and snapshot.next:
                st.session_state.awaiting_clarification = True
                status.update(label="⏸️ More clarification needed", state="complete")
            else:
                st.session_state.awaiting_clarification = False
                st.session_state.completed_steps.add("final_output")
                status.update(label="✅ Complete!", state="complete")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            status.update(label="❌ Error", state="error")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main Content
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.markdown('<h1 class="main-header">🎙️ VoiceScribe</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">'
    "AI-powered voice-to-text with noise reduction, grammar correction, "
    "and smart clarification"
    "</p>",
    unsafe_allow_html=True,
)

# ── Pipeline Visualization ───────────────────────────────────────
render_pipeline(
    active_step=st.session_state.current_step,
    completed=st.session_state.completed_steps,
)

st.markdown("---")

# ── Audio Input Section ──────────────────────────────────────────
if not st.session_state.processing and not st.session_state.pipeline_state:
    st.markdown("### 🎵 Audio Input")

    tab_upload, tab_record = st.tabs(["📁 Upload Audio", "🎤 Record Audio"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Upload an audio file",
            type=["wav", "mp3", "flac", "ogg", "webm", "m4a"],
            help="Supported: WAV, MP3, FLAC, OGG, WebM, M4A (max 200MB)",
        )

        if uploaded_file:
            st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")

            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{uploaded_file.size / 1024:.0f} KB</div>'
                    f'<div class="metric-label">File Size</div></div>',
                    unsafe_allow_html=True,
                )
            with col2:
                ext = uploaded_file.name.split(".")[-1].upper()
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{ext}</div>'
                    f'<div class="metric-label">Format</div></div>',
                    unsafe_allow_html=True,
                )

            if st.button("🚀 Process Audio", key="process_upload", use_container_width=True):
                st.session_state.processing = True
                st.session_state.completed_steps = set()
                st.session_state.current_step = "voice_input"

                # Save uploaded file temporarily
                tmp_dir = get_temp_dir()
                ext = uploaded_file.name.split(".")[-1]
                tmp_path = os.path.join(tmp_dir, f"upload.{ext}")
                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                run_pipeline(audio_path=tmp_path)
                st.session_state.processing = False
                st.rerun()

    with tab_record:
        audio_input = st.audio_input(
            "Click to record audio",
            help="Record audio directly from your microphone",
        )

        if audio_input:
            st.audio(audio_input)

            if st.button("🚀 Process Recording", key="process_record", use_container_width=True):
                st.session_state.processing = True
                st.session_state.completed_steps = set()
                st.session_state.current_step = "voice_input"

                audio_bytes = audio_input.getvalue()
                run_pipeline(audio_bytes_data=audio_bytes, audio_format="wav")
                st.session_state.processing = False
                st.rerun()


# ── Clarification Dialog ─────────────────────────────────────────
if st.session_state.awaiting_clarification and st.session_state.pipeline_state:
    state = st.session_state.pipeline_state

    st.markdown("### ❓ Clarification Needed")

    # Show the current transcription
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("**Current Transcription:**")
    st.markdown(
        f'<div class="output-box">{state.get("transcribed_text", "")}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Show issues
    issue_summary = state.get("issue_summary", "")
    if issue_summary:
        st.markdown(issue_summary)

    st.markdown("---")

    # User input
    st.markdown(
        "**Provide corrections** (use `old text -> new text` format, "
        "one per line):"
    )
    clarification_input = st.text_area(
        "Your clarification",
        height=120,
        placeholder=(
            'Example:\n'
            'there -> their\n'
            'weather -> whether\n'
            'Or type "accept" to keep the text as-is'
        ),
        label_visibility="collapsed",
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("✅ Submit Corrections", use_container_width=True):
            st.session_state.awaiting_clarification = False
            resume_after_clarification(clarification_input)
            st.rerun()
    with col2:
        if st.button("⏭️ Skip & Accept", use_container_width=True):
            st.session_state.awaiting_clarification = False
            resume_after_clarification("accept")
            st.rerun()


# ── Results Section ──────────────────────────────────────────────
if (
    st.session_state.pipeline_state
    and not st.session_state.awaiting_clarification
    and "final_output" in st.session_state.completed_steps
):
    state = st.session_state.pipeline_state

    st.markdown("### ✅ Transcription Result")

    final_text = state.get("final_output", state.get("transcribed_text", ""))

    # Output box
    st.markdown(
        f'<div class="glass-card"><div class="output-box">{final_text}</div></div>',
        unsafe_allow_html=True,
    )

    # Metrics row
    metadata = state.get("processing_metadata", {})
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        dur = metadata.get("audio_duration", state.get("audio_duration", 0))
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{format_duration(dur)}</div>'
            f'<div class="metric-label">Duration</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        lang_code = metadata.get("detected_language", state.get("detected_language", "?"))
        lang_display = get_full_name_for_code(lang_code) if lang_code and lang_code != "?" else lang_code
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value" style="font-size:1.1rem">{lang_display}</div>'
            f'<div class="metric-label">Language</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        words = metadata.get("word_count", len(final_text.split()))
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{words}</div>'
            f'<div class="metric-label">Words</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        corrections = metadata.get("corrections_count", 0)
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{corrections}</div>'
            f'<div class="metric-label">Corrections</div></div>',
            unsafe_allow_html=True,
        )

    # ── Audio Waveform Comparison ────────────────────────────────
    st.markdown("### 📊 Audio Analysis")

    raw_bytes = state.get("raw_audio_data")
    clean_bytes = state.get("clean_audio_data")

    if raw_bytes and clean_bytes:
        col_raw, col_clean = st.columns(2)

        raw_audio, raw_sr = bytes_to_audio(raw_bytes)
        clean_audio, clean_sr = bytes_to_audio(clean_bytes)

        with col_raw:
            fig_raw = plot_waveform(raw_audio, raw_sr, "🔊 Original Audio")
            st.plotly_chart(fig_raw, use_container_width=True)

        with col_clean:
            fig_clean = plot_waveform(clean_audio, clean_sr, "🔇 After Noise Removal")
            st.plotly_chart(fig_clean, use_container_width=True)

    # SNR improvement
    snr_before = state.get("snr_before", 0)
    snr_after = state.get("snr_after", 0)
    noise_profile = state.get("noise_profile", {})

    if noise_profile:
        st.markdown("#### 📈 Noise Reduction Metrics")
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.metric("SNR Before", f"{snr_before:.1f} dB")
        with mc2:
            st.metric("SNR After", f"{snr_after:.1f} dB",
                      delta=f"+{snr_after - snr_before:.1f} dB")
        with mc3:
            st.metric("Noise Type", noise_profile.get("noise_type", "N/A"))

    # ── Vocabulary Corrections ───────────────────────────────────
    vocab_corrections = state.get("vocab_corrections", [])
    if vocab_corrections:
        with st.expander(
            f"📚 Vocabulary Corrections ({len(vocab_corrections)} substitution{'s' if len(vocab_corrections) != 1 else ''})",
            expanded=True,
        ):
            st.markdown(
                "<small style='color:#a0aec0'>Words corrected against the Indian Language vocabulary:</small>",
                unsafe_allow_html=True,
            )
            rows = []
            for c in vocab_corrections:
                method_badge = (
                    "🎯 Direct" if c.get("method") == "direct"
                    else "🔎 Fuzzy"
                )
                rows.append(
                    f"| `{c['original']}` | → | **{c['corrected']}** | {method_badge} |"
                )
            st.markdown(
                "| Original | | Corrected | Method |\n"
                "|----------|---|-----------|--------|\n"
                + "\n".join(rows),
                unsafe_allow_html=False,
            )
    elif state.get("detected_language") or state.get("selected_language"):
        lang_code = state.get("selected_language") or state.get("detected_language", "")
        if lang_code not in ("en", "english", ""):
            st.info("📚 Vocabulary check passed — no spelling corrections needed.")

    # ── Export Options ───────────────────────────────────────────
    st.markdown("### 📥 Export")
    col_exp1, col_exp2, col_exp3 = st.columns(3)

    with col_exp1:
        st.download_button(
            label="📄 Download as TXT",
            data=final_text,
            file_name="transcription.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with col_exp2:
        export_json = json.dumps({
            "text": final_text,
            "metadata": metadata,
            "noise_profile": noise_profile,
            "corrections": state.get("corrections_made", []),
        }, indent=2, default=str)
        st.download_button(
            label="📋 Download as JSON",
            data=export_json,
            file_name="transcription.json",
            mime="application/json",
            use_container_width=True,
        )

    with col_exp3:
        if clean_bytes:
            st.download_button(
                label="🔇 Download Clean Audio",
                data=clean_bytes,
                file_name="clean_audio.wav",
                mime="audio/wav",
                use_container_width=True,
            )

    # Save to history
    if final_text and not any(
        h.get("text") == final_text for h in st.session_state.history
    ):
        from utils.helpers import timestamp_now
        st.session_state.history.append({
            "timestamp": timestamp_now(),
            "text": final_text,
            "metadata": metadata,
        })

    # Reset button
    st.markdown("---")
    if st.button("🔄 Process New Audio", use_container_width=True):
        st.session_state.pipeline_state = None
        st.session_state.completed_steps = set()
        st.session_state.current_step = None
        st.session_state.awaiting_clarification = False
        st.rerun()
