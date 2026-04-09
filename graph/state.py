"""
LangGraph State Definition for Voice-to-Text Pipeline.

Defines the shared state schema that flows through all nodes in the
LangGraph workflow. Each node reads from and writes to this state.
"""

from typing import TypedDict, Optional


class VoiceToTextState(TypedDict, total=False):
    """Shared state for the Voice-to-Text LangGraph pipeline."""

    # ── Audio Input ──────────────────────────────────────────────
    raw_audio_path: str            # Path to the uploaded/recorded audio file
    raw_audio_data: bytes          # Raw audio bytes loaded from file
    audio_format: str              # Original format (wav, mp3, flac, ogg)
    audio_duration: float          # Duration in seconds
    sample_rate: int               # Sample rate in Hz

    # ── Preprocessing ────────────────────────────────────────────
    preprocessed_audio_data: bytes # Audio after normalization & trimming

    # ── Noise Analysis & Removal ─────────────────────────────────
    noise_profile: dict            # Detected noise metadata
    clean_audio_data: bytes        # Audio after noise removal
    background_noise_data: bytes   # Extracted background noise
    noise_removed: bool            # Whether noise removal was performed
    snr_before: float              # Signal-to-Noise Ratio before cleanup
    snr_after: float               # Signal-to-Noise Ratio after cleanup

    # ── Transcription ────────────────────────────────────────────
    selected_language: str         # User-chosen Whisper language code (None = auto-detect)
    transcribed_text: str          # Raw transcribed text from Whisper
    detected_language: str         # Auto-detected language
    word_timestamps: list          # Word-level timing info
    confidence_scores: list        # Per-segment confidence scores
    low_confidence_segments: list  # Segments below threshold
    vocab_corrections: list        # Word substitutions by Indian vocabulary corrector

    # ── Grammar & Ambiguity ──────────────────────────────────────
    grammar_issues: list           # List of grammar issue dicts
    ambiguity_flags: list          # List of ambiguity flag dicts
    has_issues: bool               # True if clarification is needed
    issue_summary: str             # Formatted summary for user display

    # ── Clarification ────────────────────────────────────────────
    clarification_needed: bool     # Flag to pause for human input
    user_clarification: str        # User's clarification text
    clarification_round: int       # Number of clarification rounds done

    # ── Final Output ─────────────────────────────────────────────
    final_output: str              # Final corrected text
    corrections_made: list         # Log of corrections applied
    processing_metadata: dict      # Timing, stats, etc.

    # ── Pipeline Control ─────────────────────────────────────────
    processing_status: str         # Current step label
    error_message: str             # Error description if any step fails
    current_node: str              # Name of the active node
