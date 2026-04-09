"""
LangGraph Node Functions for the Voice-to-Text Pipeline.

Each function takes the shared VoiceToTextState and returns a partial
state update dict. Nodes are wired together in workflow.py.
"""

import traceback
import numpy as np

from audio.recorder import load_audio_file, load_audio_bytes, audio_to_bytes, bytes_to_audio
from audio.preprocessor import preprocess_audio, compute_audio_features
from audio.noise_reduction import (
    analyze_noise_profile,
    separate_voice_and_noise,
    remove_noise,
    compute_snr,
)
from nlp.transcriber import Transcriber
from nlp.grammar_checker import GrammarChecker, AmbiguityDetector
from nlp.spell_corrector import correct_text as vocab_correct_text
from nlp.clarification import (
    format_issues_for_user,
    generate_clarification_questions,
    apply_clarifications,
)
from utils.helpers import logger, Timer, timestamp_now


# ── Singleton instances (reused across invocations) ──────────────
_transcriber = None
_grammar_checker = None
_ambiguity_detector = None


def _get_transcriber() -> Transcriber:
    global _transcriber
    if _transcriber is None:
        _transcriber = Transcriber()
    return _transcriber


def _get_grammar_checker() -> GrammarChecker:
    global _grammar_checker
    if _grammar_checker is None:
        _grammar_checker = GrammarChecker()
    return _grammar_checker


def _get_ambiguity_detector() -> AmbiguityDetector:
    global _ambiguity_detector
    if _ambiguity_detector is None:
        _ambiguity_detector = AmbiguityDetector()
    return _ambiguity_detector


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 1: Voice Input & Validation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def voice_input_node(state: dict) -> dict:
    """
    Load and preprocess the uploaded audio file.

    Reads the audio from disk, converts to standard format,
    normalizes, trims silence, and stores preprocessed data.
    """
    with Timer("Voice Input & Preprocessing"):
        try:
            raw_audio_path = state.get("raw_audio_path", "")
            raw_audio_data = state.get("raw_audio_data")

            # Load from file path or bytes
            if raw_audio_path:
                audio_data, sr, metadata = load_audio_file(raw_audio_path)
            elif raw_audio_data:
                fmt = state.get("audio_format", "wav")
                audio_data, sr, metadata = load_audio_bytes(raw_audio_data, fmt)
            else:
                return {
                    "error_message": "No audio input provided.",
                    "processing_status": "error",
                    "current_node": "voice_input",
                }

            # Preprocess
            preprocessed = preprocess_audio(audio_data, sr)
            features = compute_audio_features(preprocessed, sr)

            return {
                "raw_audio_data": audio_to_bytes(audio_data, sr),
                "preprocessed_audio_data": audio_to_bytes(preprocessed, sr),
                "audio_duration": metadata["duration_seconds"],
                "sample_rate": sr,
                "audio_format": metadata["original_format"],
                "processing_status": "voice_input_complete",
                "current_node": "voice_input",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Voice input error: {e}\n{traceback.format_exc()}")
            return {
                "error_message": f"Voice input error: {str(e)}",
                "processing_status": "error",
                "current_node": "voice_input",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 2: Noise Separation (Analysis)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def noise_separation_node(state: dict) -> dict:
    """
    Analyze audio and separate voice from background noise.
    """
    with Timer("Noise Separation"):
        try:
            audio_bytes = state.get("preprocessed_audio_data")
            if not audio_bytes:
                return {
                    "error_message": "No preprocessed audio available.",
                    "processing_status": "error",
                    "current_node": "noise_separation",
                }

            audio_data, sr = bytes_to_audio(audio_bytes)

            # Analyze noise profile
            noise_profile = analyze_noise_profile(audio_data, sr)

            # Compute SNR before noise removal
            snr_before = compute_snr(audio_data, sr)

            # Separate voice and noise
            clean_voice, background_noise = separate_voice_and_noise(
                audio_data, sr, noise_profile
            )

            return {
                "noise_profile": noise_profile,
                "clean_audio_data": audio_to_bytes(clean_voice, sr),
                "background_noise_data": audio_to_bytes(background_noise, sr),
                "snr_before": snr_before,
                "processing_status": "noise_separation_complete",
                "current_node": "noise_separation",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Noise separation error: {e}\n{traceback.format_exc()}")
            return {
                "error_message": f"Noise separation error: {str(e)}",
                "processing_status": "error",
                "current_node": "noise_separation",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 3: Noise Removal (Final Cleanup)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def noise_removal_node(state: dict) -> dict:
    """
    Apply final noise removal: bandpass filtering and normalization.
    """
    with Timer("Noise Removal"):
        try:
            clean_bytes = state.get("clean_audio_data")
            if not clean_bytes:
                return {
                    "error_message": "No separated audio available.",
                    "processing_status": "error",
                    "current_node": "noise_removal",
                }

            audio_data, sr = bytes_to_audio(clean_bytes)

            # Final cleanup
            final_clean = remove_noise(audio_data, sr)

            # Compute SNR after
            snr_after = compute_snr(final_clean, sr)

            snr_before = state.get("snr_before", 0)
            logger.info(
                f"SNR improvement: {snr_before:.1f}dB → {snr_after:.1f}dB "
                f"(+{snr_after - snr_before:.1f}dB)"
            )

            return {
                "clean_audio_data": audio_to_bytes(final_clean, sr),
                "noise_removed": True,
                "snr_after": snr_after,
                "processing_status": "noise_removal_complete",
                "current_node": "noise_removal",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Noise removal error: {e}\n{traceback.format_exc()}")
            return {
                "error_message": f"Noise removal error: {str(e)}",
                "processing_status": "error",
                "current_node": "noise_removal",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 4: Transcription
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def transcription_node(state: dict) -> dict:
    """
    Convert clean audio to text using Whisper.
    """
    with Timer("Transcription"):
        try:
            clean_bytes = state.get("clean_audio_data")
            if not clean_bytes:
                return {
                    "error_message": "No clean audio available for transcription.",
                    "processing_status": "error",
                    "current_node": "transcription",
                }

            audio_data, sr = bytes_to_audio(clean_bytes)

            transcriber = _get_transcriber()
            # Use user-selected language code (None = auto-detect)
            selected_language = state.get("selected_language") or None
            result = transcriber.transcribe(audio_data, sr, language=selected_language)

            if not result["text"]:
                return {
                    "transcribed_text": "",
                    "error_message": "No speech detected in the audio.",
                    "processing_status": "error",
                    "current_node": "transcription",
                }

            return {
                "transcribed_text": result["text"],
                "detected_language": result["detected_language"],
                "word_timestamps": result["word_timestamps"],
                "confidence_scores": result["confidence_scores"],
                "low_confidence_segments": result["low_confidence_segments"],
                "processing_status": "transcription_complete",
                "current_node": "transcription",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Transcription error: {e}\n{traceback.format_exc()}")
            return {
                "error_message": f"Transcription error: {str(e)}",
                "processing_status": "error",
                "current_node": "transcription",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 5: Vocabulary & Spell Correction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def vocab_correction_node(state: dict) -> dict:
    """
    Validate and correct transcribed text using Indian Language vocabulary.

    Runs a two-pass correction:
      1. Direct map substitution (known Whisper errors → correct spelling)
      2. Fuzzy closest-match against the per-language word list

    Falls back gracefully if no vocabulary exists for the detected language.
    """
    with Timer("Vocabulary & Spell Correction"):
        try:
            text = state.get("transcribed_text", "")
            if not text.strip():
                return {
                    "vocab_corrections": [],
                    "processing_status": "vocab_correction_complete",
                    "current_node": "vocab_correction",
                }

            # Prefer user-selected language; fall back to auto-detected
            lang_code = (
                state.get("selected_language")
                or state.get("detected_language", "")
            )

            corrected_text, corrections = vocab_correct_text(text, lang_code)

            return {
                "transcribed_text": corrected_text,
                "vocab_corrections": corrections,
                "processing_status": "vocab_correction_complete",
                "current_node": "vocab_correction",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Vocab correction error: {e}\n{traceback.format_exc()}")
            # Non-fatal — return text unchanged
            return {
                "vocab_corrections": [],
                "processing_status": "vocab_correction_complete",
                "current_node": "vocab_correction",
                "error_message": "",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 6: Grammar Check & Ambiguity Detection
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def grammar_check_node(state: dict) -> dict:
    """
    Check transcribed text for grammar issues and ambiguities.
    """
    with Timer("Grammar & Ambiguity Check"):
        try:
            text = state.get("transcribed_text", "")
            if not text:
                return {
                    "has_issues": False,
                    "processing_status": "grammar_check_complete",
                    "current_node": "grammar_check",
                }

            # Grammar check
            checker = _get_grammar_checker()
            grammar_issues = checker.check_grammar(text)

            # Ambiguity detection
            detector = _get_ambiguity_detector()
            low_conf = state.get("low_confidence_segments", [])
            ambiguity_flags = detector.detect_ambiguities(text, low_conf)

            # Determine if clarification is needed
            high_severity_count = sum(
                1 for f in ambiguity_flags if f.get("severity") == "high"
            ) + sum(
                1 for i in grammar_issues if i.get("severity") == "high"
            )

            has_issues = high_severity_count > 0 or len(grammar_issues) > 2

            # Format issues for display
            issue_summary = format_issues_for_user(grammar_issues, ambiguity_flags)

            return {
                "grammar_issues": grammar_issues,
                "ambiguity_flags": ambiguity_flags,
                "has_issues": has_issues,
                "issue_summary": issue_summary,
                "processing_status": "grammar_check_complete",
                "current_node": "grammar_check",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Grammar check error: {e}\n{traceback.format_exc()}")
            return {
                "grammar_issues": [],
                "ambiguity_flags": [],
                "has_issues": False,
                "processing_status": "grammar_check_complete",
                "current_node": "grammar_check",
                "error_message": f"Grammar check warning: {str(e)}",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 6: Clarification Check (Human-in-the-Loop Pause Point)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def clarification_check_node(state: dict) -> dict:
    """
    Prepare clarification request for the user.

    This node sets a flag that signals the Streamlit UI to pause
    the graph and collect user input.
    """
    logger.info("Clarification needed — pausing for user input")

    return {
        "clarification_needed": True,
        "clarification_round": state.get("clarification_round", 0) + 1,
        "processing_status": "awaiting_clarification",
        "current_node": "clarification_check",
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 7: Apply Clarification
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def apply_clarification_node(state: dict) -> dict:
    """
    Apply user's clarification to the transcribed text and re-process.
    """
    with Timer("Apply Clarification"):
        try:
            original_text = state.get("transcribed_text", "")
            clarification = state.get("user_clarification", "")
            grammar_issues = state.get("grammar_issues", [])
            ambiguity_flags = state.get("ambiguity_flags", [])

            corrected_text, corrections_log = apply_clarifications(
                original_text,
                clarification,
                grammar_issues,
                ambiguity_flags,
            )

            return {
                "transcribed_text": corrected_text,
                "corrections_made": state.get("corrections_made", []) + corrections_log,
                "clarification_needed": False,
                "user_clarification": "",
                "has_issues": False,
                "processing_status": "clarification_applied",
                "current_node": "apply_clarification",
                "error_message": "",
            }

        except Exception as e:
            logger.error(f"Clarification error: {e}\n{traceback.format_exc()}")
            return {
                "error_message": f"Clarification error: {str(e)}",
                "processing_status": "error",
                "current_node": "apply_clarification",
            }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Node 8: Final Output
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def final_output_node(state: dict) -> dict:
    """
    Compile the final output with metadata.
    """
    with Timer("Final Output"):
        text = state.get("transcribed_text", "")
        corrections = state.get("corrections_made", [])

        metadata = {
            "timestamp": timestamp_now(),
            "audio_duration": state.get("audio_duration", 0),
            "detected_language": state.get("detected_language", "unknown"),
            "noise_type": state.get("noise_profile", {}).get("noise_type", "unknown"),
            "snr_before": state.get("snr_before", 0),
            "snr_after": state.get("snr_after", 0),
            "corrections_count": len(corrections),
            "clarification_rounds": state.get("clarification_round", 0),
            "word_count": len(text.split()),
        }

        logger.info(
            f"Final output: {metadata['word_count']} words, "
            f"{metadata['corrections_count']} corrections"
        )

        return {
            "final_output": text,
            "processing_metadata": metadata,
            "processing_status": "complete",
            "current_node": "final_output",
        }
