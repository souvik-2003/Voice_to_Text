"""
Speech-to-Text Transcriber with Groq Whisper API + local faster-whisper fallback.

Uses Groq's free, ultra-fast Whisper API as the primary backend.
Falls back to local faster-whisper if Groq is unavailable.
"""

import io
import os
import math
import tempfile
import numpy as np
import soundfile as sf

from utils.helpers import logger, get_whisper_model_size, get_confidence_threshold
from nlp.language_config import get_prompt_hint, get_auto_detect_prompt_hint

class Transcriber:
    """
    Speech-to-text engine with dual backend support:
      1. Groq Whisper API (free, fast, cloud)
      2. Local faster-whisper (offline fallback)
    """

    def __init__(self, model_size: str = None, backend: str = None):
        """
        Initialize the transcriber.

        Args:
            model_size: Whisper model size (for local backend).
            backend: 'groq', 'local', or 'auto' (default).
                     'auto' uses Groq if API key is set, else local.
        """
        self.model_size = model_size or get_whisper_model_size()
        self.confidence_threshold = get_confidence_threshold()
        self._local_model = None

        # Determine backend
        if backend is None or backend == "auto":
            groq_key = os.getenv("GROQ_API_KEY", "").strip()
            self.backend = "groq" if groq_key else "local"
        else:
            self.backend = backend

        logger.info(f"Transcriber backend: {self.backend}")

    def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        language: str = None,
    ) -> dict:
        """
        Transcribe audio to text using the configured backend.

        Args:
            audio_data: Audio as numpy array (float32, mono, 16 kHz).
            sample_rate: Sample rate (should be 16000).
            language: Language code (e.g., 'en'). None = auto-detect.

        Returns:
            Dict with text, detected_language, confidence_scores,
            word_timestamps, and low_confidence_segments.
        """
        if self.backend == "groq":
            try:
                return self._transcribe_groq(audio_data, sample_rate, language)
            except Exception as e:
                logger.warning(f"Groq transcription failed: {e}. Falling back to local.")
                return self._transcribe_local(audio_data, sample_rate, language)
        else:
            return self._transcribe_local(audio_data, sample_rate, language)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Groq Whisper API Backend
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _transcribe_groq(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        language: str = None,
    ) -> dict:
        """Transcribe using Groq's free Whisper API."""
        from groq import Groq

        logger.info("Transcribing with Groq Whisper API (whisper-large-v3-turbo)...")

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        # Convert numpy array to WAV bytes for the API
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, sample_rate, format="WAV", subtype="PCM_16")
        buffer.seek(0)

        # Build optional Indic-script prompt hint for better accuracy
        if language:
            prompt = get_prompt_hint(language)
        else:
            # Multi-script hint to bias auto-detect towards Indian languages
            prompt = get_auto_detect_prompt_hint()

        # Call Groq API with verbose JSON for word-level timestamps
        transcription = client.audio.transcriptions.create(
            file=("audio.wav", buffer, "audio/wav"),
            model="whisper-large-v3-turbo",
            language=language,
            prompt=prompt,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
            temperature=0.0,
        )

        # Parse response
        text = transcription.text or ""
        detected_language = getattr(transcription, "language", language or "en")

        # Extract word timestamps
        all_word_timestamps = []
        low_confidence_segments = []

        words = getattr(transcription, "words", None) or []
        for w in words:
            word_info = {
                "word": w.word.strip() if hasattr(w, "word") else str(w.get("word", "")).strip(),
                "start": w.start if hasattr(w, "start") else w.get("start", 0),
                "end": w.end if hasattr(w, "end") else w.get("end", 0),
                "probability": 0.9,  # Groq doesn't return per-word confidence
            }
            all_word_timestamps.append(word_info)

        # Extract segment-level confidence
        all_confidence_scores = []
        segments = getattr(transcription, "segments", None) or []
        for seg in segments:
            seg_text = seg.text.strip() if hasattr(seg, "text") else str(seg.get("text", "")).strip()
            avg_logprob = seg.avg_logprob if hasattr(seg, "avg_logprob") else seg.get("avg_logprob", -0.2)
            no_speech_prob = seg.no_speech_prob if hasattr(seg, "no_speech_prob") else seg.get("no_speech_prob", 0)
            confidence = math.exp(avg_logprob) if avg_logprob else 0.8

            all_confidence_scores.append({
                "segment_id": seg.id if hasattr(seg, "id") else seg.get("id", 0),
                "start": seg.start if hasattr(seg, "start") else seg.get("start", 0),
                "end": seg.end if hasattr(seg, "end") else seg.get("end", 0),
                "text": seg_text,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob,
                "confidence": round(confidence, 3),
            })

            # Flag low-confidence segments
            if confidence < self.confidence_threshold:
                low_confidence_segments.append({
                    "segment_text": seg_text,
                    "start": seg.start if hasattr(seg, "start") else seg.get("start", 0),
                    "end": seg.end if hasattr(seg, "end") else seg.get("end", 0),
                    "confidence": round(confidence, 3),
                    "reason": "low_segment_confidence",
                })

        if not text.strip():
            logger.warning("No speech detected in audio (Groq)")
            return {
                "text": "",
                "detected_language": detected_language,
                "language_probability": 0.0,
                "confidence_scores": [],
                "word_timestamps": [],
                "low_confidence_segments": [{
                    "reason": "no_speech_detected",
                    "message": "No speech was detected in the audio.",
                }],
            }

        logger.info(
            f"Groq transcription complete: {len(text)} chars, "
            f"{len(all_word_timestamps)} words"
        )

        return {
            "text": text,
            "detected_language": detected_language,
            "language_probability": 0.95,
            "confidence_scores": all_confidence_scores,
            "word_timestamps": all_word_timestamps,
            "low_confidence_segments": low_confidence_segments,
        }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Local faster-whisper Backend (Fallback)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @property
    def local_model(self):
        """Lazy-load the local Whisper model on first use."""
        if self._local_model is None:
            from faster_whisper import WhisperModel
            logger.info(f"Loading local Whisper model: {self.model_size}")
            self._local_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
            logger.info("Local Whisper model loaded successfully")
        return self._local_model

    def _transcribe_local(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        language: str = None,
    ) -> dict:
        """Transcribe using local faster-whisper."""
        logger.info(f"Transcribing with local faster-whisper ({self.model_size})...")

        # Native-script prompt improves Indic language accuracy
        if language:
            initial_prompt = get_prompt_hint(language)
        else:
            initial_prompt = get_auto_detect_prompt_hint()

        segments_gen, info = self.local_model.transcribe(
            audio_data,
            language=language,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            initial_prompt=initial_prompt,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=300,
            ),
        )

        detected_language = info.language
        language_probability = info.language_probability

        full_text_parts = []
        all_confidence_scores = []
        all_word_timestamps = []
        low_confidence_segments = []

        for segment in segments_gen:
            full_text_parts.append(segment.text.strip())
            seg_confidence = self._logprob_to_confidence(segment.avg_logprob)

            all_confidence_scores.append({
                "segment_id": segment.id,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
                "confidence": round(seg_confidence, 3),
            })

            if segment.words:
                for word in segment.words:
                    all_word_timestamps.append({
                        "word": word.word.strip(),
                        "start": word.start,
                        "end": word.end,
                        "probability": word.probability,
                    })
                    if word.probability < self.confidence_threshold:
                        low_confidence_segments.append({
                            "word": word.word.strip(),
                            "start": word.start,
                            "end": word.end,
                            "probability": round(word.probability, 3),
                            "reason": "low_transcription_confidence",
                        })

            if seg_confidence < self.confidence_threshold:
                low_confidence_segments.append({
                    "segment_text": segment.text.strip(),
                    "start": segment.start,
                    "end": segment.end,
                    "confidence": round(seg_confidence, 3),
                    "reason": "low_segment_confidence",
                })

        full_text = " ".join(full_text_parts)

        if not full_text.strip():
            logger.warning("No speech detected in audio (local)")
            return {
                "text": "",
                "detected_language": detected_language,
                "language_probability": round(language_probability, 3),
                "confidence_scores": [],
                "word_timestamps": [],
                "low_confidence_segments": [{
                    "reason": "no_speech_detected",
                    "message": "No speech was detected in the audio.",
                }],
            }

        logger.info(
            f"Local transcription complete: {len(full_text)} chars, "
            f"{len(all_word_timestamps)} words"
        )

        return {
            "text": full_text,
            "detected_language": detected_language,
            "language_probability": round(language_probability, 3),
            "confidence_scores": all_confidence_scores,
            "word_timestamps": all_word_timestamps,
            "low_confidence_segments": low_confidence_segments,
        }

    @staticmethod
    def _logprob_to_confidence(avg_logprob: float) -> float:
        """Convert average log probability to a 0-1 confidence score."""
        return math.exp(avg_logprob)
