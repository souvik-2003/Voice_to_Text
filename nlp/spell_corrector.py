"""
Indian Language Spell Corrector.

Uses a two-pass approach:
  1. Direct correction map lookup (fast, exact Whisper error fixes)
  2. Difflib fuzzy closest-match against the vocabulary word set

Only substitutes when similarity >= MATCH_THRESHOLD to avoid false positives.
Works with Unicode scripts (Devanagari, Tamil, Bengali, etc.) out of the box.
"""

import re
import unicodedata
from difflib import get_close_matches

from nlp.indian_vocab import get_vocab
from utils.helpers import logger

# Minimum similarity for fuzzy match acceptance (0–1)
MATCH_THRESHOLD = 0.82

# Languages that use space-separated tokens (all Indian scripts do)
# For RTL scripts like Urdu/Sindhi/Kashmiri we still split on spaces
_SPLIT_PATTERN = re.compile(r'\s+')

# Punctuation pattern to strip before matching (preserve for reattachment)
_PUNCT_STRIP = re.compile(r'^([^\w\u0900-\u109F\u0A00-\u0AFF\u0B00-\u0BFF\u0C00-\u0CFF\u0D00-\u0DFF\u0E00-\u0EFF\u0600-\u06FF\u0980-\u09FF\u0A00-\u0A7F\u0B80-\u0BFF\u0C80-\u0CFF\u0D80-\u0DFF\u1C50-\u1C7F]*)(.*?)([^\w\u0900-\u109F\u0A00-\u0AFF\u0B00-\u0BFF\u0C00-\u0CFF\u0D00-\u0DFF\u0E00-\u0EFF\u0600-\u06FF\u0980-\u09FF\u0A00-\u0A7F\u0B80-\u0BFF\u0C80-\u0CFF\u0D80-\u0DFF\u1C50-\u1C7F]*)$')


def correct_text(text: str, lang_code: str) -> tuple[str, list[dict]]:
    """
    Run vocabulary-based spell correction on transcribed text.

    Args:
        text      : Raw transcribed text (may contain Whisper mis-spellings).
        lang_code : Whisper ISO code (e.g. 'hi', 'ta', 'bn').

    Returns:
        (corrected_text, corrections_log)
        corrections_log is a list of dicts:
          {'original': str, 'corrected': str, 'method': 'direct'|'fuzzy'}
    """
    if not text or not lang_code:
        return text, []

    vocab_entry = get_vocab(lang_code)
    word_set: set = vocab_entry["words"]
    correction_map: dict = vocab_entry["corrections"]

    if not word_set and not correction_map:
        logger.debug(f"No vocabulary found for language: {lang_code}")
        return text, []

    logger.info(f"Running vocab correction for language: {lang_code} "
                f"({len(word_set)} words, {len(correction_map)} direct maps)")

    # Pass 1 — apply direct correction map (whole-text substitution)
    text, direct_log = _apply_correction_map(text, correction_map)

    # Pass 2 — fuzzy per-word correction against vocab set
    if word_set:
        text, fuzzy_log = _fuzzy_correct_words(text, word_set, correction_map)
    else:
        fuzzy_log = []

    corrections = direct_log + fuzzy_log
    if corrections:
        logger.info(f"Vocab correction: {len(corrections)} substitution(s) made")
    else:
        logger.info("Vocab correction: text already correct, no changes needed")

    return text, corrections


def _apply_correction_map(text: str, correction_map: dict) -> tuple[str, list[dict]]:
    """Pass 1 — apply direct error→correct substitutions."""
    log = []
    for wrong, right in correction_map.items():
        if wrong in text and wrong != right:
            text = text.replace(wrong, right)
            log.append({"original": wrong, "corrected": right, "method": "direct"})
    return text, log


def _fuzzy_correct_words(
    text: str,
    word_set: set,
    correction_map: dict,
) -> tuple[str, list[dict]]:
    """Pass 2 — token-level fuzzy matching against the vocab word set."""
    tokens = _split_tokens(text)
    log = []
    result_tokens = []

    vocab_list = list(word_set)   # difflib needs a sequence

    for token in tokens:
        leading, core, trailing = _strip_punctuation(token)

        if not core or _is_numeral(core):
            result_tokens.append(token)
            continue

        # Skip if already in vocab or already corrected by direct pass
        if core in word_set or core in correction_map.values():
            result_tokens.append(token)
            continue

        # Try fuzzy match
        matches = get_close_matches(core, vocab_list, n=1, cutoff=MATCH_THRESHOLD)
        if matches and matches[0] != core:
            best = matches[0]
            log.append({"original": core, "corrected": best, "method": "fuzzy"})
            result_tokens.append(leading + best + trailing)
        else:
            result_tokens.append(token)

    return " ".join(result_tokens), log


def _split_tokens(text: str) -> list[str]:
    """Split text on whitespace, preserving token order."""
    return _SPLIT_PATTERN.split(text.strip())


def _strip_punctuation(token: str) -> tuple[str, str, str]:
    """
    Separate a token into (leading_punct, core_word, trailing_punct).
    e.g. '"नमस्ते,"' → ('"', 'नमस्ते', ',\"')
    """
    m = _PUNCT_STRIP.match(token)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return "", token, ""


def _is_numeral(text: str) -> bool:
    """Return True if the string is a number (Arabic or Indic numerals)."""
    # All Unicode numeric categories
    return all(
        unicodedata.category(ch) in ('Nd', 'Nl', 'No') or ch in '.,-%'
        for ch in text
    )
