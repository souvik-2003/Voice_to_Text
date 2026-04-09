"""
Grammar Checker & Ambiguity Detector.

Uses language-tool-python for grammar checking and custom rules
for detecting homophones, unclear segments, and ambiguities.
"""

import re
import language_tool_python

from utils.helpers import logger


# ── Common homophones that speech-to-text often confuses ─────────
HOMOPHONES = {
    "there": ["their", "they're"],
    "their": ["there", "they're"],
    "they're": ["there", "their"],
    "to": ["too", "two"],
    "too": ["to", "two"],
    "two": ["to", "too"],
    "your": ["you're"],
    "you're": ["your"],
    "its": ["it's"],
    "it's": ["its"],
    "then": ["than"],
    "than": ["then"],
    "affect": ["effect"],
    "effect": ["affect"],
    "accept": ["except"],
    "except": ["accept"],
    "hear": ["here"],
    "here": ["hear"],
    "right": ["write", "rite"],
    "write": ["right", "rite"],
    "know": ["no"],
    "no": ["know"],
    "weather": ["whether"],
    "whether": ["weather"],
    "where": ["wear", "were"],
    "wear": ["where", "were"],
    "brake": ["break"],
    "break": ["brake"],
}

# Rule categories to ignore (common in spoken language)
IGNORED_RULE_IDS = {
    "UPPERCASE_SENTENCE_START",
    "COMMA_PARENTHESIS_WHITESPACE",
    "SENTENCE_FRAGMENT",
    "EN_UNPAIRED_BRACKETS",
}


class GrammarChecker:
    """
    Grammar and spelling checker using LanguageTool.
    """

    def __init__(self, language: str = "en-US"):
        """
        Initialize LanguageTool.

        Args:
            language: Language code for grammar rules.
        """
        self.language = language
        self._tool = None

    @property
    def tool(self) -> language_tool_python.LanguageTool:
        """Lazy-load LanguageTool on first use."""
        if self._tool is None:
            logger.info(f"Loading LanguageTool ({self.language})...")
            self._tool = language_tool_python.LanguageTool(self.language)
            logger.info("LanguageTool loaded")
        return self._tool

    def check_grammar(self, text: str) -> list[dict]:
        """
        Run grammar check on text.

        Args:
            text: The transcribed text to check.

        Returns:
            List of issue dicts.
        """
        if not text.strip():
            return []

        logger.info("Running grammar check...")
        matches = self.tool.check(text)

        issues = []
        for match in matches:
            # Skip rules that are common in speech
            if match.ruleId in IGNORED_RULE_IDS:
                continue

            issue = {
                "type": "grammar",
                "original_text": text[match.offset : match.offset + match.errorLength],
                "suggested_corrections": match.replacements[:5],
                "rule_id": match.ruleId,
                "category": match.category,
                "message": match.message,
                "position": {
                    "start": match.offset,
                    "end": match.offset + match.errorLength,
                },
                "severity": self._classify_severity(match),
            }
            issues.append(issue)

        logger.info(f"Found {len(issues)} grammar issues")
        return issues

    @staticmethod
    def _classify_severity(match) -> str:
        """Classify issue severity based on category."""
        category = match.category.lower() if match.category else ""
        if "typo" in category or "spell" in category:
            return "high"
        elif "grammar" in category:
            return "medium"
        else:
            return "low"

    def close(self):
        """Shut down the LanguageTool server."""
        if self._tool is not None:
            self._tool.close()
            self._tool = None


class AmbiguityDetector:
    """
    Detects ambiguities in transcribed text: homophones, low-confidence
    words, incomplete sentences, and unclear terms.
    """

    def detect_ambiguities(
        self,
        text: str,
        low_confidence_segments: list[dict] = None,
    ) -> list[dict]:
        """
        Detect potential ambiguities in transcribed text.

        Args:
            text: The transcribed text.
            low_confidence_segments: Segments flagged as low confidence
                                     by the transcriber.

        Returns:
            List of ambiguity flag dicts.
        """
        if not text.strip():
            return []

        logger.info("Detecting ambiguities...")
        flags = []

        # 1. Check for homophone confusion
        flags.extend(self._check_homophones(text))

        # 2. Flag low-confidence segments from transcription
        if low_confidence_segments:
            flags.extend(self._flag_low_confidence(low_confidence_segments))

        # 3. Detect incomplete or trailing sentences
        flags.extend(self._detect_incomplete_sentences(text))

        # 4. Detect unclear/unusual words
        flags.extend(self._detect_unclear_words(text))

        logger.info(f"Found {len(flags)} ambiguity flags")
        return flags

    def _check_homophones(self, text: str) -> list[dict]:
        """Flag words that could be homophone confusion."""
        flags = []
        words = text.lower().split()

        for i, word in enumerate(words):
            clean_word = re.sub(r"[^\w']", "", word)
            if clean_word in HOMOPHONES:
                # Get surrounding context
                context_start = max(0, i - 3)
                context_end = min(len(words), i + 4)
                context = " ".join(words[context_start:context_end])

                flags.append({
                    "type": "ambiguity",
                    "subtype": "homophone",
                    "flagged_text": clean_word,
                    "reason": f"Possible homophone confusion: could be "
                              f"{', '.join(HOMOPHONES[clean_word])}",
                    "context": context,
                    "suggested_alternatives": HOMOPHONES[clean_word],
                    "severity": "medium",
                    "word_index": i,
                })

        return flags

    def _flag_low_confidence(self, segments: list[dict]) -> list[dict]:
        """Convert low-confidence transcription segments to ambiguity flags."""
        flags = []
        for seg in segments:
            word = seg.get("word", seg.get("segment_text", ""))
            if not word:
                continue

            flags.append({
                "type": "ambiguity",
                "subtype": "low_confidence",
                "flagged_text": word,
                "reason": f"Low transcription confidence "
                          f"({seg.get('probability', seg.get('confidence', 0)):.1%})",
                "severity": "high",
                "start_time": seg.get("start"),
                "end_time": seg.get("end"),
            })

        return flags

    def _detect_incomplete_sentences(self, text: str) -> list[dict]:
        """Detect trailing/incomplete sentences."""
        flags = []
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if sentences:
            last = sentences[-1]
            words_in_last = last.split()
            if len(words_in_last) < 3 and not text.rstrip().endswith((".", "!", "?")):
                flags.append({
                    "type": "ambiguity",
                    "subtype": "incomplete_sentence",
                    "flagged_text": last,
                    "reason": "Sentence appears incomplete or trailing",
                    "severity": "medium",
                })

        return flags

    def _detect_unclear_words(self, text: str) -> list[dict]:
        """Detect unusual character sequences that may be transcription errors."""
        flags = []
        words = text.split()

        for i, word in enumerate(words):
            clean = re.sub(r"[^\w]", "", word)
            if not clean:
                continue

            # Check for single-character words (excluding 'I', 'a')
            if len(clean) == 1 and clean.lower() not in {"i", "a"}:
                flags.append({
                    "type": "ambiguity",
                    "subtype": "unclear_word",
                    "flagged_text": word,
                    "reason": "Single character word — possible transcription error",
                    "severity": "low",
                    "word_index": i,
                })

            # Check for excessive consonant clusters (likely gibberish)
            if re.search(r'[bcdfghjklmnpqrstvwxyz]{5,}', clean.lower()):
                flags.append({
                    "type": "ambiguity",
                    "subtype": "unclear_word",
                    "flagged_text": word,
                    "reason": "Unusual word — possible transcription error",
                    "severity": "high",
                    "word_index": i,
                })

        return flags
