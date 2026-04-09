"""
Clarification Logic — formats issues for user review and applies corrections.

Bridges the gap between detected issues and user interaction in the
LangGraph human-in-the-loop flow.
"""

from utils.helpers import logger


def format_issues_for_user(
    grammar_issues: list[dict],
    ambiguity_flags: list[dict],
) -> str:
    """
    Format all detected issues into a user-friendly message.

    Groups issues by type and severity for clear presentation.

    Args:
        grammar_issues: List of grammar issue dicts from GrammarChecker.
        ambiguity_flags: List of ambiguity flag dicts from AmbiguityDetector.

    Returns:
        Formatted string for display to the user.
    """
    sections = []

    # ── Grammar Issues ───────────────────────────────────────────
    if grammar_issues:
        grammar_lines = ["### 📝 Grammar Issues\n"]
        for i, issue in enumerate(grammar_issues, 1):
            suggestions = ", ".join(
                f'"{s}"' for s in issue.get("suggested_corrections", [])[:3]
            )
            grammar_lines.append(
                f"**{i}.** `{issue['original_text']}` — {issue['message']}\n"
                f"   Suggestions: {suggestions or 'None'} "
                f"(severity: {issue['severity']})"
            )
        sections.append("\n".join(grammar_lines))

    # ── Ambiguity Flags ──────────────────────────────────────────
    if ambiguity_flags:
        # Group by subtype
        by_type = {}
        for flag in ambiguity_flags:
            subtype = flag.get("subtype", "other")
            by_type.setdefault(subtype, []).append(flag)

        ambiguity_lines = ["### ⚠️ Ambiguity Flags\n"]

        if "low_confidence" in by_type:
            ambiguity_lines.append("**Low Confidence Words:**")
            for flag in by_type["low_confidence"]:
                ambiguity_lines.append(
                    f"  - `{flag['flagged_text']}` — {flag['reason']}"
                )

        if "homophone" in by_type:
            ambiguity_lines.append("\n**Possible Homophone Confusion:**")
            for flag in by_type["homophone"]:
                alts = ", ".join(flag.get("suggested_alternatives", []))
                ambiguity_lines.append(
                    f"  - `{flag['flagged_text']}` → could be: {alts}"
                )

        if "incomplete_sentence" in by_type:
            ambiguity_lines.append("\n**Incomplete Sentences:**")
            for flag in by_type["incomplete_sentence"]:
                ambiguity_lines.append(
                    f"  - `{flag['flagged_text']}` — {flag['reason']}"
                )

        if "unclear_word" in by_type:
            ambiguity_lines.append("\n**Unclear Words:**")
            for flag in by_type["unclear_word"]:
                ambiguity_lines.append(
                    f"  - `{flag['flagged_text']}` — {flag['reason']}"
                )

        sections.append("\n".join(ambiguity_lines))

    if not sections:
        return "✅ No issues detected. Text looks good!"

    header = (
        "🔍 **Issues Found in Transcription**\n\n"
        "The following issues were detected. Please review and provide "
        "clarification or corrections:\n"
    )

    return header + "\n\n---\n\n".join(sections)


def generate_clarification_questions(
    grammar_issues: list[dict],
    ambiguity_flags: list[dict],
) -> list[dict]:
    """
    Generate specific questions for the user to answer.

    Returns:
        List of question dicts with id, question, and context.
    """
    questions = []
    q_id = 1

    # Questions for high-severity ambiguities
    high_severity = [
        f for f in ambiguity_flags if f.get("severity") == "high"
    ]
    for flag in high_severity:
        questions.append({
            "id": q_id,
            "question": f'Did you mean "{flag["flagged_text"]}" or something else?',
            "context": flag.get("context", flag.get("reason", "")),
            "flagged_text": flag["flagged_text"],
            "type": flag.get("subtype", "unknown"),
        })
        q_id += 1

    # Questions for homophones
    homophones = [
        f for f in ambiguity_flags
        if f.get("subtype") == "homophone" and f.get("severity") != "high"
    ]
    for flag in homophones:
        alts = flag.get("suggested_alternatives", [])
        options = f'"{flag["flagged_text"]}" or ' + " or ".join(
            f'"{a}"' for a in alts
        )
        questions.append({
            "id": q_id,
            "question": f"Which did you mean: {options}?",
            "context": flag.get("context", ""),
            "flagged_text": flag["flagged_text"],
            "type": "homophone",
        })
        q_id += 1

    return questions


def apply_clarifications(
    original_text: str,
    clarification_text: str,
    grammar_issues: list[dict],
    ambiguity_flags: list[dict],
) -> tuple[str, list[dict]]:
    """
    Apply user clarifications and auto-corrections to the text.

    This function:
    1. Applies grammar suggestions where user didn't provide specific input
    2. Parses user clarification for explicit corrections
    3. Returns the corrected text and a log of changes made

    Args:
        original_text: The original transcribed text.
        clarification_text: User's clarification input.
        grammar_issues: Grammar issues from the checker.
        ambiguity_flags: Ambiguity flags from the detector.

    Returns:
        Tuple of (corrected_text, corrections_log).
    """
    logger.info("Applying user clarifications...")
    corrected = original_text
    corrections_log = []

    # If user provided specific replacements (format: "old -> new")
    if clarification_text:
        lines = clarification_text.strip().split("\n")
        for line in lines:
            line = line.strip()
            if "->" in line:
                parts = line.split("->", 1)
                old = parts[0].strip().strip('"').strip("'")
                new = parts[1].strip().strip('"').strip("'")
                if old and new and old in corrected:
                    corrected = corrected.replace(old, new, 1)
                    corrections_log.append({
                        "type": "user_correction",
                        "original": old,
                        "corrected": new,
                    })
            elif line.lower().startswith("accept"):
                # User accepted the text as-is
                logger.info("User accepted text without changes")
                break

    # Auto-apply high-confidence grammar fixes (single suggestion)
    for issue in grammar_issues:
        suggestions = issue.get("suggested_corrections", [])
        if (
            len(suggestions) == 1
            and issue["severity"] == "high"
            and issue["original_text"] in corrected
        ):
            # Only auto-fix if user didn't already fix it
            already_fixed = any(
                c["original"] == issue["original_text"]
                for c in corrections_log
            )
            if not already_fixed:
                corrected = corrected.replace(
                    issue["original_text"], suggestions[0], 1
                )
                corrections_log.append({
                    "type": "auto_grammar_fix",
                    "original": issue["original_text"],
                    "corrected": suggestions[0],
                    "rule": issue.get("rule_id", ""),
                })

    logger.info(f"Applied {len(corrections_log)} corrections")
    return corrected, corrections_log
