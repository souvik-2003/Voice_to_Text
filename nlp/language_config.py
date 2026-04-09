"""
Indian Language Configuration for VoiceScribe.

Defines all 22 constitutionally official Indian languages with:
  - Whisper-compatible ISO 639-1 language codes
  - Native script names
  - English names and associated states
  - Regional groupings for UI display
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Language Registry
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Each entry:
#   whisper_code : ISO 639-1 code accepted by Whisper / Groq API
#   native_name  : Name in the language's own script
#   english_name : Common English name
#   states       : Primary Indian states/UTs where spoken
#   script       : Writing system name

INDIAN_LANGUAGES: list[dict] = [
    # ── North Indian ─────────────────────────────────────────────
    {
        "whisper_code": "hi",
        "native_name": "हिन्दी",
        "english_name": "Hindi",
        "states": ["Uttar Pradesh", "Madhya Pradesh", "Rajasthan", "Bihar",
                   "Jharkhand", "Chhattisgarh", "Uttarakhand", "Himachal Pradesh",
                   "Haryana", "Delhi"],
        "script": "Devanagari",
        "region": "North",
        "prompt_hint": "यह ऑडियो हिंदी में है।",
    },
    {
        "whisper_code": "ur",
        "native_name": "اردو",
        "english_name": "Urdu",
        "states": ["Jammu & Kashmir", "Telangana"],
        "script": "Nastaliq",
        "region": "North",
        "prompt_hint": "یہ آڈیو اردو میں ہے۔",
    },
    {
        "whisper_code": "pa",
        "native_name": "ਪੰਜਾਬੀ",
        "english_name": "Punjabi",
        "states": ["Punjab", "Chandigarh"],
        "script": "Gurmukhi",
        "region": "North",
        "prompt_hint": "ਇਹ ਆਡੀਓ ਪੰਜਾਬੀ ਵਿੱਚ ਹੈ।",
    },
    {
        "whisper_code": "ks",          # Kashmiri — limited Whisper support, fallback to auto
        "native_name": "कॉशुर",
        "english_name": "Kashmiri",
        "states": ["Jammu & Kashmir"],
        "script": "Sharada / Devanagari",
        "region": "North",
        "prompt_hint": "یہ آڈیو کشمیری میں ہے۔",
    },
    {
        "whisper_code": "sd",          # Sindhi
        "native_name": "سنڌي",
        "english_name": "Sindhi",
        "states": ["Gujarat", "Maharashtra"],
        "script": "Arabic / Devanagari",
        "region": "North",
        "prompt_hint": "هي آڊيو سنڌيء ۾ آهي.",
    },
    {
        "whisper_code": "sa",          # Sanskrit
        "native_name": "संस्कृत",
        "english_name": "Sanskrit",
        "states": ["Uttarakhand"],
        "script": "Devanagari",
        "region": "North",
        "prompt_hint": "इदम् श्रव्यम् संस्कृते अस्ति।",
    },
    {
        "whisper_code": "do",          # Dogri — not in Whisper v3 natively; auto-detect works ok
        "native_name": "डोगरी",
        "english_name": "Dogri",
        "states": ["Jammu & Kashmir"],
        "script": "Devanagari",
        "region": "North",
        "prompt_hint": "एह ओडियो डोगरी च है।",
    },
    {
        "whisper_code": "mai",         # Maithili — whisper uses 'mi' or auto
        "native_name": "मैथिली",
        "english_name": "Maithili",
        "states": ["Bihar", "Jharkhand"],
        "script": "Mithilakshar / Devanagari",
        "region": "North",
        "prompt_hint": "ई ऑडियो मैथिलीमे अछि।",
    },
    {
        "whisper_code": "bho",         # Bhojpuri — auto-detect handles via Hindi model
        "native_name": "भोजपुरी",
        "english_name": "Bhojpuri",
        "states": ["Bihar", "Uttar Pradesh", "Jharkhand"],
        "script": "Devanagari",
        "region": "North",
        "prompt_hint": "ई ऑडियो भोजपुरी में बा।",
    },

    # ── South Indian ─────────────────────────────────────────────
    {
        "whisper_code": "ta",
        "native_name": "தமிழ்",
        "english_name": "Tamil",
        "states": ["Tamil Nadu", "Puducherry"],
        "script": "Tamil",
        "region": "South",
        "prompt_hint": "இந்த ஆடியோ தமிழில் உள்ளது.",
    },
    {
        "whisper_code": "te",
        "native_name": "తెలుగు",
        "english_name": "Telugu",
        "states": ["Andhra Pradesh", "Telangana"],
        "script": "Telugu",
        "region": "South",
        "prompt_hint": "ఈ ఆడియో తెలుగులో ఉంది.",
    },
    {
        "whisper_code": "kn",
        "native_name": "ಕನ್ನಡ",
        "english_name": "Kannada",
        "states": ["Karnataka"],
        "script": "Kannada",
        "region": "South",
        "prompt_hint": "ಈ ಆಡಿಯೋ ಕನ್ನಡದಲ್ಲಿದೆ.",
    },
    {
        "whisper_code": "ml",
        "native_name": "മലയാളം",
        "english_name": "Malayalam",
        "states": ["Kerala", "Lakshadweep"],
        "script": "Malayalam",
        "region": "South",
        "prompt_hint": "ഈ ഓഡിയോ മലയാളത്തിലാണ്.",
    },

    # ── East Indian ──────────────────────────────────────────────
    {
        "whisper_code": "bn",
        "native_name": "বাংলা",
        "english_name": "Bengali",
        "states": ["West Bengal", "Tripura"],
        "script": "Bengali",
        "region": "East",
        "prompt_hint": "এই অডিওটি বাংলায়।",
    },
    {
        "whisper_code": "or",
        "native_name": "ଓଡ଼ିଆ",
        "english_name": "Odia",
        "states": ["Odisha"],
        "script": "Odia",
        "region": "East",
        "prompt_hint": "ଏହି ଅଡ଼ିଓ ଓଡ଼ିଆରେ ଅଛି।",
    },

    # ── West Indian ──────────────────────────────────────────────
    {
        "whisper_code": "gu",
        "native_name": "ગુજરાતી",
        "english_name": "Gujarati",
        "states": ["Gujarat", "Dadra & Nagar Haveli", "Daman & Diu"],
        "script": "Gujarati",
        "region": "West",
        "prompt_hint": "આ ઑડિઓ ગુજરાતીમાં છે.",
    },
    {
        "whisper_code": "mr",
        "native_name": "मराठी",
        "english_name": "Marathi",
        "states": ["Maharashtra", "Goa"],
        "script": "Devanagari",
        "region": "West",
        "prompt_hint": "हे ऑडिओ मराठीत आहे.",
    },
    {
        "whisper_code": "ko",           # Konkani — Whisper uses close neighbour; auto is best
        "native_name": "कोंकणी",
        "english_name": "Konkani",
        "states": ["Goa"],
        "script": "Devanagari / Roman",
        "region": "West",
        "prompt_hint": "हें ऑडिओ कोंकणींत आसा.",
    },

    # ── Northeast Indian ─────────────────────────────────────────
    {
        "whisper_code": "as",
        "native_name": "অসমীয়া",
        "english_name": "Assamese",
        "states": ["Assam"],
        "script": "Assamese (Bengali script)",
        "region": "Northeast",
        "prompt_hint": "এই অডিঅ' অসমীয়াত আছে।",
    },
    {
        "whisper_code": "ne",
        "native_name": "नेपाली",
        "english_name": "Nepali",
        "states": ["Sikkim", "West Bengal"],
        "script": "Devanagari",
        "region": "Northeast",
        "prompt_hint": "यो अडियो नेपालीमा छ।",
    },
    {
        "whisper_code": "mni",          # Manipuri (Meitei) — limited Whisper support
        "native_name": "মৈতৈলোন্",
        "english_name": "Manipuri / Meitei",
        "states": ["Manipur"],
        "script": "Meitei Mayek / Bengali",
        "region": "Northeast",
        "prompt_hint": "অসি অডিঅ মৈতৈলোন্দা অমদি।",
    },
    {
        "whisper_code": "bo",           # Bodo — whisper handles via auto
        "native_name": "बड़ो",
        "english_name": "Bodo",
        "states": ["Assam"],
        "script": "Devanagari",
        "region": "Northeast",
        "prompt_hint": "बि अडिओ बड़ो आव आफा।",
    },
]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Lookup Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Map Whisper code → language dict (for fast lookups)
_CODE_MAP: dict[str, dict] = {lang["whisper_code"]: lang for lang in INDIAN_LANGUAGES}

# Map English name → Whisper code
_NAME_MAP: dict[str, str] = {lang["english_name"]: lang["whisper_code"] for lang in INDIAN_LANGUAGES}


def get_language_by_code(code: str) -> dict | None:
    """Return language dict for a Whisper ISO code, or None if not found."""
    return _CODE_MAP.get(code)


def get_code_by_name(english_name: str) -> str | None:
    """Return Whisper code for a given English language name."""
    return _NAME_MAP.get(english_name)


def get_display_label(lang: dict) -> str:
    """
    Return a human-readable dropdown label.
    Example: 'हिन्दी — Hindi  [hi]'
    """
    return f"{lang['native_name']} — {lang['english_name']}  [{lang['whisper_code']}]"


def get_languages_by_region() -> dict[str, list[dict]]:
    """Return languages grouped by region."""
    grouped: dict[str, list[dict]] = {}
    for lang in INDIAN_LANGUAGES:
        grouped.setdefault(lang["region"], []).append(lang)
    return grouped


def get_full_name_for_code(code: str) -> str:
    """
    Given a detected Whisper language code, return a human-readable string.
    E.g.  'hi'  →  'हिन्दी (Hindi)'
          'unknown' → 'unknown'
    """
    lang = _CODE_MAP.get(code)
    if lang:
        return f"{lang['native_name']} ({lang['english_name']})"
    return code.upper() if code else "Auto-Detected"


def get_prompt_hint(code: str) -> str | None:
    """Return a native-script Whisper prompt hint for a language code."""
    lang = _CODE_MAP.get(code)
    return lang.get("prompt_hint") if lang else None


def get_auto_detect_prompt_hint() -> str:
    """
    Return a multi-script universal prompt hint.
    Passing this to Whisper when language=None heavily biases its decoder
    towards Indian languages, preventing it from hallucinating English
    or foreign languages on noisy Indian audio.
    """
    # "Hello" / "Welcome" in Hindi, Bengali, Tamil, Telugu, Malayalam, Kannada
    return "नमस्ते নমস্কার வணக்கம் నమస్కారం നമസ്കാരം ನಮಸ್ಕಾರ"


# ── Sidebar dropdown data (sorted for consistent display) ─────────
AUTO_DETECT_LABEL = "🌐 Auto-Detect Language"

REGION_EMOJIS = {
    "North": "🏔️",
    "South": "🌴",
    "East": "🌊",
    "West": "🏜️",
    "Northeast": "🍃",
}

SIDEBAR_OPTIONS: list[str] = [AUTO_DETECT_LABEL]
for _region, _langs in get_languages_by_region().items():
    for _lang in _langs:
        SIDEBAR_OPTIONS.append(get_display_label(_lang))

# Map display label → whisper_code for the sidebar
LABEL_TO_CODE: dict[str, str | None] = {AUTO_DETECT_LABEL: None}
for _lang in INDIAN_LANGUAGES:
    LABEL_TO_CODE[get_display_label(_lang)] = _lang["whisper_code"]
