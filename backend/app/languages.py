"""Extensible language registry (all 22 Indian Eighth Schedule languages + English),
command recognition, and localized response templates kept separate from computer-vision logic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.models.schemas import (
    CommandIntent,
    LanguageEntry,
    OfflineCapability,
    SpeechOutputCapability,
    SpeechRecognitionCapability,
)

# Complete registry: English + all 22 Indian Eighth Schedule languages.
# Only en, hi, kn are marked demonstrable=True; others honestly document
# experimental STT or unsupported status and lack verified response templates.
LANGUAGE_REGISTRY: dict[str, LanguageEntry] = {
    "en": LanguageEntry(
        code="en",
        name="English",
        native_name="English",
        eighth_schedule=False,
        demonstrable=True,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="demonstrable",
            whisper_code="en",
            notes="Supported by multilingual Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["en-IN", "en-US", "en-GB", "en"],
            templates_available=True,
            notes="Uses installed browser Web Speech API English voices.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=True,
        ),
    ),
    "as": LanguageEntry(
        code="as",
        name="Assamese",
        native_name="অসমীয়া",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="as",
            notes="Present in Whisper multilingual vocabulary; not verified for SAATHI commands.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["as-IN", "as"],
            templates_available=False,
            notes="Browser voice availability varies; localized SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "bn": LanguageEntry(
        code="bn",
        name="Bengali",
        native_name="বাংলা",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="bn",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["bn-IN", "bn-BD", "bn"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet verified.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "brx": LanguageEntry(
        code="brx",
        name="Bodo",
        native_name="बड़ो",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["brx-IN", "brx"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "doi": LanguageEntry(
        code="doi",
        name="Dogri",
        native_name="डोगरी",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["doi-IN", "doi"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "gu": LanguageEntry(
        code="gu",
        name="Gujarati",
        native_name="ગુજરાતી",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="gu",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["gu-IN", "gu"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "hi": LanguageEntry(
        code="hi",
        name="Hindi",
        native_name="हिन्दी",
        eighth_schedule=True,
        demonstrable=True,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="demonstrable",
            whisper_code="hi",
            notes="Supported by multilingual Faster-Whisper base model with SAATHI command mapping.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["hi-IN", "hi"],
            templates_available=True,
            notes="Uses installed browser Web Speech hi-IN voice when available on device.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=True,
        ),
    ),
    "kn": LanguageEntry(
        code="kn",
        name="Kannada",
        native_name="ಕನ್ನಡ",
        eighth_schedule=True,
        demonstrable=True,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="demonstrable",
            whisper_code="kn",
            notes="Supported by multilingual Faster-Whisper base model with SAATHI command mapping.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["kn-IN", "kn"],
            templates_available=True,
            notes="Uses installed browser Web Speech kn-IN voice when available on device.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=True,
        ),
    ),
    "ks": LanguageEntry(
        code="ks",
        name="Kashmiri",
        native_name="कॉशुर / کٲشُر",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["ks-IN", "ks"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "kok": LanguageEntry(
        code="kok",
        name="Konkani",
        native_name="कोंकणी",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["kok-IN", "kok"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "mai": LanguageEntry(
        code="mai",
        name="Maithili",
        native_name="मैथिली",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["mai-IN", "mai"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "ml": LanguageEntry(
        code="ml",
        name="Malayalam",
        native_name="മലയാളം",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="ml",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["ml-IN", "ml"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "mni": LanguageEntry(
        code="mni",
        name="Manipuri (Meitei)",
        native_name="মৈতৈলোন্",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["mni-IN", "mni"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "mr": LanguageEntry(
        code="mr",
        name="Marathi",
        native_name="मराठी",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="mr",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["mr-IN", "mr"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "ne": LanguageEntry(
        code="ne",
        name="Nepali",
        native_name="नेपाली",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="ne",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["ne-NP", "ne-IN", "ne"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "or": LanguageEntry(
        code="or",
        name="Odia",
        native_name="ଓଡ଼ିଆ",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["or-IN", "or"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "pa": LanguageEntry(
        code="pa",
        name="Punjabi",
        native_name="ਪੰਜਾਬੀ",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="pa",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["pa-IN", "pa"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "sa": LanguageEntry(
        code="sa",
        name="Sanskrit",
        native_name="संस्कृतम्",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="sa",
            notes="Present in Whisper multilingual vocabulary; limited accuracy.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["sa-IN", "sa"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "sat": LanguageEntry(
        code="sat",
        name="Santali",
        native_name="ᱥᱟᱱᱛᱟᱲᱤ",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=False,
            tier="unsupported",
            whisper_code=None,
            notes="Not supported by Faster-Whisper base model.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["sat-IN", "sat"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=False,
            templates_available=False,
        ),
    ),
    "sd": LanguageEntry(
        code="sd",
        name="Sindhi",
        native_name="سنڌي",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="sd",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["sd-IN", "sd"],
            templates_available=False,
            notes="Standard browser Web Speech voices are generally unavailable.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "ta": LanguageEntry(
        code="ta",
        name="Tamil",
        native_name="தமிழ்",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="ta",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["ta-IN", "ta"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "te": LanguageEntry(
        code="te",
        name="Telugu",
        native_name="తెలుగు",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="te",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["te-IN", "te"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
    "ur": LanguageEntry(
        code="ur",
        name="Urdu",
        native_name="اردو",
        eighth_schedule=True,
        demonstrable=False,
        speech_recognition=SpeechRecognitionCapability(
            supported=True,
            tier="experimental",
            whisper_code="ur",
            notes="Present in Whisper multilingual vocabulary; not yet verified in SAATHI MVP.",
        ),
        speech_output=SpeechOutputCapability(
            bcp47_tags=["ur-IN", "ur-PK", "ur"],
            templates_available=False,
            notes="Depends on device OS voices; SAATHI templates not yet added.",
        ),
        offline_available=OfflineCapability(
            stt_offline_after_download=True,
            templates_available=False,
        ),
    ),
}

DEMONSTRABLE_LANGUAGES = ("en", "hi", "kn")


def normalize_language_code(code: str | None) -> str:
    """Normalize a BCP-47 or short language code to a supported template language or registry code."""
    if not code:
        return "en"
    base = code.strip().lower().split("-")[0].split("_")[0]
    if base in LANGUAGE_REGISTRY:
        return base
    return "en"


def get_template_language(code: str | None) -> str:
    """Return a language code that has localized templates (en, hi, kn), falling back to en."""
    norm = normalize_language_code(code)
    return norm if norm in DEMONSTRABLE_LANGUAGES else "en"


# Common COCO class translations for English, Hindi, and Kannada.
# Rare COCO classes fall back cleanly to their English label.
OBJECT_TRANSLATIONS: dict[str, dict[str, tuple[str, str]]] = {
    "person": {"en": ("person", "people"), "hi": ("व्यक्ति", "लोग"), "kn": ("ವ್ಯಕ್ತಿ", "ಜನರು")},
    "chair": {"en": ("chair", "chairs"), "hi": ("कुर्सी", "कुर्सियाँ"), "kn": ("ಕುರ್ಚಿ", "ಕುರ್ಚಿಗಳು")},
    "couch": {"en": ("sofa", "sofas"), "hi": ("सोफ़ा", "सोफ़े"), "kn": ("ಸೋಫಾ", "ಸೋಫಾಗಳು")},
    "bed": {"en": ("bed", "beds"), "hi": ("बिस्तर", "बिस्तर"), "kn": ("ಹಾಸಿಗೆ", "ಹಾಸಿಗೆಗಳು")},
    "dining table": {"en": ("table", "tables"), "hi": ("मेज़", "मेज़ें"), "kn": ("ಮೇಜು", "ಮೇಜುಗಳು")},
    "bottle": {"en": ("bottle", "bottles"), "hi": ("बोतल", "बोतलें"), "kn": ("ಬಾಟಲಿ", "ಬಾಟಲಿಗಳು")},
    "cup": {"en": ("cup", "cups"), "hi": ("कप", "कप"), "kn": ("ಕಪ್", "ಕಪ್‌ಗಳು")},
    "bowl": {"en": ("bowl", "bowls"), "hi": ("कटोरा", "कटोरे"), "kn": ("ಬಟ್ಟಲು", "ಬಟ್ಟಲುಗಳು")},
    "cell phone": {"en": ("phone", "phones"), "hi": ("फ़ोन", "फ़ोन"), "kn": ("ಫೋನ್", "ಫೋನ್‌ಗಳು")},
    "laptop": {"en": ("laptop", "laptops"), "hi": ("लैपटॉप", "लैपटॉप"), "kn": ("ಲ್ಯಾಪ್‌ಟಾಪ್", "ಲ್ಯಾಪ್‌ಟಾಪ್‌ಗಳು")},
    "book": {"en": ("book", "books"), "hi": ("किताब", "किताबें"), "kn": ("ಪುಸ್ತಕ", "ಪುಸ್ತಕಗಳು")},
    "backpack": {"en": ("backpack", "backpacks"), "hi": ("बैग", "बैग"), "kn": ("ಬ್ಯಾಗ್", "ಬ್ಯಾಗ್‌ಗಳು")},
    "handbag": {"en": ("handbag", "handbags"), "hi": ("हैंडबैग", "हैंडबैग"), "kn": ("ಹ್ಯಾಂಡ್‌ಬ್ಯಾಗ್", "ಹ್ಯಾಂಡ್‌ಬ್ಯಾಗ್‌ಗಳು")},
    "suitcase": {"en": ("suitcase", "suitcases"), "hi": ("सूटकेस", "सूटकेस"), "kn": ("ಸೂಟ್‌ಕೇಸ್", "ಸೂಟ್‌ಕೇಸ್‌ಗಳು")},
    "tv": {"en": ("screen", "screens"), "hi": ("स्क्रीन", "स्क्रीन"), "kn": ("ಪರದೆ", "ಪರದೆಗಳು")},
    "keyboard": {"en": ("keyboard", "keyboards"), "hi": ("कीबोर्ड", "कीबोर्ड"), "kn": ("ಕೀಬೋರ್ಡ್", "ಕೀಬೋರ್ಡ್‌ಗಳು")},
    "mouse": {"en": ("mouse", "mice"), "hi": ("माउस", "माउस"), "kn": ("ಮೌಸ್", "ಮೌಸ್‌ಗಳು")},
    "car": {"en": ("car", "cars"), "hi": ("कार", "कारें"), "kn": ("ಕಾರು", "ಕಾರುಗಳು")},
    "bicycle": {"en": ("bicycle", "bicycles"), "hi": ("साइकिल", "साइकिलें"), "kn": ("ಸೈಕಲ್", "ಸೈಕಲ್‌ಗಳು")},
    "motorcycle": {"en": ("motorcycle", "motorcycles"), "hi": ("मोटरसाइकिल", "मोटरसाइकिलें"), "kn": ("ಬೈಕ್", "ಬೈಕ್‌ಗಳು")},
    "bus": {"en": ("bus", "buses"), "hi": ("बस", "बसें"), "kn": ("ಬಸ್", "ಬಸ್‌ಗಳು")},
    "dog": {"en": ("dog", "dogs"), "hi": ("कुत्ता", "कुत्ते"), "kn": ("ನಾಯಿ", "ನಾಯಿಗಳು")},
    "cat": {"en": ("cat", "cats"), "hi": ("बिल्ली", "बिल्लियाँ"), "kn": ("ಬೆಕ್ಕು", "ಬೆಕ್ಕುಗಳು")},
    "umbrella": {"en": ("umbrella", "umbrellas"), "hi": ("छाता", "छाते"), "kn": ("ಕೊಡೆ", "ಕೊಡೆಗಳು")},
    "clock": {"en": ("clock", "clocks"), "hi": ("घड़ी", "घड़ियाँ"), "kn": ("ಗಡಿಯಾರ", "ಗಡಿಯಾರಗಳು")},
    "potted plant": {"en": ("plant", "plants"), "hi": ("पौधा", "पौधे"), "kn": ("ಗಿಡ", "ಗಿಡಗಳು")},
    "spoon": {"en": ("spoon", "spoons"), "hi": ("चम्मच", "चम्मच"), "kn": ("ಚಮಚ", "ಚಮಚಗಳು")},
    "fork": {"en": ("fork", "forks"), "hi": ("काँटा", "काँटे"), "kn": ("ಫೋರ್ಕ್", "ಫೋರ್ಕ್‌ಗಳು")},
    "knife": {"en": ("knife", "knives"), "hi": ("चाकू", "चाकू"), "kn": ("ಚಾಕು", "ಚಾಕುಗಳು")},
    "apple": {"en": ("apple", "apples"), "hi": ("सेब", "सेब"), "kn": ("ಸೇಬು", "ಸೇಬುಗಳು")},
    "banana": {"en": ("banana", "bananas"), "hi": ("केला", "केले"), "kn": ("ಬಾಳೆಹಣ್ಣು", "ಬಾಳೆಹಣ್ಣುಗಳು")},
    "glasses": {"en": ("glasses", "glasses"), "hi": ("चश्मा", "चश्मे"), "kn": ("ಕನ್ನಡಕ", "ಕನ್ನಡಕಗಳು")},
    # --- New canonical SAATHI vocabulary (Objects365 / YOLOE-26 classes) ---
    "headphones": {"en": ("headphones", "headphones"), "hi": ("हेडफ़ोन", "हेडफ़ोन"), "kn": ("ಹೆಡ್‌ಫೋನ್", "ಹೆಡ್‌ಫೋನ್‌ಗಳು")},
    "earphones":  {"en": ("earphones",  "earphones"),  "hi": ("ईयरफ़ोन",  "ईयरफ़ोन"),  "kn": ("ಇಯರ್‌ಫೋನ್", "ಇಯರ್‌ಫೋನ್‌ಗಳು")},
    "fan":        {"en": ("fan",        "fans"),        "hi": ("पंखा",    "पंखे"),    "kn": ("ಫ್ಯಾನ್",    "ಫ್ಯಾನ್‌ಗಳು")},
    "shoes":      {"en": ("shoes",      "shoes"),       "hi": ("जूते",    "जूते"),    "kn": ("ಶೂ",        "ಶೂಗಳು")},
    "pen":        {"en": ("pen",        "pens"),        "hi": ("कलम",     "कलमें"),   "kn": ("ಪೆನ್",      "ಪೆನ್‌ಗಳು")},
    "spectacles": {"en": ("spectacles", "spectacles"),  "hi": ("चश्मा",   "चश्मे"),   "kn": ("ಕನ್ನಡಕ",    "ಕನ್ನಡಕಗಳು")},
    "key":        {"en": ("key",        "keys"),        "hi": ("चाबी",    "चाबियाँ"), "kn": ("ಕೀ",        "ಕೀಗಳು")},
    "charger":    {"en": ("charger",    "chargers"),    "hi": ("चार्जर",  "चार्जर"),  "kn": ("ಚಾರ್ಜರ್",   "ಚಾರ್ಜರ್‌ಗಳು")},
    "cable":      {"en": ("cable",      "cables"),      "hi": ("केबल",    "केबल"),    "kn": ("ಕೇಬಲ್",     "ಕೇಬಲ್‌ಗಳು")},
    "wallet":     {"en": ("wallet",     "wallets"),     "hi": ("बटुआ",    "बटुए"),    "kn": ("ಪರ್ಸ್",     "ಪರ್ಸ್‌ಗಳು")},
    "door":       {"en": ("door",       "doors"),       "hi": ("दरवाज़ा",  "दरवाज़े"),  "kn": ("ಬಾಗಿಲು",    "ಬಾಗಿಲುಗಳು")},
    "window":     {"en": ("window",     "windows"),     "hi": ("खिड़की",  "खिड़कियाँ"), "kn": ("ಕಿಟಕಿ",     "ಕಿಟಕಿಗಳು")},
    "notebook":   {"en": ("notebook",   "notebooks"),   "hi": ("नोटबुक",  "नोटबुक"),  "kn": ("ನೋಟ್‌ಬುಕ್", "ನೋಟ್‌ಬುಕ್‌ಗಳು")},
    "remote":     {"en": ("remote",     "remotes"),     "hi": ("रिमोट",   "रिमोट"),   "kn": ("ರಿಮೋಟ್",    "ರಿಮೋಟ್‌ಗಳು")},
    "bag":        {"en": ("bag",        "bags"),        "hi": ("थैला",    "थैले"),    "kn": ("ಚೀಲ",       "ಚೀಲಗಳು")},
    "trash bin":  {"en": ("bin",        "bins"),        "hi": ("कूड़ेदान", "कूड़ेदान"), "kn": ("ಕಸದ ಬುಟ್ಟಿ", "ಕಸದ ಬುಟ್ಟಿಗಳು")},
    "cabinet":    {"en": ("cabinet",    "cabinets"),    "hi": ("अलमारी",  "अलमारियाँ"), "kn": ("ಕ್ಯಾಬಿನೆಟ್", "ಕ್ಯಾಬಿನೆಟ್‌ಗಳು")},
    "power outlet": {"en": ("power outlet", "power outlets"), "hi": ("सॉकेट", "सॉकेट"), "kn": ("ಸಾಕೆಟ್", "ಸಾಕೆಟ್‌ಗಳು")},
    "mirror":     {"en": ("mirror",     "mirrors"),     "hi": ("दर्पण",   "दर्पण"),   "kn": ("ಕನ್ನಡಿ",    "ಕನ್ನಡಿಗಳು")},
    "lamp":       {"en": ("lamp",       "lamps"),       "hi": ("दीपक",    "दीपक"),    "kn": ("ದೀಪ",       "ದೀಪಗಳು")},
}


def translate_object_name(class_name: str, count: int, language: str) -> str:
    """Return localized singular or plural object label for en, hi, kn."""
    lang = get_template_language(language)
    entry = OBJECT_TRANSLATIONS.get(class_name)
    if entry and lang in entry:
        singular, plural = entry[lang]
        return singular if count == 1 else plural
    if count == 1:
        return class_name
    return f"{class_name}s" if not class_name.endswith("s") else class_name


_SWITCH_LANGUAGE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("hi", (
        r"\bswitch to hindi\b",
        r"\bspeak in hindi\b",
        r"\bspeak hindi\b",
        r"\bin hindi\b",
        r"\bhindi please\b",
        r"\bhindi\b",
        r"हिंदी",
        r"हिन्दी",
    )),
    ("kn", (
        r"\bswitch to kannada\b",
        r"\bspeak in kannada\b",
        r"\bspeak kannada\b",
        r"\bin kannada\b",
        r"\bkannada please\b",
        r"\bkannada\b",
        r"ಕನ್ನಡ",
    )),
    ("en", (
        r"\bswitch to english\b",
        r"\bspeak in english\b",
        r"\bspeak english\b",
        r"\bin english\b",
        r"\benglish please\b",
        r"\benglish\b",
        r"अंग्रेजी",
        r"ಇಂಗ್ಲಿಷ್",
    )),
]

_COMMAND_PATTERNS: list[tuple[CommandIntent, tuple[str, ...]]] = [
    ("stop_everything", (
        r"\bstop everything\b",
        r"\bemergency stop\b",
        r"\bstop all\b",
        r"\bshut down\b",
        r"सब कुछ बंद",
        r"सब बंद करो",
        r"ಎಲ್ಲವನ್ನೂ ನಿಲ್ಲಿಸಿ",
        r"ಎಲ್ಲಾ ನಿಲ್ಲಿಸಿ",
    )),
    ("stop_listening", (
        r"\bstop listening\b",
        r"\bmute microphone\b",
        r"\bmute mic\b",
        r"\bstop mic\b",
        r"\bturn off microphone\b",
        r"सुनना बंद",
        r"माइक बंद",
        r"ಕೇಳುವುದನ್ನು ನಿಲ್ಲಿಸಿ",
        r"ಮೈಕ್ ನಿಲ್ಲಿಸಿ",
    )),
    ("stop", (
        r"\bstop awareness\b",
        r"\bstop session\b",
        r"\bclose camera\b",
        r"\bstop camera\b",
        r"\bstop\b",
        r"जागरूकता बंद",
        r"बंद करो",
        r"बंद करें",
        r"समाप्त करें",
        r"ಅರಿವು ನಿಲ್ಲಿಸಿ",
        r"ನಿಲ್ಲಿಸು",
        r"ಮುಚ್ಚಿ",
        r"ಕೊನೆಗೊಳಿಸಿ",
    )),
    ("pause", (
        r"\bpause awareness\b",
        r"\bpause camera\b",
        r"\bpause\b",
        r"रोकें",
        r"पॉज़",
        r"ವಿರಾಮ",
    )),
    ("resume", (
        r"\bresume awareness\b",
        r"\bresume camera\b",
        r"\bresume\b",
        r"\bcontinue\b",
        r"फिर से शुरू",
        r"जारी रखें",
        r"ಮುಂದುವರಿಸಿ",
    )),
    ("repeat", (
        r"\brepeat that\b",
        r"\bsay that again\b",
        r"\bsay again\b",
        r"\brepeat\b",
        r"फिर से बोलो",
        r"दोहराओ",
        r"दोबारा बोलो",
        r"ಮತ್ತೆ ಹೇಳಿ",
        r"ಪುನಃ ಹೇಳಿ",
    )),
    ("speak_slowly", (
        r"\bspeak (a bit |a little |more )?slow(ly|er)?\b",
        r"\btalk (a bit |a little |more )?slow(ly|er)?\b",
        r"\bslow down\b",
        r"\bslower\b",
        r"धीरे बोलो",
        r"धीरे बोलें",
        r"ನಿಧಾನವಾಗಿ ಮಾತನಾಡಿ",
        r"ನಿಧಾನವಾಗಿ ಹೇಳಿ",
    )),
    ("speak_normal", (
        r"\bnormal speed\b",
        r"\bspeak normally\b",
        r"\bspeak faster\b",
        r"सामान्य गति",
        r"ಸಾಮಾನ್ಯ ವೇಗ",
    )),
    ("high_contrast", (
        r"\bhigh contrast\b",
        r"\bcontrast mode\b",
        r"उच्च कंट्रास्ट",
        r"हाई कंट्रास्ट",
        r"ಹೆಚ್ಚಿನ ಕಾಂಟ್ರಾಸ್ಟ್",
    )),
    ("normal_contrast", (
        r"\bnormal contrast\b",
        r"\bstandard contrast\b",
        r"सामान्य कंट्रास्ट",
        r"ಸಾಮಾನ್ಯ ಕಾಂಟ್ರಾಸ್ಟ್",
    )),
    ("help", (
        r"\bwhat can you do\b",
        r"\bhow do i use\b",
        r"\bhelp me\b",
        r"\bhelp\b",
        r"क्या कर सकते",
        r"मदद",
        r"सहायता",
        r"ನೀವು ಏನು ಮಾಡಬಲ್ಲಿರಿ",
        r"ಸಹಾಯ",
    )),
    ("check_again", (
        r"\bcheck again\b",
        r"\bcapture again\b",
        r"\blook again\b",
        r"\bscan again\b",
        r"\btake (another|a) look\b",
        r"\b(can you )?look once more\b",
        r"\blook once more\b",
        r"\bcheck once more\b",
        r"\btake another look\b",
        r"\bcheck (my )?surroundings again\b",
        r"\blook around again\b",
        r"\bobserve again\b",
        r"\b(has |have |did )?(anything|something) changed?\b",
        r"\bwhat has changed\b",
        r"\bwhat changed\b",
        r"\banything changed\b",
        r"\bany changes\b",
        r"\bcheck for changes\b",
        r"फिर से देखो",
        r"दोबारा देखो",
        r"फिर से जांचो",
        r"फिर से स्कैन करो",
        r"क्या बदला",
        r"क्या कुछ बदला",
        r"क्या बदलाव",
        r"ಮತ್ತೆ ನೋಡಿ",
        r"ಮತ್ತೊಮ್ಮೆ ಪರಿಶೀಲಿಸಿ",
        r"ಮತ್ತೊಮ್ಮೆ ನೋಡಿ",
        r"ಏನು ಬದಲಾಗಿದೆ",
        r"ಏನಾದರೂ ಬದಲಾಗಿದೆಯೇ",
    )),
    ("start_awareness", (
        r"\bstart awareness\b",
        r"\bbegin awareness\b",
        r"\bstart session\b",
        r"\bopen camera\b",
        r"\bcheck (my )?surroundings(?!\s+again|\s+once more)\b",
        r"\btell me what is (around me|here)\b",
        r"\btell me what is here\b",
        r"\bwhat is (around me|here|in front of me)\b",
        r"\bwhat's (around me|here|in front of me)\b",
        r"\bwhat do you see here\b",
        r"\bobserve my surroundings(?!\s+again)\b",
        r"\bobserve surroundings(?!\s+again)\b",
        r"\blook around(?!\s+again)\b",
        r"\bscan surroundings(?!\s+again)\b",
        r"जागरूकता शुरू",
        r"अवेयरनेस शुरू",
        r"मेरे आसपास क्या है",
        r"आसपास क्या है",
        r"यहाँ क्या है",
        r"चारों ओर देखो",
        r"सामने क्या है",
        r"शुरू करो",
        r"शुरू करें",
        r"कैमरा शुरू",
        r"ಅರಿವು ಪ್ರಾರಂಭಿಸಿ",
        r"ಜಾಗೃತಿ ಪ್ರಾರಂಭಿಸಿ",
        r"ಸುತ್ತಮುತ್ತ ಏನಿದೆ",
        r"ನನ್ನ ಸುತ್ತ ಏನಿದೆ",
        r"ಇಲ್ಲಿ ಏನಿದೆ",
        r"ಮುಂದೆ ಏನಿದೆ",
        r"ಪ್ರಾರಂಭಿಸಿ",
        r"ಶುರು ಮಾಡಿ",
    )),
    ("capture_second", (
        r"\bcapture second\b",
        r"\bsecond view\b",
        r"\bsecond observation\b",
        r"\btake second\b",
        r"दूसरा दृश्य",
        r"दूसरी तस्वीर",
        r"दूसरा अवलोकन",
        r"दूसरा कैप्चर",
        r"ಎರಡನೇ ನೋಟ",
        r"ಎರಡನೇ ಚಿತ್ರ",
        r"ಎರಡನೇ ವೀಕ್ಷಣೆ",
        r"ಎರಡನೇ ಸೆರೆಹಿಡಿ",
    )),
    ("capture_first", (
        r"\bcapture first\b",
        r"\bfirst view\b",
        r"\bfirst observation\b",
        r"\btake first\b",
        r"\bcapture view\b",
        r"पहला दृश्य",
        r"पहली तस्वीर",
        r"पहला अवलोकन",
        r"पहला कैप्चर",
        r"ಮೊದಲ ನೋಟ",
        r"ಮೊದಲ ಚಿತ್ರ",
        r"ಮೊದಲ ವೀಕ್ಷಣೆ",
        r"ಮೊದಲ ಸೆರೆಹಿಡಿ",
    )),
    ("compare", (
        r"\bcompare\b",
        r"\bcompare views\b",
        r"तुलना करो",
        r"तुलना करें",
        r"ಹೋಲಿಕೆ ಮಾಡಿ",
        r"ಹೋಲಿಸಿ",
    )),
    ("follow_up", (
        r"\bwhat is visible\b",
        r"\bwhat objects\b",
        r"\bwhat can you see\b",
        r"\bwhat do you see\b",
        r"\bhow many\b",
        r"\banything new\b",
        r"\bdid anything new appear\b",
        r"\bwhat did you detect\b",
        r"\bfirst observation\b",
        r"\bsecond observation\b",
        r"\?",
        r"क्या दिख",
        r"कितने",
        r"कुछ नया",
        r"ಏನು ಕಾಣುತ್ತಿದೆ",
        r"ಯಾವ ವಸ್ತುಗಳು",
        r"ಎಷ್ಟು",
        r"ಹೊಸದು",
    )),
]


@dataclass
class LanguageClassificationResult:
    """Multi-signal language classification result."""

    detected_language: str
    confidence: float
    reason: str
    whisper_language: str
    whisper_confidence: float
    transcript_language: str
    response_language: str
    is_fallback: bool = False


# High-frequency English words in accessibility & assistive vision contexts
ENGLISH_VOCABULARY: set[str] = {
    # Functional / interrogative words
    "what", "is", "are", "there", "here", "around", "me", "my", "in", "front", "of", "on", "the",
    "a", "an", "to", "at", "by", "for", "with", "from", "can", "could", "you", "tell", "describe",
    "see", "look", "how", "many", "much", "do", "does", "did", "has", "have", "had", "will", "would",
    "it", "this", "that", "these", "those", "they", "them", "anyone", "someone", "anybody", "somebody",
    "anything", "something", "nothing", "everything", "any", "some", "all", "no", "yes", "not",
    # Actions & control commands
    "start", "stop", "begin", "awareness", "session", "camera", "capture", "check", "scan", "take",
    "another", "again", "once", "more", "fewer", "less", "changed", "change", "changes", "differ",
    "disappeared", "missing", "gone", "visible", "detected", "nearby", "close", "far", "left", "right",
    "side", "position", "positioned", "still", "place", "room", "area", "layout", "useful", "summary",
    "summarize", "help", "pause", "resume", "continue", "repeat", "clarify", "explain", "slow", "slowly",
    "slower", "fast", "faster", "normal", "speed", "contrast", "high", "good", "ok", "okay", "please",
    "first", "second", "view", "observation", "shut", "down", "listening", "mic", "microphone", "mute",
    # Everyday object classes
    "person", "people", "man", "woman", "human", "chair", "chairs", "seat", "couch", "sofa", "table",
    "desk", "bottle", "bottles", "cup", "cups", "mug", "laptop", "computer", "phone", "phones", "mobile",
    "smartphone", "headphones", "headset", "earphones", "keys", "key", "charger", "cable", "bag", "backpack",
    "wallet", "purse", "pen", "notebook", "book", "door", "window", "fan", "shoes", "glasses", "spectacles",
    "clock", "watch", "bed", "tv", "screen", "monitor", "cabinet", "mirror", "lamp",
}

ROMANIZED_HINDI_VOCABULARY: set[str] = {
    "kya", "hai", "hain", "ho", "hoga", "kuch", "koyi", "koi", "kaun", "kisko", "kahan", "kidhar",
    "yahan", "vahan", "wahan", "aaspas", "samne", "aage", "peeche", "upar", "neeche", "daayein", "baayein",
    "meri", "mere", "mera", "mujhe", "hum", "humein", "tum", "aap", "aapka", "aapki", "tera",
    "badla", "badlav", "badal", "gayab", "chala", "gaya", "dikha", "dikh", "dikhta", "raha", "rahe",
    "rahi", "shuru", "karo", "kijiye", "band", "roko", "rok", "jaanch", "dekho", "dekh", "batao",
    "bataiye", "samjhao", "dheere", "tez", "madad", "sahayata", "kitne", "kitna", "kitni", "pehla",
    "doosra", "dusra", "phir", "se", "aur", "ab", "bhi", "thoda", "tulna", "vastu", "vastuyein",
    "kursi", "mej", "kitab", "darwaza", "chabi", "pankha",
}

ROMANIZED_KANNADA_VOCABULARY: set[str] = {
    "enide", "ideya", "ide", "illa", "illave", "idu", "adu", "avu", "ivugalanna", "avugalanna",
    "nanna", "namma", "nimma", "nanage", "namage", "nimage", "yaru", "yaradaru", "ellaru", "yavudu",
    "suttamutta", "munde", "hinde", "balagade", "edagade", "balakke", "edakke", "elli", "illi", "alli",
    "helu", "heli", "kanuttideya", "kanisuttideya", "kanisutta", "kanisuttide", "kanodu", "nodi",
    "badalagideya", "badalavane", "kaneyagideya", "hogide", "nillisi", "shuru", "madi", "madiri",
    "eradu", "modalu", "matte", "innu", "inondu", "innomme", "ondhe", "ondhu", "ondh", "estu",
    "astu", "hege", "kooda", "bega", "nidanavagi", "sahaya", "arivu", "jagriti", "vastugalu",
    "kurchi", "meju", "pustaka", "bagilu", "kitaki", "dipa",
}

ROMANIZED_HINDI_STRONG_MARKERS: set[str] = {
    "kya", "hai", "hain", "kuch", "badla", "aaspas", "samne", "dikha", "dikh", "raha",
    "rahe", "rahi", "shuru", "karo", "kijiye", "band", "batao", "bataiye", "kitne", "pehla", "doosra",
}

ROMANIZED_KANNADA_STRONG_MARKERS: set[str] = {
    "enide", "ideya", "ide", "illa", "kanuttideya", "kanisuttideya", "kanisutta", "kanisuttide",
    "suttamutta", "munde", "edagade", "balagade", "badalagideya", "nillisi", "shuru", "madi",
    "yaradaru", "ellaru",
}


def detect_script_language(text: str) -> str | None:
    """Detect Hindi (Devanagari) or Kannada script presence for short/mixed-language utterances."""
    if any("\u0C80" <= ch <= "\u0CFF" for ch in text):
        return "kn"
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        return "hi"
    return None


def classify_utterance_language(
    transcript: str,
    whisper_lang: str = "en",
    whisper_prob: float = 0.0,
    current_session_lang: str = "en",
    preferred_lang: str | None = None,
) -> LanguageClassificationResult:
    """Multi-signal language classification combining script, lexical analysis, acoustic confidence, and session state.

    Robustly recognizes English sentences spoken with an Indian accent without misclassifying them as Hindi.
    Simultaneously preserves full natural support for genuine Hindi, Kannada, romanized Indic, and code-mixed speech.
    """
    clean_text = transcript.strip()
    norm_whisper = normalize_language_code(whisper_lang)
    norm_current = normalize_language_code(current_session_lang)
    norm_pref = normalize_language_code(preferred_lang) if preferred_lang else None

    if not clean_text:
        fallback = norm_pref or norm_current
        return LanguageClassificationResult(
            detected_language=fallback,
            confidence=0.5,
            reason="empty_transcript_fallback",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language=fallback,
            response_language=fallback,
            is_fallback=True,
        )

    # 1. Native Unicode script evidence (Devanagari / Kannada) is definitive
    if any("\u0C80" <= ch <= "\u0CFF" for ch in clean_text):
        resp_lang = norm_pref or "kn"
        return LanguageClassificationResult(
            detected_language="kn",
            confidence=0.99,
            reason="kannada_script",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language="kn",
            response_language=resp_lang,
            is_fallback=False,
        )

    if any("\u0900" <= ch <= "\u097F" for ch in clean_text):
        resp_lang = norm_pref or "hi"
        return LanguageClassificationResult(
            detected_language="hi",
            confidence=0.99,
            reason="devanagari_script",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language="hi",
            response_language=resp_lang,
            is_fallback=False,
        )

    # 2. Transcript lexical analysis for Latin-script and romanized Indic utterances
    raw_tokens = re.findall(r"\b[a-zA-Z']+\b", clean_text.lower())
    tokens = [t for t in raw_tokens if len(t) > 0]

    en_matches = sum(1 for t in tokens if t in ENGLISH_VOCABULARY)
    hi_matches = sum(1 for t in tokens if t in ROMANIZED_HINDI_VOCABULARY)
    kn_matches = sum(1 for t in tokens if t in ROMANIZED_KANNADA_VOCABULARY)

    has_strong_hi = any(t in ROMANIZED_HINDI_STRONG_MARKERS for t in tokens)
    has_strong_kn = any(t in ROMANIZED_KANNADA_STRONG_MARKERS for t in tokens)

    # Strong Indic grammatical particles identify romanized Kannada or Hindi (even with English loan nouns like 'Laptop')
    if has_strong_kn or (kn_matches >= 1 and kn_matches >= en_matches and kn_matches >= hi_matches):
        resp_lang = norm_pref or "kn"
        return LanguageClassificationResult(
            detected_language="kn",
            confidence=0.92,
            reason="transcript_lexical_romanized_kannada",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language="kn",
            response_language=resp_lang,
            is_fallback=False,
        )

    if has_strong_hi or (hi_matches >= 1 and hi_matches >= en_matches and hi_matches >= kn_matches):
        resp_lang = norm_pref or "hi"
        return LanguageClassificationResult(
            detected_language="hi",
            confidence=0.92,
            reason="transcript_lexical_romanized_hindi",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language="hi",
            response_language=resp_lang,
            is_fallback=False,
        )

    # Clear English utterance: contains English vocabulary and zero Indic markers
    if en_matches >= 1 and not has_strong_hi and not has_strong_kn and hi_matches == 0 and kn_matches == 0:
        resp_lang = norm_pref or "en"
        conf = min(0.98, 0.88 + 0.03 * en_matches)
        return LanguageClassificationResult(
            detected_language="en",
            confidence=conf,
            reason="transcript_lexical_english",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language="en",
            response_language=resp_lang,
            is_fallback=False,
        )

    # 3. High-confidence acoustic Whisper prediction (when transcript has no clear dictionary hits)
    if norm_whisper in DEMONSTRABLE_LANGUAGES and whisper_prob >= 0.70:
        resp_lang = norm_pref or norm_whisper
        return LanguageClassificationResult(
            detected_language=norm_whisper,
            confidence=whisper_prob,
            reason="whisper_acoustic_confident",
            whisper_language=whisper_lang,
            whisper_confidence=whisper_prob,
            transcript_language=norm_whisper,
            response_language=resp_lang,
            is_fallback=False,
        )

    # 4. User explicit preference or session state fallback
    fallback_lang = norm_pref or norm_current
    return LanguageClassificationResult(
        detected_language=fallback_lang,
        confidence=0.75 if norm_pref else 0.60,
        reason="user_preference" if norm_pref else "session_fallback",
        whisper_language=whisper_lang,
        whisper_confidence=whisper_prob,
        transcript_language=fallback_lang,
        response_language=fallback_lang,
        is_fallback=True,
    )


def resolve_utterance_language(
    transcript: str,
    whisper_lang: str,
    whisper_prob: float,
    fallback_lang: str,
) -> tuple[str, str, bool]:
    """Determine response language independently per utterance without locking to the first turn.

    Returns: (detected_lang, active_response_lang, used_fallback)
    """
    res = classify_utterance_language(
        transcript=transcript,
        whisper_lang=whisper_lang,
        whisper_prob=whisper_prob,
        current_session_lang=fallback_lang,
        preferred_lang=None,
    )
    return res.detected_language, res.response_language, res.is_fallback


def parse_fast_control_command(text: str) -> tuple[CommandIntent, str | None]:
    """Fast rule path for unambiguous system/device controls (stop, pause, language switch, speed, contrast)."""
    cleaned = text.strip().lower()
    if not cleaned:
        return "unknown", None

    if any(
        kw in cleaned
        for kw in (
            "switch",
            "speak in",
            "speak hindi",
            "speak kannada",
            "speak english",
            "talk in",
            "in english",
            "in hindi",
            "in kannada",
            "english please",
            "hindi please",
            "kannada please",
            "language",
            "भाषा",
            "में बोल",
            "में बात",
            "में बता",
            "ಭಾಷೆ",
            "ಮಾತನಾಡಿ",
            "ಲ್ಲಿ ಹೇಳಿ",
        )
    ):
        for lang_code, patterns in _SWITCH_LANGUAGE_PATTERNS:
            if any(re.search(pat, cleaned) for pat in patterns):
                return "switch_language", lang_code

    fast_intents: set[CommandIntent] = {
        "stop_everything",
        "stop_listening",
        "stop",
        "pause",
        "resume",
        "speak_slowly",
        "speak_normal",
        "high_contrast",
        "normal_contrast",
        "capture_first",
        "capture_second",
        "check_again",
        "start_awareness",
    }
    for intent, patterns in _COMMAND_PATTERNS:
        if intent in fast_intents and any(re.search(pat, cleaned) for pat in patterns):
            return intent, None

    return "unknown", None


def parse_voice_command(text: str) -> tuple[CommandIntent, str | None]:
    """Identify an actionable SAATHI command or follow-up intent from transcribed speech."""
    cleaned = text.strip().lower()
    if not cleaned:
        return "unknown", None

    fast_cmd, target_lang = parse_fast_control_command(cleaned)
    if fast_cmd != "unknown":
        return fast_cmd, target_lang

    for intent, patterns in _COMMAND_PATTERNS:
        if any(re.search(pat, cleaned) for pat in patterns):
            return intent, None

    return "unknown", None
