"""Localized natural-speech response formatting separated from computer-vision logic.

Supports English (en), Hindi (hi), and Kannada (kn) templates populated strictly from real model data.
"""

from __future__ import annotations

from app.languages import get_template_language, translate_object_name
from app.models.schemas import ComparisonResult, ObjectChange, ObservationResult


def _join_items(items: list[str], language: str) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    conj = {"en": "and", "hi": "और", "kn": "ಮತ್ತು"}[get_template_language(language)]
    if len(items) == 2:
        return f"{items[0]} {conj} {items[1]}"
    return f"{', '.join(items[:-1])}, {conj} {items[-1]}"


def format_class_counts(class_counts: dict[str, int], language: str) -> str:
    """Format object counts into a concise spoken phrase."""
    lang = get_template_language(language)
    parts: list[str] = []
    for cls_name, count in sorted(class_counts.items(), key=lambda item: (-item[1], item[0])):
        label = translate_object_name(cls_name, count, lang)
        parts.append(f"{count} {label}")
    return _join_items(parts, lang)


def build_observation_summary(obs: ObservationResult, language: str) -> str:
    """Generate a concise spoken summary of a single real observation."""
    lang = get_template_language(language)
    idx = obs.observation_index

    if not obs.class_counts:
        if obs.is_low_light:
            return {
                "en": f"Observation {idx} captured, but the image is too dark to detect objects reliably.",
                "hi": f"अवलोकन {idx} लिया गया, लेकिन रोशनी कम होने के कारण वस्तुएँ स्पष्ट नहीं दिखीं।",
                "kn": f"ವೀಕ್ಷಣೆ {idx} ಸೆರೆಹಿಡಿಯಲಾಗಿದೆ, ಆದರೆ ಬೆಳಕು ಕಡಿಮೆಯಾಗಿರುವುದರಿಂದ ವಸ್ತುಗಳನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಗುರುತಿಸಲು ಆಗಲಿಲ್ಲ.",
            }[lang]
        if obs.is_blurry:
            return {
                "en": f"Observation {idx} captured, but the image is blurry and no objects were reliably detected.",
                "hi": f"अवलोकन {idx} लिया गया, लेकिन तस्वीर धुंधली होने से कोई वस्तु स्पष्ट रूप से नहीं पहचानी गई।",
                "kn": f"ವೀಕ್ಷಣೆ {idx} ಸೆರೆಹಿಡಿಯಲಾಗಿದೆ, ಆದರೆ ಚಿತ್ರ ಮಸುಕಾಗಿರುವುದರಿಂದ ಯಾವುದೇ ವಸ್ತುಗಳು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣಿಸಲಿಲ್ಲ.",
            }[lang]
        return {
            "en": f"Observation {idx} captured. No recognized objects were detected with sufficient confidence.",
            "hi": f"अवलोकन {idx} लिया गया। पर्याप्त विश्वास के साथ कोई पहचानी गई वस्तु नहीं मिली।",
            "kn": f"ವೀಕ್ಷಣೆ {idx} ಸೆರೆಹಿಡಿಯಲಾಗಿದೆ. ಸಾಕಷ್ಟು ಖಚಿತತೆಯೊಂದಿಗೆ ಯಾವುದೇ ವಸ್ತುಗಳು ಪತ್ತೆಯಾಗಲಿಲ್ಲ.",
        }[lang]

    items_text = format_class_counts(obs.class_counts, lang)
    quality_note = ""
    if obs.is_low_light:
        quality_note = {
            "en": " Lighting is dim.",
            "hi": " रोशनी कम है।",
            "kn": " ಬೆಳಕು ಕಡಿಮೆಯಿದೆ.",
        }[lang]
    elif obs.is_blurry:
        quality_note = {
            "en": " Image has some blur.",
            "hi": " तस्वीर थोड़ी धुंधली है।",
            "kn": " ಚಿತ್ರ ಸ್ವಲ್ಪ ಮಸುಕಾಗಿದೆ.",
        }[lang]

    base = {
        "en": f"Observation {idx} captured. Detected {items_text}.",
        "hi": f"अवलोकन {idx} लिया गया। {items_text} दिखाई दिए।",
        "kn": f"ವೀಕ್ಷಣೆ {idx} ಸೆರೆಹಿಡಿಯಲಾಗಿದೆ. {items_text} ಕಂಡುಬಂದಿವೆ.",
    }[lang]
    return base + quality_note


def _format_single_change(change: ObjectChange, language: str) -> str:
    lang = get_template_language(language)
    label_after = translate_object_name(change.class_name, max(change.count_after, 1), lang)
    label_before = translate_object_name(change.class_name, max(change.count_before, 1), lang)

    if change.change_type == "appeared":
        return {
            "en": f"{change.count_after} {label_after} now visible",
            "hi": f"अब {change.count_after} {label_after} दिखाई दे रहे हैं",
            "kn": f"ಈಗ {change.count_after} {label_after} ಕಾಣಿಸುತ್ತಿವೆ",
        }[lang]
    if change.change_type == "disappeared":
        return {
            "en": f"{change.count_before} {label_before} no longer detected",
            "hi": f"पहले वाले {change.count_before} {label_before} अब नहीं दिख रहे हैं",
            "kn": f"ಮೊದಲಿದ್ದ {change.count_before} {label_before} ಈಗ ಕಾಣಿಸುತ್ತಿಲ್ಲ",
        }[lang]
    if change.change_type == "increased":
        return {
            "en": f"{label_after} increased from {change.count_before} to {change.count_after}",
            "hi": f"{label_after} की संख्या {change.count_before} से बढ़कर {change.count_after} हो गई",
            "kn": f"{label_after} ಸಂಖ್ಯೆ {change.count_before} ರಿಂದ {change.count_after} ಕ್ಕೆ ಹೆಚ್ಚಾಗಿದೆ",
        }[lang]
    if change.change_type == "decreased":
        return {
            "en": f"{label_after} decreased from {change.count_before} to {change.count_after}",
            "hi": f"{label_after} की संख्या {change.count_before} से घटकर {change.count_after} हो गई",
            "kn": f"{label_after} ಸಂಖ್ಯೆ {change.count_before} ರಿಂದ {change.count_after} ಕ್ಕೆ ಕಡಿಮೆಯಾಗಿದೆ",
        }[lang]
    return ""


def build_angle_warning(language: str) -> str:
    """Warning spoken when camera viewpoint shifted significantly between views."""
    lang = get_template_language(language)
    return {
        "en": "Warning: the camera view appears to have shifted, so this comparison may be unreliable.",
        "hi": "चेतावनी: कैमरा कोण बदला हुआ लग रहा है, इसलिए तुलना पूरी तरह विश्वसनीय नहीं हो सकती।",
        "kn": "ಎಚ್ಚರಿಕೆ: ಕ್ಯಾಮೆರಾ ದಿಕ್ಕು ಬದಲಾದಂತೆ ತೋರುತ್ತಿದೆ, ಆದ್ದರಿಂದ ಈ ಹೋಲಿಕೆ ವಿಶ್ವಾಸಾರ್ಹವಲ್ಲದಿರಬಹುದು.",
    }[lang]


def build_comparison_summary(comp: ComparisonResult, language: str) -> str:
    """Generate a concise, grounded spoken summary of a comparison result."""
    lang = get_template_language(language)
    segments: list[str] = []

    if comp.camera_shifted and comp.angle_warning:
        segments.append(build_angle_warning(lang))

    if comp.reliability == "uncertain" and not comp.has_meaningful_change:
        segments.append(
            {
                "en": "Detection confidence is too low to report reliable changes. Please keep the camera steady in better light and try again.",
                "hi": "पहचान का विश्वास स्तर कम है, इसलिए पक्का बदलाव नहीं बताया जा सकता। कृपया बेहतर रोशनी में कैमरा स्थिर रखकर फिर प्रयास करें।",
                "kn": "ಗುರುತಿಸುವಿಕೆಯ ಖಚಿತತೆ ಕಡಿಮೆಯಿರುವುದರಿಂದ ಬದಲಾವಣೆಗಳನ್ನು ಖಚಿತವಾಗಿ ಹೇಳಲಾಗುತ್ತಿಲ್ಲ. ದಯವಿಟ್ಟು ಉತ್ತಮ ಬೆಳಕಿನಲ್ಲಿ ಕ್ಯಾಮೆರಾವನ್ನು ಸ್ಥಿರವಾಗಿ ಹಿಡಿದು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
            }[lang]
        )
        return " ".join(segments)

    if comp.has_meaningful_change and comp.changes:
        change_phrases = [
            phrase for ch in comp.changes if (phrase := _format_single_change(ch, lang))
        ]
        joined = _join_items(change_phrases, lang)
        segments.append(
            {
                "en": f"Detected changes: {joined}.",
                "hi": f"देखे गए बदलाव: {joined}।",
                "kn": f"ಕಂಡುಬಂದ ಬದಲಾವಣೆಗಳು: {joined}.",
            }[lang]
        )
    else:
        segments.append(
            {
                "en": "No meaningful object-level changes detected between the two views.",
                "hi": "दोनों दृश्यों के बीच वस्तुओं में कोई स्पष्ट बदलाव नहीं दिखा।",
                "kn": "ಎರಡು ನೋಟಗಳ ನಡುವೆ ವಸ್ತುಗಳಲ್ಲಿ ಯಾವುದೇ ಸ್ಪಷ್ಟ ಬದಲಾವಣೆ ಕಂಡುಬಂದಿಲ್ಲ.",
            }[lang]
        )

    return " ".join(segments)
