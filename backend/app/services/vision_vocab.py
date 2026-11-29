"""Everyday object vocabulary normalization, class-specific thresholds, and open-vocabulary prompt groups."""

from __future__ import annotations

# Canonical SAATHI everyday vocabulary normalization from Objects365 / YOLOE / COCO labels
RAW_CLASS_NORMALIZATION: dict[str, str] = {
    "head phone": "headphones",
    "headphone": "headphones",
    "headphones": "headphones",
    "headset": "headphones",
    "earphone": "earphones",
    "earphones": "earphones",
    "earbuds": "earphones",
    "cell phone": "cell phone",
    "mobile phone": "cell phone",
    "telephone": "cell phone",
    "converter": "charger",
    "power adapter": "charger",
    "power adapter charger": "charger",
    "charger": "charger",
    "extension cord": "cable",
    "usb cable": "cable",
    "charging cable": "cable",
    "cable": "cable",
    "key": "key",
    "keys": "key",
    "glasses": "spectacles",
    "eyeglasses": "spectacles",
    "spectacles": "spectacles",
    "leather wallet": "wallet",
    "wallet": "wallet",
    "pen/pencil": "pen",
    "pen": "pen",
    "pencil": "pen",
    "marker": "pen",
    "notepaper": "notebook",
    "notebook": "notebook",
    "book": "book",
    "sneakers": "shoes",
    "leather shoes": "shoes",
    "high heels": "shoes",
    "boots": "shoes",
    "sandals": "shoes",
    "slippers": "shoes",
    "shoe": "shoes",
    "shoes": "shoes",
    "fan": "fan",
    "ceiling fan": "fan",
    "remote": "remote",
    "remote control": "remote",
    "desk": "dining table",
    "coffee table": "dining table",
    "table": "dining table",
    "dining table": "dining table",
    "handbag": "bag",
    "backpack": "backpack",
    "bag": "bag",
    "trash bin/can": "trash bin",
    "cabinet/shelf": "cabinet",
    "computer box": "computer",
    "power outlet": "power outlet",
    "door": "door",
    "window": "window",
}

# Class-specific confidence thresholds tuned from real-sample error analysis:
# - Higher bars on visually confusable COCO/Objects365 classes (cell phone, suitcase, mouse, remote)
# - Balanced recall thresholds on legitimate small/slender everyday objects (headphones, key, pen, spectacles)
CLASS_REPORT_THRESHOLDS: dict[str, float] = {
    # High-confusion / false-positive-prone classes require stronger confidence
    "cell phone": 0.56,
    "remote": 0.52,
    "mouse": 0.52,
    "suitcase": 0.65,
    "luggage": 0.65,
    "handbag": 0.55,
    "bag": 0.52,
    "toaster": 0.72,
    "microwave": 0.68,
    "printer": 0.60,
    # Everyday small/slender objects from Objects365 / YOLOE-26
    "headphones": 0.28,
    "earphones": 0.30,
    "key": 0.32,
    "spectacles": 0.32,
    "pen": 0.32,
    "notebook": 0.35,
    "charger": 0.34,
    "cable": 0.35,
    "wallet": 0.42,
    "shoes": 0.38,
    "fan": 0.38,
    "door": 0.42,
    "window": 0.42,
    # Standard scene anchors
    "person": 0.40,
    "chair": 0.40,
    "dining table": 0.40,
    "laptop": 0.40,
    "keyboard": 0.40,
    "bottle": 0.40,
    "cup": 0.40,
    "book": 0.38,
    "backpack": 0.42,
    "tv": 0.42,
    "couch": 0.42,
    "bed": 0.45,
}

# Everyday vocabulary covered natively by yolo26s-objv1-150 (Objects365) vs selective open-vocab YOLOE-26
PRIMARY_SUPPORTED_OBJECTS: tuple[str, ...] = (
    "person", "headphones", "earphones", "cell phone", "charger", "cable",
    "key", "spectacles", "bag", "backpack", "bottle", "cup", "book",
    "notebook", "pen", "laptop", "keyboard", "mouse", "chair", "dining table",
    "remote", "fan", "shoes", "tv", "couch", "bed", "clock", "potted plant",
    "umbrella", "mirror", "lamp", "printer", "power outlet", "trash bin", "cabinet",
)

OPEN_VOCAB_ONLY_OBJECTS: tuple[str, ...] = (
    "wallet",
    "door",
    "window",
)

# Pre-encoded YOLOE-26 prompt vocabulary (avoids loading MobileCLIP at runtime for known classes).
# Keep phrases concise and non-overlapping (avoid generic "bag"/"suitcase" here so "wallet" isn't suppressed).
PRESET_OPEN_VOCAB_PROMPTS: list[str] = [
    "leather wallet",
    "door",
    "window",
    "headphones",
    "earphones",
    "cell phone",
    "power adapter charger",
    "usb cable",
    "key",
    "eyeglasses",
    "pen",
    "notebook",
    "remote control",
    "ceiling fan",
    "shoes",
    "bottle",
    "cup",
    "laptop",
    "keyboard",
    "mouse",
    "chair",
    "person",
]

# Open-vocab prompt sets per user query target (with contrasting distractors to prevent false positives)
TARGET_OPEN_VOCAB_CONTRASTS: dict[str, list[str]] = {
    "wallet": ["leather wallet", "cell phone", "book"],
    "headphones": ["headphones", "cell phone", "mouse"],
    "earphones": ["earphones", "usb cable", "headphones"],
    "charger": ["power adapter charger", "usb cable", "cell phone"],
    "cable": ["usb cable", "earphones", "power adapter charger"],
    "key": ["metal keys", "key", "cell phone"],
    "spectacles": ["eyeglasses", "spectacles", "cell phone"],
    "door": ["door", "cabinet", "window"],
    "window": ["window", "door", "mirror"],
    "pen": ["pen", "notebook", "mouse"],
    "notebook": ["notebook", "book", "laptop"],
    "fan": ["ceiling fan", "fan", "lamp"],
    "shoes": ["shoes", "sneakers", "backpack"],
    "remote": ["remote control", "cell phone"],
    "cell phone": ["cell phone", "leather wallet", "remote control", "headphones"],
}

# Objects that benefit from selective disambiguation when primary model reports a confusable class at modest score
CONFUSABLE_PRIMARY_CLASSES: dict[str, list[str]] = {
    "suitcase": ["leather wallet", "backpack", "bag"],
    "luggage": ["leather wallet", "backpack", "bag"],
    "cell phone": ["cell phone", "headphones", "leather wallet", "remote control", "power adapter charger"],
    "mouse": ["mouse", "headphones", "earphones", "charger"],
}


def normalize_detected_class(raw_name: str) -> str:
    """Map raw detector class label to canonical SAATHI everyday vocabulary."""
    cleaned = raw_name.strip().lower()
    return RAW_CLASS_NORMALIZATION.get(cleaned, cleaned)


def get_class_report_threshold(class_name: str, default_threshold: float) -> float:
    """Return class-specific reliability threshold."""
    norm = normalize_detected_class(class_name)
    return CLASS_REPORT_THRESHOLDS.get(norm, default_threshold)
