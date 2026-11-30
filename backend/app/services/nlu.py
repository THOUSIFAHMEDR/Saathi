"""Multilingual semantic NLU layer using quantized ONNX MiniLM embeddings + entity/coreference extraction.

Handles unseen English, Hindi, Kannada, and mixed-language paraphrases without relying solely on
hardcoded command lists.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from app.config import settings
from app.languages import OBJECT_TRANSLATIONS, parse_fast_control_command
from app.models.schemas import CommandIntent, IntentAnalysis

logger = logging.getLogger("saathi.nlu")

# Multilingual semantic intent anchors (few-shot prototypes across English, Hindi, Kannada, and mixed speech)
_SEMANTIC_ANCHORS: dict[str, list[str]] = {
    "describe_surroundings": [
        "Start awareness.",
        "Begin awareness.",
        "What is around me?",
        "Can you describe my surroundings?",
        "What is in front of me right now?",
        "Tell me what you see here.",
        "Tell me what is here.",
        "What is here?",
        "Check my surroundings.",
        "Scan surroundings.",
        "Look around.",
        "Start awareness and observe my surroundings.",
        "मेरे आसपास क्या है?",
        "मेरे सामने क्या दिखाई दे रहा है?",
        "यहाँ क्या है?",
        "ಇಲ್ಲಿ ಏನಿದೆ?",
        "ನನ್ನ ಮುಂದೆ ಏನಿದೆ?",
        "ನನ್ನ ಸುತ್ತಮುತ್ತ ಏನಿದೆ ಹೇಳಿ?",
    ],
    "place_summary": [
        "Tell me something useful about this place.",
        "Summarize what kind of room or area this appears to be.",
        "What is the overall layout around me?",
        "इस जगह के बारे में कुछ उपयोगी बताओ।",
        "ಈ ಸ್ಥಳದ ಬಗ್ಗೆ ಉಪಯುಕ್ತ ಮಾಹಿತಿ ನೀಡಿ.",
    ],
    "check_changes": [
        "Check again.",
        "Capture again.",
        "Look again.",
        "Scan again.",
        "Take another look.",
        "Can you look once more?",
        "Look once more.",
        "Check once more.",
        "Has anything changed?",
        "Did anything change?",
        "Check for changes.",
        "What has changed?",
        "Check my surroundings again.",
        "Has anything disappeared or gone missing?",
        "Are there more people than before?",
        "Are there fewer objects now?",
        "Has anything new appeared?",
        "क्या कुछ बदला है?",
        "क्या कोई वस्तु गायब हो गई?",
        "क्या पहले से ज़्यादा लोग हैं?",
        "फिर से देखो।",
        "ಏನಾದರೂ ಬದಲಾಗಿದೆಯೇ?",
        "ಏನಾದರೂ ಕಾಣೆಯಾಗಿದೆಯೇ?",
        "ಮತ್ತೊಮ್ಮೆ ಸುತ್ತಮುತ್ತ ಪರಿಶೀಲಿಸಿ.",
        "ಮತ್ತೊಮ್ಮೆ ನೋಡಿ.",
    ],
    "object_query": [
        "Can you see a chair?",
        "Is there a laptop nearby?",
        "Is anyone here?",
        "How many people are detected?",
        "How many objects can you see?",
        "Where is the table?",
        "Chair ಇನ್ನೂ ಇದೆಯಾ?",
        "कितने people हैं?",
        "Laptop ಕಾಣಿಸುತ್ತಿದೆಯಾ?",
        "क्या यहाँ कोई व्यक्ति है?",
        "ಇಲ್ಲಿ ಯಾರಾದರೂ ಇದ್ದಾರೆಯೇ?",
    ],
    "coreference_followup": [
        "Is it still there?",
        "Is that object still visible?",
        "How many of them are there?",
        "Where is it positioned?",
        "क्या वह अभी भी वहाँ है?",
        "अदु ಇನ್ನೂ ಇದೆಯಾ?",
        "ಅದು ಇನ್ನೂ ಕಾಣಿಸುತ್ತಿದೆಯೇ?",
    ],
    "previous_observation": [
        "What was there earlier?",
        "What did you see before?",
        "What was in the first observation?",
        "पहले क्या दिखाई दे रहा था?",
        "ಮೊದಲು ಏನು ಕಾಣಿಸುತ್ತಿತ್ತು?",
    ],
    "clarify": [
        "Explain that again.",
        "What do you mean?",
        "Can you clarify your last answer?",
        "Repeat what you just said.",
        "इसका क्या मतलब है?",
        "फिर से समझाओ।",
        "ಅದನ್ನು ಮತ್ತೆ ವಿವರಿಸಿ.",
        "ನೀವು ಹೇಳಿದ್ದರ ಅರ್ಥವೇನು?",
    ],
    "out_of_scope": [
        "Is it safe to cross the road?",
        "What color is that shirt?",
        "Can you read the text on that sign?",
        "Who is that person?",
        "Is that seat free to sit on?",
        "क्या सड़क पार करना सुरक्षित है?",
        "रस्ते ದಾಟುವುದು ಸುರಕ್ಷಿತವೇ?",
    ],
    "help": [
        "What can you do?",
        "How can you help me?",
        "आप क्या कर सकते हैं?",
        "ನೀವು ಏನು ಮಾಡಬಲ್ಲಿರಿ?",
    ],
    "speak_slowly": [
        "Speak more slowly.",
        "Slow down please.",
        "Talk a bit slower.",
        "थोड़ा धीरे बोलिए।",
        "ಸ್ವಲ್ಪ ನಿಧಾನವಾಗಿ ಮಾತನಾಡಿ.",
    ],
}

# Multilingual entity aliases -> canonical COCO class name
_ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "person": (
        "person", "people", "human", "humans", "someone", "anyone", "anybody", "man", "woman",
        "व्यक्ति", "लोग", "कोई", "इंसान", "आदमी", "महिला",
        "ವ್ಯಕ್ತಿ", "ಜನರು", "ಜನ", "ಯಾರಾದರೂ",
    ),
    "chair": ("chair", "chairs", "seat", "seats", "कुर्सी", "कुर्सियाँ", "ಕುರ್ಚಿ", "ಕುರ್ಚಿಗಳು"),
    "couch": ("couch", "sofa", "sofas", "सोफ़ा", "सोफा", "ಸೋಫಾ"),
    "dining table": ("table", "tables", "desk", "desks", "मेज़", "मेज", "टेबल", "ಮೇಜು", "ಟೇಬಲ್"),
    "laptop": ("laptop", "laptops", "computer", "लैपटॉप", "कंप्यूटर", "ಲ್ಯಾಪ್‌ಟಾಪ್", "ಲ್ಯಾಪ್ಟಾಪ್"),
    "cell phone": ("phone", "phones", "cell phone", "mobile", "smartphone", "फ़ोन", "फोन", "मोबाइल", "ಫೋನ್", "ಮೊಬೈಲ್"),
    "bottle": ("bottle", "bottles", "बोतल", "बोतलें", "ಬಾಟಲಿ"),
    "cup": ("cup", "cups", "mug", "mugs", "कप", "ಕಪ್"),
    "book": ("book", "books", "किताब", "किताबें", "पुस्तक", "ಪುಸ್ತಕ"),
    "backpack": ("backpack", "bag", "bags", "बैग", "बस्ता", "ಬ್ಯಾಗ್"),
    "tv": ("tv", "television", "screen", "monitor", "टीवी", "स्क्रीन", "ಟಿವಿ", "ಪರದೆ"),
    "bed": ("bed", "beds", "बिस्तर", "पलंग", "ಹಾಸಿಗೆ"),
    "door": ("door", "दरवाज़ा", "ಬಾಗಿಲು"),
    "car": ("car", "cars", "vehicle", "कार", "गाड़ी", "ಕಾರು"),
    "bicycle": ("bicycle", "bike", "cycle", "साइकिल", "ಸೈಕಲ್"),
    "dog": ("dog", "dogs", "कुत्ता", "कुत्ते", "ನಾಯಿ"),
    "cat": ("cat", "cats", "बिल्ली", "ಬೆಕ್ಕು"),
    "keyboard": ("keyboard", "keyboards", "कीबोर्ड", "ಕೀಬೋರ್ಡ್"),
    "mouse": ("mouse", "माउस", "ಮೌಸ್"),
    "clock": ("clock", "watch", "घड़ी", "ಗಡಿಯಾರ"),
    "potted plant": ("plant", "plants", "पौधा", "ಗಿಡ"),
    "umbrella": ("umbrella", "छाता", "ಕೊಡೆ"),
    "headphones": ("headphones", "headphone", "headset", "headsets", "हेडफ़ोन", "हेडफोन", "ಹೆಡ್‌ಫೋನ್", "ಹೆಡ್ಫೋನ್"),
    "earphones": ("earphones", "earphone", "earbuds", "earbud", "ईयरफ़ोन", "इयरफ़ोन", "ಇಯರ್‌ಫೋನ್"),
    "fan": ("fan", "ceiling fan", "fans", "पंखा", "पंखे", "ಫ್ಯಾನ್"),
    "shoes": ("shoes", "shoe", "sneakers", "sandals", "slippers", "footwear", "जूते", "जूता", "ಚಪ್ಪಲಿ", "ಶೂ"),
    "pen": ("pen", "pens", "pencil", "pencils", "marker", "कलम", "पेन", "पेंसिल", "ಪೆನ್", "ಪೆನ್ಸಿಲ್"),
    "spectacles": ("spectacles", "glasses", "eyeglasses", "specs", "चश्मा", "चश्मे", "ಕನ್ನಡಕ"),
    "key": ("key", "keys", "चाबी", "चाबियाँ", "चाबियां", "ಕೀ", "ಬೀಗದ ಕೈ"),
    "charger": ("charger", "chargers", "adapter", "power adapter", "चार्जर", "ಚಾರ್ಜರ್"),
    "cable": ("cable", "cables", "cord", "usb cable", "wire", "केबल", "तार", "ಕೇಬಲ್"),
    "wallet": ("wallet", "wallets", "purse", "बटुआ", "पर्स", "ಪರ್ಸ್"),
    "window": ("window", "windows", "खिड़की", "खिड़कियाँ", "ಕಿಟಕಿ"),
    "notebook": ("notebook", "notebooks", "notepad", "नोटबुक", "कॉपी", "ನೋಟ್‌ಬುಕ್"),
    "remote": ("remote", "remote control", "remotes", "रिमोट", "ರಿಮೋಟ್"),
    "bag": ("bag", "bags", "handbag", "थैला", "बैग", "ಚೀಲ"),
}

_PRONOUN_CUES = (
    r"\bit\b",
    r"\bthat object\b",
    r"\bthat one\b",
    r"\bthat\b",
    r"\bthem\b",
    r"\bthose\b",
    r"वह",
    r"यह",
    r"उसी",
    r"ಅದು",
    r"ಅವು",
)


def extract_target_class(
    text: str,
    last_referenced_class: str | None = None,
) -> tuple[str | None, bool]:
    """Extract canonical object class or resolve conversational coreference ('it' / 'that')."""
    lower = text.strip().lower()
    for cls_name, aliases in _ENTITY_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lower) or (
                any(ord(ch) > 127 for ch in alias) and alias in lower
            ):
                return cls_name, False

    for cls_name in OBJECT_TRANSLATIONS:
        if cls_name in lower:
            return cls_name, False

    if last_referenced_class and any(re.search(pat, lower) for pat in _PRONOUN_CUES):
        return last_referenced_class, True

    return None, False


def detect_modifier(text: str) -> str:
    """Detect temporal, comparative, spatial, or clarification modifiers."""
    lower = text.strip().lower()
    if any(k in lower for k in ("explain", "what do you mean", "clarify", "repeat", "समझाओ", "मतलब", "फिर से बोलो", "ವಿವರಿಸಿ", "ಅರ್ಥ", "ಮತ್ತೆ ಹೇಳಿ")):
        return "clarify"
    if any(re.search(p, lower) for p in (
        r"\b(again|once more|another look|take a look|check again|look again|capture again|scan again)\b",
        r"\b(has |have |did )?(anything|something) changed?\b",
        r"\b(what has changed|what changed|any changes?|check for changes)\b",
        r"फिर से", r"दोबारा", r"क्या बदला", r"ಬದಲಾಗಿದೆಯೇ", r"ಮತ್ತೊಮ್ಮೆ", r"ಮತ್ತೆ ನೋಡಿ",
    )):
        return "check_changes"
    if any(re.search(p, lower) for p in (
        r"\b(what is (around me|here|in front of me)|what's (around me|here|in front of me))\b",
        r"\b(tell me what is (around me|here)|what do you see (here|around me))\b",
        r"\b(check (my )?surroundings|scan surroundings|look around)\b",
        r"आसपास क्या", r"सामने क्या", r"यहाँ क्या", r"ಸುತ್ತಮುತ್ತ ಏನಿದೆ", r"ಮುಂದೆ ಏನಿದೆ", r"ಇಲ್ಲಿ ಏನಿದೆ",
    )):
        return "describe_surroundings"
    if any(re.search(p, lower) for p in (r"\banything else\b", r"\bwhat else\b", r"\bany other\b", r"और कुछ", r"ಬೇರೇನಾದರೂ", r"ಇನ್ನೇನಾದರೂ")):
        return "anything_else"
    if any(re.search(p, lower) for p in (r"\bon (?:my |the )?left\b", r"\bto the left\b", r"\bleft side\b", r"बाईं ओर", r"बाईं तरफ़", r"बाईं तरफ", r"ಎಡಭಾಗದಲ್ಲಿ", r"ಎಡಗಡೆ", r"ಎಡಕ್ಕೆ")):
        return "spatial_left"
    if any(re.search(p, lower) for p in (r"\bon (?:my |the )?right\b", r"\bto the right\b", r"\bright side\b", r"दाईं ओर", r"दाईं तरफ़", r"दाईं तरफ", r"ಬಲಭಾಗದಲ್ಲಿ", r"ಬಲಗಡೆ", r"ಬಲಕ್ಕೆ")):
        return "spatial_right"
    if any(k in lower for k in ("more", "fewer", "less", "increased", "decreased", "than before", "ज़्यादा", "ज्यादा", "कम", "बढ़", "घट", "ಹೆಚ್ಚು", "ಕಡಿಮೆ")):
        return "more_or_fewer"
    if any(k in lower for k in ("earlier", "before", "previous", "first observation", "first time", "पहले", "ಮೊದಲು")):
        return "previous_observation"
    if any(re.search(p, lower) for p in (r"\bdisappear", r"\bgone\b", r"\bmissing\b", r"\bhas left\b", r"\bhave left\b", r"गायब", r"चला गया", r"ಕಾಣೆಯಾಗಿದೆ", r"ಹೋಗಿದೆ")):
        return "disappeared"
    if any(k in lower for k in ("still there", "still visible", "still here", "अभी भी", "ಇನ್ನೂ ಇದೆಯಾ", "ಇನ್ನೂ ಕಾಣ")):
        return "still_there"
    if any(k in lower for k in ("where", "left", "right", "position", "nearby", "close", "कहाँ", "पास", "ಎಲ್ಲಿ", "ಹತ್ತಿರ")):
        return "position"
    if any(k in lower for k in ("useful", "this place", "kind of room", "summarize", "उपयोगी", "जगह", "ಸ್ಥಳ", "ಉಪಯುಕ್ತ")):
        return "place_summary"
    if any(
        re.search(p, lower)
        for p in (
            r"\bsafe\b",
            r"\bcross the road\b",
            r"\bwhat color\b",
            r"\bwhat colour\b",
            r"\bread\b.*\b(text|sign|label)\b",
            r"\bwho is\b",
            r"\bseat free\b",
            r"\bseat available\b",
            r"सुरक्षित",
            r"रंग",
            r"ಸುರಕ್ಷಿತ",
            r"ಬಣ್ಣ",
        )
    ):
        return "out_of_scope"
    return "none"


class MultilingualNLUService:
    """Lightweight multilingual ONNX MiniLM intent recognizer with lexical fallback."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._input_names: list[str] = []
        self._anchor_labels: list[str] = []
        self._anchor_embeddings: np.ndarray | None = None
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._anchor_embeddings is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load_model(self) -> bool:
        """Load quantized multilingual MiniLM ONNX model once from local cache (or download if needed)."""
        with self._lock:
            if self.is_loaded:
                return True
            try:
                model_dir = settings.model_cache_dir / "semantic_intent"
                model_dir.mkdir(parents=True, exist_ok=True)
                tok_file = model_dir / "tokenizer.json"
                onnx_file = model_dir / "onnx" / "model_quantized.onnx"

                if not tok_file.exists():
                    tok_path = hf_hub_download(
                        repo_id=settings.semantic_model_repo,
                        filename="tokenizer.json",
                        local_dir=str(model_dir),
                    )
                else:
                    tok_path = str(tok_file)

                if not onnx_file.exists():
                    onnx_path = hf_hub_download(
                        repo_id=settings.semantic_model_repo,
                        filename="onnx/model_quantized.onnx",
                        local_dir=str(model_dir),
                    )
                else:
                    onnx_path = str(onnx_file)

                tokenizer = Tokenizer.from_file(tok_path)
                tokenizer.enable_truncation(max_length=128)
                tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = settings.whisper_cpu_threads
                session = ort.InferenceSession(
                    onnx_path,
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )

                self._tokenizer = tokenizer
                self._session = session
                self._input_names = [inp.name for inp in session.get_inputs()]

                texts: list[str] = []
                labels: list[str] = []
                for lbl, phrases in _SEMANTIC_ANCHORS.items():
                    for phrase in phrases:
                        texts.append(phrase)
                        labels.append(lbl)
                self._anchor_labels = labels
                self._anchor_embeddings = self._encode(texts)
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("Semantic NLU ONNX load failed, using lexical fallback: %s", exc)
                return False

    def _encode(self, texts: list[str]) -> np.ndarray:
        assert self._tokenizer is not None and self._session is not None
        encs = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        outputs = self._session.run(None, feeds)[0]
        mask = np.expand_dims(attention_mask, -1).astype(np.float32)
        summed = np.sum(outputs * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), 1e-9, None)
        emb = summed / counts
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.clip(norms, 1e-9, None)

    def _lexical_fallback_intent(self, text: str, modifier: str, target_class: str | None) -> tuple[str, float]:
        lower = text.lower()
        if modifier == "out_of_scope":
            return "out_of_scope", 0.85
        if modifier == "clarify":
            return "clarify", 0.85
        if modifier == "previous_observation":
            return "previous_observation", 0.85
        if modifier == "place_summary":
            return "place_summary", 0.85
        if modifier == "check_changes" or any(
            k in lower for k in ("change", "again", "differ", "बदल", "ಬದಲ")
        ):
            return "check_changes", 0.90
        if modifier == "describe_surroundings" or any(
            k in lower for k in ("around", "surround", "in front", "describe", "what is here", "what's here", "आसपास", "सामने", "ಸುತ್ತ", "ಮುಂದೆ")
        ):
            return "describe_surroundings", 0.90
        if target_class is not None or any(
            k in lower for k in ("how many", "see", "visible", "anyone", "there", "कितने", "ಎಷ್ಟು", "ಇದೆಯಾ", "कहाँ", "ಎಲ್ಲಿ")
        ):
            return "object_query", 0.80
        return "unknown", 0.35

    def analyze(
        self,
        text: str,
        session_active: bool = False,
        has_observation: bool = False,
        last_referenced_class: str | None = None,
    ) -> IntentAnalysis:
        """Analyze user utterance into structured command, semantic intent, entities, and coreference."""
        cleaned = text.strip()
        if not cleaned:
            return IntentAnalysis(
                command_intent="unknown",
                semantic_intent="empty",
                confidence=0.0,
            )

        # 1. Fast path for unambiguous system/device controls (stop, pause, language switch, contrast, speed)
        fast_cmd, target_lang = parse_fast_control_command(cleaned)
        if fast_cmd != "unknown":
            return IntentAnalysis(
                command_intent=fast_cmd,
                semantic_intent=fast_cmd,
                confidence=0.98,
                target_language=target_lang,
                method="rule_fast_path",
            )

        target_class, used_coref = extract_target_class(cleaned, last_referenced_class)
        modifier = detect_modifier(cleaned)

        # 2. Semantic ONNX embedding matching (or lexical fallback if offline without ONNX file)
        sem_intent = "unknown"
        sem_conf = 0.0
        method: str = "lexical_fallback"

        if self.is_loaded or self.load_model():
            q_emb = self._encode([cleaned])[0]
            assert self._anchor_embeddings is not None
            sims = self._anchor_embeddings @ q_emb
            best_idx = int(np.argmax(sims))
            sem_intent = self._anchor_labels[best_idx]
            sem_conf = round(float(np.clip(sims[best_idx], 0.0, 1.0)), 4)
            method = "semantic_onnx"
        else:
            sem_intent, sem_conf = self._lexical_fallback_intent(cleaned, modifier, target_class)

        # Disambiguate comparative / coreference / out-of-scope structural cues
        if modifier == "check_changes":
            sem_intent = "check_changes"
            sem_conf = max(sem_conf, 0.90)
        elif modifier == "describe_surroundings":
            sem_intent = "describe_surroundings"
            sem_conf = max(sem_conf, 0.90)
        elif modifier == "out_of_scope" and sem_conf < 0.72:
            sem_intent = "out_of_scope"
        elif modifier == "clarify":
            sem_intent = "clarify"
        elif modifier == "previous_observation":
            sem_intent = "previous_observation"
        elif modifier == "place_summary":
            sem_intent = "place_summary"
        elif modifier in ("disappeared", "more_or_fewer") and sem_intent == "object_query":
            sem_intent = "check_changes"
        elif used_coref and sem_intent in ("object_query", "coreference_followup", "unknown"):
            sem_intent = "coreference_followup"

        # 3. Protect weak/noisy matches before mapping to side-effect commands or actions
        lower_cleaned = cleaned.lower()
        has_slow_cue = any(k in lower_cleaned for k in ("slow", "slower", "धीरे", "ನಿಧಾನ"))
        has_help_cue = any(k in lower_cleaned for k in ("help", "what can you do", "मदद", "सहायता", "क्या कर सकते", "ಸಹಾಯ", "ಏನು ಮಾಡಬಲ್ಲಿರಿ"))

        is_isolated_noun = target_class is not None and len(cleaned.split()) <= 1
        if sem_conf < 0.40 and (target_class is None or is_isolated_noun):
            sem_intent = "unknown"
            command_intent = "unknown"
            target_class = None
            needs_fresh = False
        elif sem_conf < 0.54 and target_class is None and modifier == "none":
            sem_intent = "unknown"
            command_intent = "unknown"
            needs_fresh = False
        elif sem_intent == "speak_slowly" and sem_conf < 0.65 and not has_slow_cue:
            sem_intent = "unknown"
            command_intent = "unknown"
            needs_fresh = False
        elif sem_intent == "clarify" and sem_conf < 0.65 and modifier != "clarify":
            sem_intent = "unknown"
            command_intent = "unknown"
            needs_fresh = False
        elif sem_intent == "help" and sem_conf < 0.65 and not has_help_cue:
            sem_intent = "unknown"
            command_intent = "unknown"
            needs_fresh = False
        else:
            # 4. Map validated semantic intent + session state -> actionable CommandIntent & fresh-capture flag
            command_intent = "follow_up"
            needs_fresh = False

            if sem_intent == "help":
                command_intent = "help"
            elif sem_intent == "speak_slowly":
                command_intent = "speak_slowly"
            elif sem_intent == "clarify":
                command_intent = "clarify"
            elif sem_intent == "describe_surroundings":
                if not session_active:
                    command_intent = "start_awareness"
                    needs_fresh = True
                elif not has_observation:
                    command_intent = "start_awareness"
                    needs_fresh = True
                else:
                    command_intent = "follow_up"
                    needs_fresh = False
            elif sem_intent == "check_changes":
                command_intent = "check_again"
                needs_fresh = session_active
            elif sem_intent == "coreference_followup":
                command_intent = "follow_up"
                needs_fresh = session_active and modifier in ("still_there", "none")
            elif sem_intent in ("object_query", "place_summary", "previous_observation", "out_of_scope"):
                command_intent = "follow_up"
                needs_fresh = session_active and modifier == "still_there"
            elif sem_conf < 0.54 and target_class is None:
                command_intent = "unknown"

        return IntentAnalysis(
            command_intent=command_intent,
            semantic_intent=sem_intent,
            confidence=sem_conf,
            target_class=target_class,
            used_coreference=used_coref,
            needs_fresh_observation=needs_fresh,
            modifier=modifier,  # type: ignore[arg-type]
            method=method,  # type: ignore[arg-type]
        )


nlu_service = MultilingualNLUService()
