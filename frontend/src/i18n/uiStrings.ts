import type { SupportedLanguage } from "../types";

export interface UiStrings {
  languageName: string;
  voiceTestPhrase: string;
  onboardingPhrase: string;
  listeningStartedPhrase: string;
  listeningStoppedPhrase: string;
  cameraConfirmPhrase: string;
  sessionPausedPhrase: string;
  sessionResumedPhrase: string;
  sessionStoppedPhrase: string;
  emergencyStoppedPhrase: string;
  retrySpeechPhrase: string;
  helpPhrase: string;
  speakSlowlyPhrase: string;
  speakNormalPhrase: string;
  highContrastOnPhrase: string;
  highContrastOffPhrase: string;
  nothingToRepeatPhrase: string;
  awarenessNotActivePhrase: string;
  quickQuestions: string[];
}

export const UI_STRINGS: Record<SupportedLanguage, UiStrings> = {
  en: {
    languageName: "English",
    voiceTestPhrase: "SAATHI voice output test in English is active.",
    onboardingPhrase:
      "Hello, I am SAATHI, your personal awareness companion. You can ask me about your surroundings. Say Start awareness to begin, or say Help to learn what I can do.",
    listeningStartedPhrase: "Listening.",
    listeningStoppedPhrase: "Microphone stopped.",
    cameraConfirmPhrase: "Activating camera and checking your surroundings.",
    sessionPausedPhrase: "Awareness paused. Camera is off.",
    sessionResumedPhrase: "Awareness resumed. Camera is active.",
    sessionStoppedPhrase: "Awareness stopped. Camera is off and session data cleared.",
    emergencyStoppedPhrase: "Emergency stop activated. Microphone and camera are off.",
    retrySpeechPhrase: "I couldn't hear that clearly. Please try again.",
    helpPhrase:
      "I am SAATHI. Say Start awareness to scan your surroundings, Check again or What has changed to compare views, How many people are there to ask about objects, Switch to Hindi or Kannada, or Stop everything to turn off camera and microphone. SAATHI supports awareness and does not replace a cane, guide dog, or human judgment.",
    speakSlowlyPhrase: "Speaking slowly now.",
    speakNormalPhrase: "Speaking at normal speed.",
    highContrastOnPhrase: "High contrast mode enabled.",
    highContrastOffPhrase: "High contrast mode disabled.",
    nothingToRepeatPhrase: "I have not spoken an observation yet.",
    awarenessNotActivePhrase: "Camera awareness is not active yet. Say Start awareness to begin.",
    quickQuestions: [
      "What changed?",
      "What objects are visible?",
      "How many people are detected?",
      "Did anything new appear?",
      "What did you detect in the second observation?",
    ],
  },
  hi: {
    languageName: "हिन्दी (Hindi)",
    voiceTestPhrase: "साथी की हिंदी आवाज़ जांच सक्रिय है।",
    onboardingPhrase:
      "नमस्ते, मैं साथी हूँ, आपका व्यक्तिगत जागरूकता सहायक। शुरू करने के लिए जागरूकता शुरू करो कहें, या मदद कहें।",
    listeningStartedPhrase: "सुन रहा हूँ।",
    listeningStoppedPhrase: "माइक्रोफ़ोन बंद किया गया।",
    cameraConfirmPhrase: "कैमरा चालू कर रहा हूँ और आसपास देख रहा हूँ।",
    sessionPausedPhrase: "जागरूकता रोकी गई। कैमरा बंद है।",
    sessionResumedPhrase: "जागरूकता फिर से शुरू हुई। कैमरा चालू है।",
    sessionStoppedPhrase: "जागरूकता बंद की गई। कैमरा बंद है और सत्र डेटा हटाया गया।",
    emergencyStoppedPhrase: "आपातकालीन रोक सक्रिय। माइक्रोफ़ोन और कैमरा दोनों बंद हैं।",
    retrySpeechPhrase: "मैं स्पष्ट नहीं सुन सका। कृपया फिर से बोलें।",
    helpPhrase:
      "मैं साथी हूँ। आसपास देखने के लिए जागरूकता शुरू करो कहें, बदलाव जानने के लिए फिर से देखो या क्या बदला पूछें, या सब कुछ बंद करो कहें। साथी छड़ी या मानव निर्णय का विकल्प नहीं है।",
    speakSlowlyPhrase: "अब धीरे बोल रहा हूँ।",
    speakNormalPhrase: "सामान्य गति से बोल रहा हूँ।",
    highContrastOnPhrase: "उच्च कंट्रास्ट मोड चालू किया गया।",
    highContrastOffPhrase: "सामान्य कंट्रास्ट मोड चालू किया गया।",
    nothingToRepeatPhrase: "दोहराने के लिए अभी कोई उत्तर नहीं है।",
    awarenessNotActivePhrase: "जागरूकता अभी सक्रिय नहीं है। शुरू करने के लिए जागरूकता शुरू करो कहें।",
    quickQuestions: [
      "क्या बदला?",
      "क्या दिख रहा है?",
      "कितने लोग हैं?",
      "क्या कुछ नया आया?",
      "दूसरे अवलोकन में क्या दिखा?",
    ],
  },
  kn: {
    languageName: "ಕನ್ನಡ (Kannada)",
    voiceTestPhrase: "ಸಾಥಿ ಕನ್ನಡ ಧ್ವನಿ ಪರೀಕ್ಷೆ ಸಕ್ರಿಯವಾಗಿದೆ.",
    onboardingPhrase:
      "ನಮಸ್ಕಾರ, ನಾನು ಸಾಥಿ, ನಿಮ್ಮ ವೈಯಕ್ತಿಕ ಸುತ್ತಮುತ್ತಲಿನ ಅರಿವು ಸಹಾಯಕ. ಪ್ರಾರಂಭಿಸಲು ಅರಿವು ಪ್ರಾರಂಭಿಸಿ ಎಂದು ಹೇಳಿ, ಅಥವಾ ಸಹಾಯ ಎಂದು ಹೇಳಿ.",
    listeningStartedPhrase: "ಕೇಳುತ್ತಿದ್ದೇನೆ.",
    listeningStoppedPhrase: "ಮೈಕ್ರೋಫೋನ್ ನಿಲ್ಲಿಸಲಾಗಿದೆ.",
    cameraConfirmPhrase: "ಕ್ಯಾಮೆರಾ ಆನ್ ಮಾಡಿ ಸುತ್ತಮುತ್ತ ಪರಿಶೀಲಿಸುತ್ತಿದ್ದೇನೆ.",
    sessionPausedPhrase: "ಅರಿವು ವಿರಾಮಗೊಂಡಿದೆ. ಕ್ಯಾಮೆರಾ ಆಫ್ ಆಗಿದೆ.",
    sessionResumedPhrase: "ಅರಿವು ಮುಂದುವರಿದಿದೆ. ಕ್ಯಾಮೆರಾ ಸಕ್ರಿಯವಾಗಿದೆ.",
    sessionStoppedPhrase: "ಅರಿವು ನಿಲ್ಲಿಸಲಾಗಿದೆ. ಕ್ಯಾಮೆರಾ ಆಫ್ ಆಗಿದೆ ಮತ್ತು ಡೇಟಾ ಅಳಿಸಲಾಗಿದೆ.",
    emergencyStoppedPhrase: "ತುರ್ತು ನಿಲುಗಡೆ ಸಕ್ರಿಯ. ಮೈಕ್ರೋಫೋನ್ ಮತ್ತು ಕ್ಯಾಮೆರಾ ಆಫ್ ಆಗಿವೆ.",
    retrySpeechPhrase: "ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.",
    helpPhrase:
      "ನಾನು ಸಾಥಿ. ಸುತ್ತಮುತ್ತ ನೋಡಲು ಅರಿವು ಪ್ರಾರಂಭಿಸಿ ಎಂದು ಹೇಳಿ, ಬದಲಾವಣೆ ತಿಳಿಯಲು ಮತ್ತೆ ನೋಡಿ ಅಥವಾ ಏನು ಬದಲಾಗಿದೆ ಎಂದು ಕೇಳಿ, ಅಥವಾ ಎಲ್ಲವನ್ನೂ ನಿಲ್ಲಿಸಿ ಎಂದು ಹೇಳಿ.",
    speakSlowlyPhrase: "ಈಗ ನಿಧಾನವಾಗಿ ಮಾತನಾಡುತ್ತೇನೆ.",
    speakNormalPhrase: "ಸಾಮಾನ್ಯ ವೇಗದಲ್ಲಿ ಮಾತನಾಡುತ್ತೇನೆ.",
    highContrastOnPhrase: "ಹೆಚ್ಚಿನ ಕಾಂಟ್ರಾಸ್ಟ್ ಮೋಡ್ ಆನ್ ಆಗಿದೆ.",
    highContrastOffPhrase: "ಸಾಮಾನ್ಯ ಕಾಂಟ್ರಾಸ್ಟ್ ಮೋಡ್ ಆನ್ ಆಗಿದೆ.",
    nothingToRepeatPhrase: "ಪುನರಾವರ್ತಿಸಲು ಇನ್ನೂ ಯಾವುದೇ ಉತ್ತರವಿಲ್ಲ.",
    awarenessNotActivePhrase: "ಕ್ಯಾಮೆರಾ ಅರಿವು ಇನ್ನೂ ಸಕ್ರಿಯವಾಗಿಲ್ಲ. ಅರಿವು ಪ್ರಾರಂಭಿಸಿ ಎಂದು ಹೇಳಿ.",
    quickQuestions: [
      "ಏನು ಬದಲಾಗಿದೆ?",
      "ಯಾವ ವಸ್ತುಗಳು ಕಾಣುತ್ತಿವೆ?",
      "ಎಷ್ಟು ಜನರು ಇದ್ದಾರೆ?",
      "ಹೊಸದು ಏನಾದರೂ ಕಾಣಿಸಿದೆಯೇ?",
      "ಎರಡನೇ ವೀಕ್ಷಣೆಯಲ್ಲಿ ಏನು ಕಂಡುಬಂದಿದೆ?",
    ],
  },
};

export function toSupportedLanguage(code: string | undefined | null): SupportedLanguage {
  const base = (code || "en").toLowerCase().split("-")[0];
  if (base === "hi" || base === "kn") {
    return base;
  }
  return "en";
}
