export type SessionStatus = "idle" | "active" | "paused";
export type PermissionStateStatus = "prompt" | "granted" | "denied" | "unavailable";
export type SupportedLanguage = "en" | "hi" | "kn";

export type VoiceVisualState =
  | "idle"
  | "listening"
  | "processing"
  | "speaking"
  | "paused"
  | "error";

export interface DetectedObject {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  center_normalized: [number, number];
  area_ratio: number;
}

export interface ObservationResult {
  observation_index: 1 | 2;
  session_id: string;
  captured_at: string;
  image_width: number;
  image_height: number;
  mean_brightness: number;
  is_low_light: boolean;
  is_blurry: boolean;
  blur_score: number;
  detections: DetectedObject[];
  uncertain_detections: DetectedObject[];
  class_counts: Record<string, number>;
  total_reliable_objects: number;
  spoken_summary: string;
  language: string;
  timing_ms?: Record<string, number>;
}

export interface ObjectChange {
  class_name: string;
  change_type: "appeared" | "disappeared" | "increased" | "decreased" | "unchanged";
  count_before: number;
  count_after: number;
  delta: number;
  avg_confidence_before: number;
  avg_confidence_after: number;
}

export interface ComparisonResult {
  session_id: string;
  compared_at: string;
  reliability: "high" | "moderate" | "low" | "uncertain";
  camera_shifted: boolean;
  scene_similarity_score: number;
  angle_warning: string | null;
  uncertainty_reasons: string[];
  changes: ObjectChange[];
  unchanged_classes: ObjectChange[];
  uncertain_classes: string[];
  has_meaningful_change: boolean;
  spoken_summary: string;
  language: string;
  timing_ms?: Record<string, number>;
}

export type CommandIntent =
  | "start_awareness"
  | "capture_first"
  | "capture_second"
  | "check_again"
  | "compare"
  | "pause"
  | "resume"
  | "stop"
  | "stop_listening"
  | "stop_everything"
  | "switch_language"
  | "repeat"
  | "clarify"
  | "speak_slowly"
  | "speak_normal"
  | "high_contrast"
  | "normal_contrast"
  | "help"
  | "follow_up"
  | "unknown";

export interface IntentAnalysis {
  command_intent: CommandIntent;
  semantic_intent: string;
  confidence: number;
  target_class: string | null;
  used_coreference: boolean;
  needs_fresh_observation: boolean;
  modifier: string;
  target_language: string | null;
  method: string;
}

export interface TranscriptionResult {
  session_id: string;
  text: string;
  detected_language: string;
  detected_language_name: string;
  language_confidence: number;
  duration_seconds: number;
  recognized_command: CommandIntent;
  semantic_analysis?: IntentAnalysis | null;
  target_language: string | null;
  active_language: string;
  language_supported_for_speech_templates: boolean;
  notice: string | null;
  timing_ms?: Record<string, number>;
  whisper_language?: string;
  whisper_confidence?: number;
  transcript_language?: string;
  retry_attempted?: boolean;
  retry_target_language?: string | null;
  retry_transcript?: string | null;
  retry_accepted?: boolean;
  language_selection_reason?: string;
  session_language_before?: string;
  session_language_after?: string;
  response_language?: string;
  build_id?: string;
}

export interface AskResponse {
  session_id: string;
  question: string;
  answer: string;
  language: string;
  grounded: boolean;
  answered_from_data: boolean;
  referenced_observation: "none" | "obs1" | "obs2" | "comparison";
  referenced_class?: string | null;
  reasoning_path?: string;
  needs_fresh_observation?: boolean;
  answer_en?: string | null;
  observation_age_seconds?: number | null;
  timing_ms?: Record<string, number>;
}

export interface SessionStateResponse {
  session_id: string;
  status: SessionStatus;
  active_language: string;
  has_observation_1: boolean;
  has_observation_2: boolean;
  has_comparison: boolean;
  observation_1: ObservationResult | null;
  observation_2: ObservationResult | null;
  comparison: ComparisonResult | null;
  message: string;
}

export interface LanguageEntry {
  code: string;
  name: string;
  native_name: string;
  eighth_schedule: boolean;
  demonstrable: boolean;
  speech_recognition: {
    supported: boolean;
    tier: "demonstrable" | "experimental" | "unsupported";
    whisper_code: string | null;
    notes: string;
  };
  speech_output: {
    bcp47_tags: string[];
    requires_device_voice: boolean;
    templates_available: boolean;
    notes: string;
  };
  offline_available: {
    stt_offline_after_download: boolean;
    templates_available: boolean;
    tts_depends_on_device_voices: boolean;
  };
}

export interface ModelRuntimeInfo {
  vision_model: string;
  vision_loaded: boolean;
  vision_error: string | null;
  speech_model: string;
  speech_loaded: boolean;
  speech_error: string | null;
  configured_device: string;
  active_device: string;
  cuda_available: boolean;
  cuda_device_name: string | null;
  adv_reasoning_status?: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app_name: string;
  version: string;
  git_commit?: string;
  build_id?: string;
  server_started_at?: string;
  models: ModelRuntimeInfo;
  privacy_mode: string;
}

export interface CapabilitiesResponse {
  demonstrable_languages: string[];
  eighth_schedule_count: number;
  languages: LanguageEntry[];
  offline_features: string[];
  online_or_device_dependent_features: string[];
  privacy_guarantees: string[];
  models: ModelRuntimeInfo;
}

export interface DiagnosticTrace {
  interaction_id: string;
  timestamp: string;
  app_version?: string;
  git_commit?: string;
  build_id?: string;
  input_source: "microphone" | "debug_text";
  audio_duration_s: number | null;
  audio_format: string | null;
  audio_size_bytes: number | null;
  raw_transcription: string;
  normalized_transcription: string;
  detected_language: string;
  language_confidence: number | null;
  whisper_language?: string;
  whisper_confidence?: number | null;
  transcript_language?: string;
  retry_attempted?: boolean;
  retry_target_language?: string | null;
  retry_transcript?: string | null;
  retry_accepted?: boolean;
  language_selection_reason?: string;
  session_language_before?: string;
  session_language_after?: string;
  response_language?: string;
  predicted_intent: string;
  semantic_intent: string;
  semantic_confidence: number | null;
  nlu_method: string;
  extracted_objects: string[];
  used_coreference: boolean;
  session_id: string;
  selected_action: string;
  camera_status: string;
  observation_availability: string;
  api_status: string;
  generated_response: string;
  tts_language: string;
  tts_voice: string;
  error_details: string | null;
  stage_timings_ms: Record<string, number>;
  total_latency_ms: number;
}
