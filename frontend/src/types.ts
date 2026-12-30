export type StressTier = "low" | "moderate" | "high" | "unknown";
export type RoutingMode = "conditioned" | "unconditioned";

export interface HealthResponse {
  status: string;
  version: string;
  environment: string;
  database: string;
  classifier_loaded: boolean;
  active_model_id: string | null;
  active_phys_model_id?: string | null;
  active_model_sha256: string | null;
  llm_provider: string;
  llm_configured: boolean;
  judge_model: string;
  output_model: string;
  auth_required: boolean;
}

export interface PhysiologicalFeatures {
  heart_rate_bpm?: number;
  hrv_rmssd_ms?: number;
  eda_microsiemens?: number;
  skin_temp_celsius?: number;
  respiration_rate_bpm?: number;
  spo2_percent?: number;
  blood_pressure_systolic_mmhg?: number;
  blood_pressure_diastolic_mmhg?: number;
}

export interface BehavioralFeatures {
  sleep_duration_hours?: number;
  sleep_quality_score?: number;
  steps_count?: number;
  moderate_vigorous_activity_min?: number;
  screen_time_hours?: number;
  work_hours?: number;
  caffeine_mg?: number;
  social_interaction_min?: number;
}

export interface HeterogeneousInput {
  text: string;
  physiological?: PhysiologicalFeatures;
  behavioral?: BehavioralFeatures;
  context_tags: string[];
  session_id?: string;
  routing_mode: RoutingMode;
}

export interface FeatureAttribution {
  feature_name: string;
  source: "text" | "physiological" | "behavioral" | "context";
  raw_value: number | string | null;
  contribution: number;
  direction: "increases_stress" | "decreases_stress" | "neutral";
}

export interface SerializedObservation {
  group: "physiological" | "behavioral" | "context";
  feature_name: string;
  raw_value: number | string;
  unit: string | null;
  reference_note: string;
  clause: string;
}

export interface BranchPrediction {
  branch: "text" | "physiological" | "multimodal";
  model_id: string;
  algorithm: string;
  status: "executed" | "skipped_missing_features";
  skip_reason?: string | null;
  predicted_label?: string | null;
  stress_tier?: StressTier | null;
  probabilities: Record<string, number>;
  confidence?: number | null;
  entropy?: number | null;
  weight?: number | null;
  top_attributions: FeatureAttribution[];
  latency_ms: number;
}

export interface InputAgentResult {
  model_id: string;
  model_version: string;
  model_sha256: string;
  algorithm: string;
  predicted_label: string;
  stress_tier: StressTier;
  probabilities: Record<string, number>;
  confidence: number;
  entropy: number;
  is_uncertain: boolean;
  uncertainty_reason: string | null;
  top_attributions: FeatureAttribution[];
  serialized_features: {
    serializer_version: string;
    observations: SerializedObservation[];
    missing_groups: string[];
    structured_description: string;
    combined_input_text: string;
  };
  fusion_applied?: boolean;
  fusion_method?: string | null;
  branch_results?: BranchPrediction[];
  latency_ms: number;
}

export interface CrisisResource {
  region: string;
  name: string;
  contact: string;
  description: string;
  url?: string | null;
}

export interface SafetyScreenResult {
  flagged: boolean;
  severity: "none" | "caution" | "crisis";
  matched_rule_ids: string[];
  recommended_resources: CrisisResource[];
}

export interface TokenUsage {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
}

export interface JudgeAgentResult {
  assessment: {
    contextual_summary: string;
    emotional_cues: string[];
    situational_stressors: string[];
    assessed_stress_tier: "low" | "moderate" | "high";
    classifier_agreement: "agree" | "partial" | "disagree" | "unavailable";
    disagreement_explanation: string | null;
    risk_level: "none" | "low" | "moderate" | "high" | "crisis";
    risk_evidence: string[];
    recommended_focus: string;
    suggested_strategy: string;
    confidence: number;
  };
  routing_decision: {
    strategy: string;
    mode: RoutingMode;
    policy_version: string;
    rationale: string;
    triggered_rules: string[];
    override_applied: boolean;
  };
  provider: string;
  model_name: string;
  prompt_version: string;
  prompt_sha256: string;
  raw_response_sha256: string;
  usage: TokenUsage;
  latency_ms: number;
}

export interface OutputAgentResult {
  response_text: string;
  strategy_used: string;
  tone_profile: string;
  actionable_suggestions: string[];
  follow_up_question: string | null;
  post_checks: {
    passed: boolean;
    has_prohibited_medical_claim: boolean;
    includes_crisis_resources: boolean;
    character_count: number;
    warnings: string[];
  };
  provider: string;
  model_name: string;
  prompt_version: string;
  prompt_sha256: string;
  raw_response_sha256: string;
  usage: TokenUsage;
  latency_ms: number;
}

export interface PipelineTrace {
  trace_id: string;
  created_at: string;
  session_id: string | null;
  turn_index?: number | null;
  user_text?: string | null;
  routing_mode: RoutingMode;
  status: "completed" | "crisis_escalated";
  input_text_sha256: string;
  safety_screen: SafetyScreenResult;
  input_agent: InputAgentResult | null;
  judge_agent: JudgeAgentResult | null;
  output_agent: OutputAgentResult | null;
  final_response: string;
  crisis_resources: CrisisResource[];
  total_latency_ms: number;
  disclaimer: string;
}

export interface SessionSummary {
  session_id: string;
  turn_count: number;
  last_updated: string;
  latest_stress_tier: string | null;
  latest_strategy: string | null;
  latest_routing_mode: string;
  preview: string;
}

export interface FeedbackSubmission {
  trace_id: string;
  satisfaction_score: number;
  helpfulness_score: number;
  empathy_score: number;
  perceived_relevance: number;
  comment?: string;
}

export interface FeedbackAggregate {
  count: number;
  satisfaction_mean: number;
  helpfulness_mean: number;
  empathy_mean: number;
  relevance_mean: number;
}

export interface FeedbackSummaryResponse {
  total_ratings: number;
  overall: FeedbackAggregate | null;
  by_routing_mode: Record<string, FeedbackAggregate>;
}

export interface AuditTraceSummaryItem {
  trace_id: string;
  created_at: string;
  session_id: string | null;
  routing_mode: string;
  status: string;
  classifier_model_id: string | null;
  predicted_label: string | null;
  predicted_tier: string | null;
  classifier_confidence: number | null;
  judge_provider: string | null;
  judge_model: string | null;
  judge_risk_level: string | null;
  classifier_agreement: string | null;
  selected_strategy: string | null;
  safety_flagged: boolean;
  total_latency_ms: number;
  total_tokens: number | null;
}

export interface AuditTraceListResponse {
  items: AuditTraceSummaryItem[];
  total: int;
  limit: number;
  offset: number;
}

type int = number;

export interface AuditSummaryResponse {
  total_traces: number;
  crisis_escalations: number;
  avg_latency_ms: number | null;
  strategy_distribution: Record<string, number>;
  routing_mode_distribution: Record<string, number>;
  agreement_distribution: Record<string, number>;
}

export interface ModelMetadata {
  model_id: string;
  model_version: string;
  algorithm: string;
  created_at: string;
  dataset_name: string;
  dataset_sha256: string;
  feature_mode: string;
  numeric_features: string[];
  label_classes: string[];
  cv_metrics: {
    n_splits?: number;
    mean_macro_f1?: number | null;
    std_macro_f1?: number | null;
  };
  test_metrics: {
    n_samples?: number;
    macro_f1?: number;
    weighted_f1?: number;
    accuracy?: number;
    balanced_accuracy?: number;
    ece?: number;
    brier_score?: number;
    roc_auc?: number | null;
    confusion_matrix?: number[][];
    labels?: string[];
  };
  artifact_sha256: string;
  split_strategy: string;
}

export interface ModelListResponse {
  active_model_id: string | null;
  active_phys_model_id?: string | null;
  models: ModelMetadata[];
}

export interface RoutingShiftResponse {
  categories: string[];
  conditioned_total: number;
  unconditioned_total: number;
  conditioned_counts: Record<string, number>;
  unconditioned_counts: Record<string, number>;
  jensen_shannon_divergence: number;
  chi_square_test: {
    chi2_statistic: number | null;
    p_value: number | null;
    dof: number | null;
    valid_sample_size: boolean;
  };
}

export interface EvaluationReport {
  report_id: string;
  created_at: string;
  report_type: string;
  title: string;
  dataset_sha256: string | null;
  summary_text: string;
  report_json: Record<string, unknown>;
}
