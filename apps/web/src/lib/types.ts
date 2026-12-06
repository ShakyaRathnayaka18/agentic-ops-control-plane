export type Role = "support_agent" | "support_manager" | "finance_admin";

export interface Persona {
  id: string;
  name: string;
  shortRole: string;
  tenantSlug: string;
  tenantName: string;
  email: string;
  role: Role;
  approvalCapLabel: string;
  accent: "sky" | "violet" | "emerald" | "amber";
}

export interface DemoScenario {
  id: string;
  label: string;
  tag: string;
  prompt: string;
  tenants: string[];
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  chat_model: string;
  embedding_model: string;
  gemini_configured: boolean;
  database: {
    connected: boolean;
    pgvector_enabled?: boolean;
    pgvector_version?: string | null;
  };
}

export interface ContextInfo {
  tenant_slug: string;
  user_email: string;
  role: Role;
  allowed_access_levels: string[];
  max_refund_approval_cents: number;
}

export interface DocumentSummary {
  id: string;
  doc_key: string;
  title: string;
  category: string;
  access_level: "public" | "support" | "manager_only" | "finance_internal";
  chunk_count: number;
  embedded_chunk_count: number;
  updated_at: string;
}

export interface CitationItem {
  doc_key: string;
  title: string;
  section_heading: string;
  access_level: string;
  citation: string;
  score: number;
}

export interface ToolCallTrace {
  tool_name: string;
  arguments: Record<string, unknown>;
  is_error: boolean;
  result: unknown;
  latency_ms: number;
}

export interface GuardrailEvent {
  blocked: boolean;
  category: string | null;
  reason: string | null;
  pii_redacted: string[];
}

export interface PendingRefundCard {
  thread_id: string;
  refund_request_id: string;
  order_number: string;
  amount_cents: number;
  amount_usd: number;
  currency: string;
  policy_code: string | null;
  reason: string;
  required_role: "support_manager" | "finance_admin";
  idempotency_key: string;
  status: string;
}

export interface RunMetrics {
  thread_id: string;
  model: string;
  total_latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  estimated_cost_per_1k_runs_usd: number;
  langfuse_trace_id?: string | null;
  spans: Array<{ name: string; latency_ms: number }>;
}

export interface PendingApprovalQueueItem {
  refund_request_id: string;
  thread_id: string | null;
  order_number: string;
  customer_name: string;
  customer_tier: string;
  amount_cents: number;
  amount_usd: number;
  currency: string;
  policy_code: string | null;
  reason: string;
  status: string;
  requested_by_email: string | null;
  required_role: "support_manager" | "finance_admin";
  can_approve_with_current_role: boolean;
  created_at: string;
}

export interface HitlDecisionResponse {
  thread_id: string;
  refund_request_id: string;
  order_number: string;
  amount_cents: number;
  amount_usd: number;
  decision: "approved" | "rejected";
  status: "settled" | "rejected" | "failed";
  reviewed_by_email: string;
  reviewed_by_role: string;
  n8n_execution_id: string | null;
  payout_reference: string | null;
  answer: string;
  settlement_receipt: Record<string, unknown> | null;
}

export interface TraceSnapshot {
  threadId: string;
  stage:
    | "idle"
    | "guardrail"
    | "retrieval"
    | "tools"
    | "hitl_paused"
    | "streaming"
    | "completed"
    | "blocked"
    | "error";
  tenantSlug: string;
  role: Role;
  allowedAccessLevels: string[];
  guardrail: GuardrailEvent | null;
  retrievalLatencyMs: number | null;
  citations: CitationItem[];
  toolCalls: ToolCallTrace[];
  pendingRefund: PendingRefundCard | null;
  metrics: RunMetrics | null;
  errorMessage?: string;
}

export interface ChatMessage {
  id: string;
  sender: "user" | "assistant" | "system";
  text: string;
  timestamp: string;
  personaName?: string;
  personaRole?: Role;
  threadId?: string;
  status?: "streaming" | "completed" | "interrupted_hitl" | "blocked" | "error";
  trace?: TraceSnapshot;
  hitlOutcome?: HitlDecisionResponse;
}
