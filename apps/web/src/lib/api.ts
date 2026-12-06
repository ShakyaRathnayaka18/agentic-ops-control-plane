import type {
  ContextInfo,
  DocumentSummary,
  HealthStatus,
  HitlDecisionResponse,
  PendingApprovalQueueItem,
  Persona,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

function personaHeaders(persona: Persona): Record<string, string> {
  return {
    "Content-Type": "application/json",
    "X-Tenant-Slug": persona.tenantSlug,
    "X-User-Email": persona.email,
    "X-User-Role": persona.role,
  };
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchContext(persona: Persona): Promise<ContextInfo> {
  const res = await fetch(`${API_BASE}/api/v1/context`, {
    headers: personaHeaders(persona),
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`Context fetch failed (${res.status})`);
  return res.json();
}

export async function fetchDocuments(persona: Persona): Promise<DocumentSummary[]> {
  const res = await fetch(`${API_BASE}/api/v1/documents`, {
    headers: personaHeaders(persona),
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`Documents fetch failed (${res.status})`);
  return res.json();
}

export async function fetchApprovals(
  persona: Persona
): Promise<PendingApprovalQueueItem[]> {
  const res = await fetch(`${API_BASE}/api/v1/approvals`, {
    headers: personaHeaders(persona),
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`Approvals fetch failed (${res.status})`);
  return res.json();
}

export async function decideRun(
  persona: Persona,
  threadId: string,
  decision: "approve" | "reject",
  reason?: string
): Promise<HitlDecisionResponse> {
  const res = await fetch(`${API_BASE}/api/v1/runs/${encodeURIComponent(threadId)}/${decision}`, {
    method: "POST",
    headers: personaHeaders(persona),
    body: JSON.stringify({ reason: reason || null }),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return res.json();
}

export interface StreamHandlers {
  onEvent: (eventName: string, data: Record<string, unknown>) => void;
}

/**
 * Consume FastAPI `POST /api/v1/agent/stream` Server-Sent Events (SSE) incrementally.
 */
export async function streamAgentRun(
  persona: Persona,
  payload: { message: string; use_reranker?: boolean; top_k?: number },
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/agent/stream`, {
    method: "POST",
    headers: personaHeaders(persona),
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `Stream failed with HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processFrame = (frame: string) => {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const rawLine of frame.split(/\r?\n/)) {
      if (rawLine.startsWith("event:")) {
        eventName = rawLine.slice(6).trim();
      } else if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    try {
      const parsed = JSON.parse(dataLines.join("\n"));
      handlers.onEvent(eventName, parsed);
    } catch {
      // ignore malformed keep-alive comments
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx: number;
    while ((sepIdx = buffer.search(/\r?\n\r?\n/)) !== -1) {
      const match = buffer.match(/\r?\n\r?\n/);
      const sepLen = match ? match[0].length : 2;
      const frame = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + sepLen);
      if (frame.trim()) processFrame(frame);
    }
  }

  if (buffer.trim()) {
    processFrame(buffer);
  }
}
