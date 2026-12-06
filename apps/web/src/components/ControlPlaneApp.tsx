"use client";

import { useCallback, useEffect, useState } from "react";
import { AppSidebar } from "@/components/AppSidebar";
import { ChatPane } from "@/components/ChatPane";
import { type InspectorTab, TraceInspector } from "@/components/TraceInspector";
import {
  decideRun,
  fetchApprovals,
  fetchContext,
  fetchDocuments,
  fetchHealth,
  streamAgentRun,
} from "@/lib/api";
import { PERSONAS } from "@/lib/personas";
import type {
  ChatMessage,
  CitationItem,
  ContextInfo,
  DocumentSummary,
  GuardrailEvent,
  HealthStatus,
  HitlDecisionResponse,
  PendingApprovalQueueItem,
  PendingRefundCard,
  Persona,
  RunMetrics,
  ToolCallTrace,
  TraceSnapshot,
} from "@/lib/types";

function nowTimeLabel(): string {
  return new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function ControlPlaneApp() {
  const [persona, setPersona] = useState<Persona>(PERSONAS[0]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [contextInfo, setContextInfo] = useState<ContextInfo | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [approvals, setApprovals] = useState<PendingApprovalQueueItem[]>([]);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<InspectorTab>("trace");
  const [isStreaming, setIsStreaming] = useState(false);
  const [useReranker, setUseReranker] = useState(false);
  const [isDark, setIsDark] = useState(false);

  // Sync light/dark preference (defaults to crisp Light Mode per design-system/MASTER.md)
  useEffect(() => {
    const saved = window.localStorage.getItem("agentic-ops-theme");
    const dark = saved === "dark";
    setIsDark(dark);
    document.documentElement.classList.toggle("dark", dark);
  }, []);

  const handleToggleTheme = () => {
    setIsDark((prev) => {
      const next = !prev;
      document.documentElement.classList.toggle("dark", next);
      window.localStorage.setItem("agentic-ops-theme", next ? "dark" : "light");
      return next;
    });
  };

  const refreshPersonaData = useCallback(async (targetPersona: Persona) => {
    try {
      const [ctx, docs, queue] = await Promise.all([
        fetchContext(targetPersona),
        fetchDocuments(targetPersona),
        fetchApprovals(targetPersona),
      ]);
      setContextInfo(ctx);
      setDocuments(docs);
      setApprovals(queue);
    } catch {
      // keep prior state if backend is momentarily restarting
    }
  }, []);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    refreshPersonaData(persona);
  }, [persona, refreshPersonaData]);

  const selectedTrace: TraceSnapshot | null =
    messages.find((m) => m.id === selectedMessageId && m.trace)?.trace ??
    [...messages].reverse().find((m) => m.trace)?.trace ??
    null;

  const handleSendMessage = async (text: string) => {
    const userMsgId = `u-${Date.now()}`;
    const assistantMsgId = `a-${Date.now() + 1}`;
    const initialTrace: TraceSnapshot = {
      threadId: "",
      stage: "guardrail",
      tenantSlug: persona.tenantSlug,
      role: persona.role,
      allowedAccessLevels: contextInfo?.allowed_access_levels ?? [],
      guardrail: null,
      retrievalLatencyMs: null,
      citations: [],
      toolCalls: [],
      pendingRefund: null,
      metrics: null,
    };

    const userMsg: ChatMessage = {
      id: userMsgId,
      sender: "user",
      text,
      timestamp: nowTimeLabel(),
      personaName: persona.name,
      personaRole: persona.role,
    };
    const assistantMsg: ChatMessage = {
      id: assistantMsgId,
      sender: "assistant",
      text: "",
      timestamp: nowTimeLabel(),
      status: "streaming",
      trace: initialTrace,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setSelectedMessageId(assistantMsgId);
    setActiveTab("trace");
    setIsStreaming(true);

    const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
      setMessages((prev) => prev.map((m) => (m.id === assistantMsgId ? updater(m) : m)));
    };

    let pendingToolArgs: Record<string, Record<string, unknown>> = {};

    try {
      await streamAgentRun(
        persona,
        { message: text, use_reranker: useReranker, top_k: 4 },
        {
          onEvent: (eventName, data) => {
            if (eventName === "run_started") {
              updateAssistant((m) => ({
                ...m,
                threadId: String(data.thread_id || ""),
                trace: {
                  ...(m.trace ?? initialTrace),
                  threadId: String(data.thread_id || ""),
                  allowedAccessLevels: (data.allowed_access_levels as string[]) ?? [],
                  stage: "guardrail",
                },
              }));
            } else if (eventName === "guardrail") {
              const g = data as unknown as GuardrailEvent;
              updateAssistant((m) => ({
                ...m,
                status: g.blocked ? "blocked" : m.status,
                trace: {
                  ...(m.trace ?? initialTrace),
                  guardrail: g,
                  stage: g.blocked ? "blocked" : "retrieval",
                },
              }));
            } else if (eventName === "retrieval") {
              const citations = (data.citations as CitationItem[]) ?? [];
              const latency = Number(data.latency_ms ?? 0);
              updateAssistant((m) => ({
                ...m,
                trace: {
                  ...(m.trace ?? initialTrace),
                  citations,
                  retrievalLatencyMs: latency,
                  stage: "tools",
                },
              }));
            } else if (eventName === "tool_call") {
              const toolName = String(data.tool_name || "");
              pendingToolArgs = {
                ...pendingToolArgs,
                [toolName]: (data.arguments as Record<string, unknown>) ?? {},
              };
            } else if (eventName === "tool_result") {
              const toolName = String(data.tool_name || "");
              const tc: ToolCallTrace = {
                tool_name: toolName,
                arguments: pendingToolArgs[toolName] ?? {},
                is_error: Boolean(data.is_error),
                result: data.result,
                latency_ms: Number(data.latency_ms ?? 0),
              };
              updateAssistant((m) => ({
                ...m,
                trace: {
                  ...(m.trace ?? initialTrace),
                  toolCalls: [...(m.trace?.toolCalls ?? []), tc],
                  stage: "tools",
                },
              }));
            } else if (eventName === "hitl_interrupt") {
              const card = data as unknown as PendingRefundCard;
              updateAssistant((m) => ({
                ...m,
                status: "interrupted_hitl",
                trace: {
                  ...(m.trace ?? initialTrace),
                  pendingRefund: card,
                  stage: "hitl_paused",
                },
              }));
            } else if (eventName === "token") {
              const piece = String(data.text || "");
              updateAssistant((m) => ({
                ...m,
                text: `${m.text}${piece}`,
                trace: {
                  ...(m.trace ?? initialTrace),
                  stage: m.trace?.pendingRefund ? "hitl_paused" : "streaming",
                },
              }));
            } else if (eventName === "metrics") {
              const metrics = data as unknown as RunMetrics;
              updateAssistant((m) => ({
                ...m,
                trace: {
                  ...(m.trace ?? initialTrace),
                  metrics,
                },
              }));
            } else if (eventName === "done") {
              const finalStatus = String(data.status || "completed") as ChatMessage["status"];
              updateAssistant((m) => ({
                ...m,
                text: m.text || String(data.answer || ""),
                status: finalStatus,
                trace: {
                  ...(m.trace ?? initialTrace),
                  stage:
                    finalStatus === "blocked"
                      ? "blocked"
                      : finalStatus === "interrupted_hitl"
                        ? "hitl_paused"
                        : "completed",
                },
              }));
            } else if (eventName === "error") {
              updateAssistant((m) => ({
                ...m,
                status: "error",
                text: `Error: ${String(data.message || "Unknown agent error")}`,
                trace: {
                  ...(m.trace ?? initialTrace),
                  stage: "error",
                  errorMessage: String(data.message || ""),
                },
              }));
            }
          },
        }
      );
    } catch (err) {
      updateAssistant((m) => ({
        ...m,
        status: "error",
        text: err instanceof Error ? `Connection error: ${err.message}` : "Streaming failed.",
      }));
    } finally {
      setIsStreaming(false);
      refreshPersonaData(persona);
    }
  };

  const handleDecideApproval = async (
    threadId: string,
    decision: "approve" | "reject",
    reason?: string
  ): Promise<HitlDecisionResponse | null> => {
    const res = await decideRun(persona, threadId, decision, reason);
    setMessages((prev) =>
      prev.map((m) =>
        m.threadId === threadId
          ? {
              ...m,
              status: "completed",
              hitlOutcome: res,
            }
          : m
      )
    );
    await refreshPersonaData(persona);
    return res;
  };

  return (
    <div className="bg-background text-foreground flex h-screen flex-col overflow-hidden lg:flex-row">
      <AppSidebar
        persona={persona}
        onSelectPersona={setPersona}
        contextInfo={contextInfo}
        health={health}
        pendingCount={approvals.length}
        isStreaming={isStreaming}
        isDark={isDark}
        onToggleTheme={handleToggleTheme}
        onRunScenario={handleSendMessage}
        onOpenApprovals={() => setActiveTab("approvals")}
      />

      <ChatPane
        persona={persona}
        messages={messages}
        isStreaming={isStreaming}
        useReranker={useReranker}
        onToggleReranker={setUseReranker}
        onSendMessage={handleSendMessage}
        onClearChat={() => {
          setMessages([]);
          setSelectedMessageId(null);
        }}
        onSelectMessageTrace={(msg) => {
          setSelectedMessageId(msg.id);
          setActiveTab("trace");
        }}
        selectedMessageId={selectedMessageId}
        onOpenApprovals={() => setActiveTab("approvals")}
      />

      <TraceInspector
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        persona={persona}
        trace={selectedTrace}
        approvals={approvals}
        documents={documents}
        onRefreshApprovals={() => refreshPersonaData(persona)}
        onDecideApproval={handleDecideApproval}
      />
    </div>
  );
}
