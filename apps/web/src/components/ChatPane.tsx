"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  ArrowUpRight,
  Bot,
  CheckCircle2,
  Loader2,
  PauseCircle,
  Plus,
  ShieldAlert,
  User,
  Wrench,
  XCircle,
} from "lucide-react";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/input";
import { DEMO_SCENARIOS } from "@/lib/personas";
import { cn } from "@/lib/utils";
import type { ChatMessage, Persona } from "@/lib/types";

interface ChatPaneProps {
  persona: Persona;
  messages: ChatMessage[];
  isStreaming: boolean;
  useReranker: boolean;
  onToggleReranker: (val: boolean) => void;
  onSendMessage: (message: string) => void;
  onClearChat: () => void;
  onSelectMessageTrace: (msg: ChatMessage) => void;
  selectedMessageId: string | null;
  onOpenApprovals: () => void;
}

const STAGE_LABELS: Record<string, string> = {
  guardrail: "Checking PII & prompt-injection guardrails…",
  retrieval: "Searching RBAC-filtered policies…",
  tools: "Calling authenticated MCP tools…",
  hitl_paused: "Paused at HITL interrupt",
  streaming: "Streaming response…",
};

export function ChatPane({
  persona,
  messages,
  isStreaming,
  useReranker,
  onToggleReranker,
  onSendMessage,
  onClearChat,
  onSelectMessageTrace,
  selectedMessageId,
  onOpenApprovals,
}: ChatPaneProps) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);
  const starterScenarios = DEMO_SCENARIOS.filter((s) =>
    s.tenants.includes(persona.tenantSlug)
  ).slice(0, 4);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = draft.trim();
    if (!cleaned || isStreaming) return;
    setDraft("");
    onSendMessage(cleaned);
  };

  return (
    <section className="flex h-full min-h-0 flex-1 flex-col bg-background">
      {/* Workspace Header */}
      <header className="bg-card/80 flex h-14 shrink-0 items-center justify-between border-b border-border px-5 backdrop-blur-sm">
        <div className="flex items-center gap-2.5">
          <h1 className="text-sm font-semibold tracking-tight">Support &amp; Refund Triage</h1>
          <Badge variant="secondary" className="font-mono text-[10px]">
            {persona.role}
          </Badge>
        </div>
        <Button
          variant="outline"
          size="xs"
          onClick={onClearChat}
          disabled={isStreaming || messages.length === 0}
        >
          <Plus className="size-3.5" aria-hidden="true" />
          New Thread
        </Button>
      </header>

      {/* Conversation Stream */}
      <div className="flex-1 overflow-y-auto px-5 py-6">
        <div className="mx-auto max-w-2xl space-y-5">
          {messages.length === 0 && (
            <div className="flex min-h-[54vh] flex-col items-center justify-center py-6">
              <div className="bg-primary/10 text-primary mb-3 flex size-11 items-center justify-center rounded-xl border border-primary/20">
                <Bot className="size-5" aria-hidden="true" />
              </div>
              <h2 className="text-center text-lg font-semibold tracking-tight">
                Operations Desk — {persona.name}
              </h2>
              <p className="text-muted-foreground mt-1.5 max-w-md text-center text-xs leading-relaxed">
                Policies are SQL-filtered to{" "}
                <span className="font-mono font-medium text-foreground">{persona.tenantSlug}</span>{" "}
                ({persona.shortRole}) before retrieval. Cash refunds pause automatically for human
                approval.
              </p>

              <div className="mt-6 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
                {starterScenarios.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    disabled={isStreaming}
                    onClick={() => onSendMessage(s.prompt)}
                    className="bg-card hover:border-primary/40 group flex flex-col justify-between rounded-xl border border-border p-3.5 text-left shadow-xs transition-all duration-150 hover:shadow-sm"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-xs font-semibold text-foreground">{s.label}</span>
                      <ArrowUpRight
                        className="text-muted-foreground group-hover:text-primary size-3.5 shrink-0 transition-colors"
                        aria-hidden="true"
                      />
                    </div>
                    <div className="mt-2 flex items-center justify-between gap-2">
                      <Badge variant="secondary" className="font-mono text-[10px]">
                        {s.tag}
                      </Badge>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg) => {
            if (msg.sender === "user") {
              return (
                <div key={msg.id} className="flex items-start justify-end gap-3">
                  <div className="bg-primary text-primary-foreground max-w-[82%] rounded-2xl rounded-tr-sm px-4 py-2.5 text-sm leading-relaxed shadow-xs">
                    {msg.text}
                  </div>
                  <Avatar className="mt-0.5 size-7">
                    <AvatarFallback className="bg-secondary text-foreground text-[10px]">
                      <User className="size-3.5" aria-hidden="true" />
                    </AvatarFallback>
                  </Avatar>
                </div>
              );
            }

            const trace = msg.trace;
            const isSelected = msg.id === selectedMessageId;
            const isBlocked = msg.status === "blocked" || trace?.guardrail?.blocked;
            const stageLabel = trace ? STAGE_LABELS[trace.stage] : null;

            return (
              <div
                key={msg.id}
                onClick={() => onSelectMessageTrace(msg)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") onSelectMessageTrace(msg);
                }}
                className={cn(
                  "flex items-start gap-3 rounded-xl border p-4 transition-all duration-150",
                  isSelected
                    ? "bg-card border-primary/40 shadow-xs"
                    : "bg-card/70 hover:bg-card border-border/80"
                )}
              >
                <Avatar className="mt-0.5 size-7 shrink-0">
                  <AvatarFallback className="bg-primary/10 text-primary border border-primary/20">
                    <Bot className="size-3.5" aria-hidden="true" />
                  </AvatarFallback>
                </Avatar>

                <div className="min-w-0 flex-1 space-y-2.5">
                  {/* Top Metadata Line */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-xs font-semibold">Control Plane Agent</span>
                      {msg.status === "streaming" && stageLabel && (
                        <Badge variant="outline" className="text-muted-foreground font-normal">
                          <Loader2 className="size-3 animate-spin" aria-hidden="true" />
                          {stageLabel}
                        </Badge>
                      )}
                      {isBlocked && (
                        <Badge variant="destructive">
                          <ShieldAlert className="size-3" aria-hidden="true" />
                          Blocked by Guardrail
                        </Badge>
                      )}
                      {trace?.guardrail && trace.guardrail.pii_redacted.length > 0 && (
                        <Badge variant="secondary" className="font-mono text-[10px]">
                          PII Redacted: {trace.guardrail.pii_redacted.join(", ")}
                        </Badge>
                      )}
                    </div>

                    <div className="text-muted-foreground flex items-center gap-2 font-mono text-[11px] tabular-nums">
                      {trace && trace.toolCalls.length > 0 && (
                        <span className="inline-flex items-center gap-1">
                          <Wrench className="size-3" aria-hidden="true" />
                          {trace.toolCalls.length}
                        </span>
                      )}
                      {trace?.metrics && (
                        <span>{(trace.metrics.total_latency_ms / 1000).toFixed(2)}s</span>
                      )}
                      <span>{msg.timestamp}</span>
                    </div>
                  </div>

                  {/* Guardrail Alert or Formatted Markdown Answer */}
                  {isBlocked ? (
                    <Alert variant="destructive">
                      <ShieldAlert aria-hidden="true" />
                      <div>
                        <AlertTitle>Security Guardrail Triggered</AlertTitle>
                        <AlertDescription>{msg.text}</AlertDescription>
                      </div>
                    </Alert>
                  ) : msg.text ? (
                    <MarkdownMessage content={msg.text} />
                  ) : (
                    <p className="text-muted-foreground text-xs italic">Running workflow…</p>
                  )}

                  {/* Inline HITL Interrupt Card */}
                  {trace?.pendingRefund && !msg.hitlOutcome && (
                    <Card className="border-amber-300 bg-amber-50/70 shadow-none dark:border-amber-500/30 dark:bg-amber-500/10">
                      <CardContent className="flex flex-wrap items-center justify-between gap-3 p-3.5">
                        <div className="space-y-0.5">
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-900 dark:text-amber-200">
                            <PauseCircle
                              className="size-4 text-amber-600 dark:text-amber-400"
                              aria-hidden="true"
                            />
                            <span className="tabular-nums">
                              Paused for Approval: {trace.pendingRefund.order_number} ($
                              {trace.pendingRefund.amount_usd.toFixed(2)})
                            </span>
                          </div>
                          <p className="text-xs text-amber-900/80 dark:text-amber-200/80">
                            Requires{" "}
                            <span className="font-mono font-semibold">
                              {trace.pendingRefund.required_role}
                            </span>{" "}
                            sign-off • Policy{" "}
                            <span className="font-mono font-semibold">
                              {trace.pendingRefund.policy_code || "N/A"}
                            </span>
                          </p>
                        </div>
                        <Button
                          size="xs"
                          variant="default"
                          onClick={(e) => {
                            e.stopPropagation();
                            onOpenApprovals();
                          }}
                        >
                          Review in Queue
                        </Button>
                      </CardContent>
                    </Card>
                  )}

                  {/* HITL Post-Decision Outcome */}
                  {msg.hitlOutcome && (
                    <Alert
                      variant={msg.hitlOutcome.status === "settled" ? "success" : "destructive"}
                    >
                      {msg.hitlOutcome.status === "settled" ? (
                        <CheckCircle2 aria-hidden="true" />
                      ) : (
                        <XCircle aria-hidden="true" />
                      )}
                      <div>
                        <AlertTitle>
                          Refund {msg.hitlOutcome.status.toUpperCase()} by{" "}
                          {msg.hitlOutcome.reviewed_by_email}
                        </AlertTitle>
                        <AlertDescription>{msg.hitlOutcome.answer}</AlertDescription>
                      </div>
                    </Alert>
                  )}
                </div>
              </div>
            );
          })}
          <div ref={endRef} />
        </div>
      </div>

      {/* Bottom Composer */}
      <div className="bg-card/80 border-t border-border px-5 py-3.5 backdrop-blur-sm">
        <form onSubmit={handleSubmit} className="mx-auto max-w-2xl">
          <Card className="bg-card overflow-hidden shadow-xs focus-within:ring-2 focus-within:ring-ring/40">
            <Textarea
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSubmit(e);
                }
              }}
              placeholder={`Message Support Desk as ${persona.name}…`}
              className="resize-none border-0 bg-transparent px-3.5 pt-3 pb-2 shadow-none focus-visible:ring-0"
            />
            <Separator />
            <div className="bg-muted/40 flex items-center justify-between px-3 py-2">
              <label className="text-muted-foreground flex cursor-pointer items-center gap-2 text-xs">
                <Switch checked={useReranker} onCheckedChange={onToggleReranker} />
                <span>LLM Reranker</span>
              </label>

              <Button type="submit" size="sm" disabled={isStreaming || !draft.trim()}>
                {isStreaming ? (
                  <Loader2 className="size-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <ArrowUp className="size-3.5" aria-hidden="true" />
                )}
                <span>Send</span>
              </Button>
            </div>
          </Card>
        </form>
      </div>
    </section>
  );
}
