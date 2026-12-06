"use client";

import { useState } from "react";
import {
  Activity,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  Clock,
  Coins,
  FileText,
  Loader2,
  Lock,
  RefreshCw,
  ShieldCheck,
  ShieldX,
  Wrench,
  XCircle,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type {
  DocumentSummary,
  HitlDecisionResponse,
  PendingApprovalQueueItem,
  Persona,
  TraceSnapshot,
} from "@/lib/types";

export type InspectorTab = "trace" | "approvals" | "policies";

interface TraceInspectorProps {
  activeTab: InspectorTab;
  onSelectTab: (tab: InspectorTab) => void;
  persona: Persona;
  trace: TraceSnapshot | null;
  approvals: PendingApprovalQueueItem[];
  documents: DocumentSummary[];
  onRefreshApprovals: () => void;
  onDecideApproval: (
    threadId: string,
    decision: "approve" | "reject",
    reason?: string
  ) => Promise<HitlDecisionResponse | null>;
}

export function TraceInspector({
  activeTab,
  onSelectTab,
  persona,
  trace,
  approvals,
  documents,
  onRefreshApprovals,
  onDecideApproval,
}: TraceInspectorProps) {
  const [busyThread, setBusyThread] = useState<string | null>(null);
  const [reasonByThread, setReasonByThread] = useState<Record<string, string>>({});
  const [actionBanner, setActionBanner] = useState<{
    kind: "success" | "destructive";
    title: string;
    text: string;
  } | null>(null);

  const handleDecision = async (threadId: string, decision: "approve" | "reject") => {
    setBusyThread(threadId);
    setActionBanner(null);
    try {
      const res = await onDecideApproval(threadId, decision, reasonByThread[threadId]);
      if (res) {
        setActionBanner({
          kind: res.status === "failed" ? "destructive" : "success",
          title: res.status === "settled" ? "Refund Settled via n8n" : `Decision: ${res.status}`,
          text:
            res.status === "settled"
              ? `${res.order_number} ($${res.amount_usd.toFixed(2)}) • exec ${res.n8n_execution_id}`
              : res.answer,
        });
      }
    } catch (err) {
      setActionBanner({
        kind: "destructive",
        title: "Action Blocked",
        text: err instanceof Error ? err.message : "Failed to submit HITL decision.",
      });
    } finally {
      setBusyThread(null);
    }
  };

  return (
    <aside className="bg-card flex h-full min-h-0 w-full flex-col border-l border-border lg:w-[396px] lg:shrink-0">
      <Tabs
        value={activeTab}
        onValueChange={(v) => onSelectTab(v as InspectorTab)}
        className="flex h-full min-h-0 flex-col"
      >
        <div className="flex h-14 shrink-0 items-center border-b border-border px-3">
          <TabsList>
            <TabsTrigger value="trace">
              <Activity className="size-3.5" aria-hidden="true" />
              Trace
            </TabsTrigger>
            <TabsTrigger value="approvals">
              <ShieldCheck className="size-3.5" aria-hidden="true" />
              Approvals
              {approvals.length > 0 && (
                <Badge variant="warning" className="ml-0.5 px-1.5 py-0 font-mono text-[10px]">
                  {approvals.length}
                </Badge>
              )}
            </TabsTrigger>
            <TabsTrigger value="policies">
              <BookOpen className="size-3.5" aria-hidden="true" />
              Docs ({documents.length})
            </TabsTrigger>
          </TabsList>
        </div>

        {/* TAB 1: LIVE TRACE */}
        <TabsContent value="trace" className="flex-1 space-y-4 overflow-y-auto p-4">
          {!trace ? (
            <div className="text-muted-foreground bg-background flex h-44 items-center justify-center rounded-xl border border-dashed border-border p-6 text-center text-xs">
              Run a query to inspect live latency, token cost, RBAC citations, and MCP tool calls.
            </div>
          ) : (
            <>
              {/* Metrics Row */}
              <div className="grid grid-cols-3 gap-2">
                <Card className="bg-background shadow-none">
                  <CardContent className="p-3">
                    <div className="text-muted-foreground flex items-center gap-1 text-[10px] font-medium">
                      <Clock className="size-3" aria-hidden="true" /> Latency
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold tabular-nums">
                      {trace.metrics
                        ? `${(trace.metrics.total_latency_ms / 1000).toFixed(2)}s`
                        : "—"}
                    </div>
                  </CardContent>
                </Card>
                <Card className="bg-background shadow-none">
                  <CardContent className="p-3">
                    <div className="text-muted-foreground flex items-center gap-1 text-[10px] font-medium">
                      <Activity className="size-3" aria-hidden="true" /> Tokens
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold tabular-nums">
                      {trace.metrics
                        ? `${trace.metrics.input_tokens + trace.metrics.output_tokens}`
                        : "—"}
                    </div>
                  </CardContent>
                </Card>
                <Card className="bg-background shadow-none">
                  <CardContent className="p-3">
                    <div className="text-muted-foreground flex items-center gap-1 text-[10px] font-medium">
                      <Coins className="size-3" aria-hidden="true" /> / 1k Runs
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-emerald-700 tabular-nums dark:text-emerald-400">
                      {trace.metrics
                        ? `$${trace.metrics.estimated_cost_per_1k_runs_usd.toFixed(2)}`
                        : "—"}
                    </div>
                  </CardContent>
                </Card>
              </div>

              {/* Guardrail Verdict */}
              {trace.guardrail && (
                <Alert variant={trace.guardrail.blocked ? "destructive" : "success"}>
                  {trace.guardrail.blocked ? (
                    <ShieldX aria-hidden="true" />
                  ) : (
                    <ShieldCheck aria-hidden="true" />
                  )}
                  <div className="flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <AlertTitle>
                        {trace.guardrail.blocked
                          ? `Blocked (${trace.guardrail.category})`
                          : "Guardrails Passed"}
                      </AlertTitle>
                      <span className="font-mono text-[10px] opacity-80">
                        PII:{" "}
                        {trace.guardrail.pii_redacted.length > 0
                          ? trace.guardrail.pii_redacted.join(", ")
                          : "none"}
                      </span>
                    </div>
                  </div>
                </Alert>
              )}

              {/* Citations */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <h3 className="text-muted-foreground text-[11px] font-semibold uppercase tracking-wider">
                    Policy Citations ({trace.citations.length})
                  </h3>
                  {trace.retrievalLatencyMs !== null && (
                    <span className="text-muted-foreground font-mono text-[10px] tabular-nums">
                      {trace.retrievalLatencyMs.toFixed(0)} ms
                    </span>
                  )}
                </div>
                {trace.citations.length === 0 ? (
                  <p className="text-muted-foreground text-xs">No chunks retrieved.</p>
                ) : (
                  <div className="space-y-1.5">
                    {trace.citations.map((c, idx) => (
                      <Card key={`${c.doc_key}-${idx}`} className="bg-background shadow-none">
                        <CardContent className="p-2.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-primary truncate font-mono text-[11px] font-medium">
                              {c.doc_key}
                            </span>
                            <Badge variant="secondary" className="font-mono text-[10px]">
                              {c.access_level}
                            </Badge>
                          </div>
                          <p className="text-muted-foreground mt-1 text-[11px]">
                            {c.section_heading}
                          </p>
                        </CardContent>
                      </Card>
                    ))}
                  </div>
                )}
              </div>

              {/* MCP Tool Calls */}
              <div className="space-y-2">
                <h3 className="text-muted-foreground text-[11px] font-semibold uppercase tracking-wider">
                  MCP Tool Calls ({trace.toolCalls.length})
                </h3>
                {trace.toolCalls.length === 0 ? (
                  <p className="text-muted-foreground text-xs">No MCP tools called.</p>
                ) : (
                  <div className="space-y-2">
                    {trace.toolCalls.map((tc, idx) => (
                      <Collapsible key={`${tc.tool_name}-${idx}`} defaultOpen={idx === 0}>
                        <Card className="bg-background overflow-hidden shadow-none">
                          <CollapsibleTrigger className="hover:bg-accent/60 flex w-full items-center justify-between px-3 py-2 text-left text-xs transition-colors duration-150 [&[data-state=open]>div>svg.chev]:rotate-90">
                            <div className="flex items-center gap-2">
                              <ChevronRight
                                className="chev text-muted-foreground size-3.5 transition-transform duration-150"
                                aria-hidden="true"
                              />
                              <Wrench className="text-muted-foreground size-3.5" aria-hidden="true" />
                              <span className="font-mono font-medium">{tc.tool_name}</span>
                            </div>
                            <div className="flex items-center gap-2">
                              <Badge
                                variant={tc.is_error ? "destructive" : "success"}
                                className="font-mono text-[10px]"
                              >
                                {tc.is_error ? "BLOCKED" : "OK"}
                              </Badge>
                              <span className="text-muted-foreground font-mono text-[10px] tabular-nums">
                                {tc.latency_ms.toFixed(0)}ms
                              </span>
                            </div>
                          </CollapsibleTrigger>
                          <CollapsibleContent>
                            <Separator />
                            <div className="space-y-2.5 p-3">
                              <div>
                                <div className="text-muted-foreground mb-1 font-mono text-[10px] font-medium">
                                  ARGUMENTS
                                </div>
                                <pre className="bg-muted overflow-x-auto rounded-md p-2 font-mono text-[10px]">
                                  {JSON.stringify(tc.arguments, null, 2)}
                                </pre>
                              </div>
                              <div>
                                <div className="text-muted-foreground mb-1 font-mono text-[10px] font-medium">
                                  RESULT
                                </div>
                                <pre className="bg-muted max-h-44 overflow-auto rounded-md p-2 font-mono text-[10px]">
                                  {JSON.stringify(tc.result, null, 2)}
                                </pre>
                              </div>
                            </div>
                          </CollapsibleContent>
                        </Card>
                      </Collapsible>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </TabsContent>

        {/* TAB 2: HITL APPROVALS */}
        <TabsContent value="approvals" className="flex-1 space-y-3 overflow-y-auto p-4">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground text-[11px] font-semibold uppercase tracking-wider">
              Pending Queue ({persona.tenantSlug})
            </span>
            <Button variant="ghost" size="xs" onClick={onRefreshApprovals}>
              <RefreshCw className="size-3" aria-hidden="true" />
              Refresh
            </Button>
          </div>

          {actionBanner && (
            <Alert variant={actionBanner.kind}>
              {actionBanner.kind === "success" ? (
                <CheckCircle2 aria-hidden="true" />
              ) : (
                <XCircle aria-hidden="true" />
              )}
              <div>
                <AlertTitle>{actionBanner.title}</AlertTitle>
                <AlertDescription>{actionBanner.text}</AlertDescription>
              </div>
            </Alert>
          )}

          {approvals.length === 0 ? (
            <div className="text-muted-foreground bg-background flex h-44 items-center justify-center rounded-xl border border-dashed border-border p-6 text-center text-xs">
              No pending refund approvals. Trigger ORD-1042 or ORD-1045 to create a checkpointed
              HITL approval card.
            </div>
          ) : (
            approvals.map((item) => {
              const tid = item.thread_id;
              const isBusy = busyThread === tid;
              const canApprove = item.can_approve_with_current_role && Boolean(tid);
              const canReject = persona.role !== "support_agent" && Boolean(tid);

              return (
                <Card key={item.refund_request_id} className="bg-background shadow-xs">
                  <CardHeader className="pb-2.5">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <CardTitle className="flex items-center gap-2 font-mono">
                          <span>{item.order_number}</span>
                          <Badge variant="warning" className="font-mono text-[10px]">
                            {item.policy_code || "POLICY"}
                          </Badge>
                        </CardTitle>
                        <CardDescription className="mt-1">
                          {item.customer_name} ({item.customer_tier})
                        </CardDescription>
                      </div>
                      <div className="text-right">
                        <div className="font-mono text-base font-bold tabular-nums">
                          ${item.amount_usd.toFixed(2)}
                        </div>
                        <div className="text-muted-foreground font-mono text-[10px]">
                          needs {item.required_role}
                        </div>
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-3">
                    <p className="bg-muted text-muted-foreground rounded-md p-2.5 text-xs leading-relaxed">
                      {item.reason}
                    </p>

                    {!canApprove && (
                      <Alert variant="warning">
                        <Lock aria-hidden="true" />
                        <AlertDescription>
                          {persona.role === "support_agent"
                            ? `Switch operator to ${
                                item.required_role === "finance_admin"
                                  ? "Nadia (Finance Admin)"
                                  : "Kavinda (Support Manager)"
                              } to approve.`
                            : "Exceeds $500 manager cap — switch to Nadia (Finance Admin)."}
                        </AlertDescription>
                      </Alert>
                    )}

                    {tid && (canApprove || canReject) && (
                      <div className="space-y-2">
                        <Input
                          value={reasonByThread[tid] || ""}
                          onChange={(e) =>
                            setReasonByThread((prev) => ({ ...prev, [tid]: e.target.value }))
                          }
                          placeholder="Optional reviewer note…"
                        />
                        <div className="flex gap-2">
                          <Button
                            size="sm"
                            className="flex-1"
                            disabled={!canApprove || isBusy}
                            onClick={() => handleDecision(tid, "approve")}
                          >
                            {isBusy ? (
                              <Loader2 className="size-3.5 animate-spin" aria-hidden="true" />
                            ) : (
                              <CheckCircle2 className="size-3.5" aria-hidden="true" />
                            )}
                            Approve &amp; Settle
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={!canReject || isBusy}
                            onClick={() => handleDecision(tid, "reject")}
                          >
                            Reject
                          </Button>
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              );
            })
          )}
        </TabsContent>

        {/* TAB 3: LIVE RBAC POLICY DOCS */}
        <TabsContent value="policies" className="flex-1 space-y-2.5 overflow-y-auto p-4">
          <p className="text-muted-foreground text-xs leading-relaxed">
            Live SQL-filtered documents visible to{" "}
            <span className="font-mono font-medium text-foreground">{persona.role}</span> in{" "}
            <span className="font-mono font-medium text-foreground">{persona.tenantSlug}</span>.
          </p>
          {documents.map((doc) => (
            <Card key={doc.id} className="bg-background shadow-none">
              <CardContent className="space-y-1.5 p-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs font-medium">
                    <FileText className="text-primary size-3.5 shrink-0" aria-hidden="true" />
                    <span>{doc.title}</span>
                  </div>
                  <Badge variant="secondary" className="shrink-0 font-mono text-[10px]">
                    {doc.access_level}
                  </Badge>
                </div>
                <div className="text-muted-foreground flex items-center justify-between font-mono text-[10px] tabular-nums">
                  <span>{doc.doc_key}</span>
                  <span>
                    {doc.embedded_chunk_count}/{doc.chunk_count} chunks
                  </span>
                </div>
              </CardContent>
            </Card>
          ))}
        </TabsContent>
      </Tabs>
    </aside>
  );
}
