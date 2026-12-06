"use client";

import {
  Building2,
  Database,
  Lock,
  Moon,
  Play,
  Shield,
  ShieldAlert,
  Sun,
  Terminal,
} from "lucide-react";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { DEMO_SCENARIOS, PERSONAS } from "@/lib/personas";
import type { ContextInfo, HealthStatus, Persona } from "@/lib/types";

interface AppSidebarProps {
  persona: Persona;
  onSelectPersona: (persona: Persona) => void;
  contextInfo: ContextInfo | null;
  health: HealthStatus | null;
  pendingCount: number;
  isStreaming: boolean;
  isDark: boolean;
  onToggleTheme: () => void;
  onRunScenario: (prompt: string) => void;
  onOpenApprovals: () => void;
}

function initials(name: string): string {
  return name
    .split(" ")
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
}

export function AppSidebar({
  persona,
  onSelectPersona,
  contextInfo,
  health,
  pendingCount,
  isStreaming,
  isDark,
  onToggleTheme,
  onRunScenario,
  onOpenApprovals,
}: AppSidebarProps) {
  const scenarios = DEMO_SCENARIOS.filter((s) => s.tenants.includes(persona.tenantSlug));
  const allowedLevels = contextInfo?.allowed_access_levels ?? [];
  const isHealthy = health?.status === "ok";

  return (
    <aside className="bg-card flex h-full w-full flex-col border-r border-border lg:w-[280px] lg:shrink-0">
      {/* Brand Header + Theme Toggle */}
      <div className="flex h-14 items-center justify-between gap-2 px-4">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="bg-primary text-primary-foreground flex size-8 shrink-0 items-center justify-center rounded-lg shadow-xs">
            <Shield className="size-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold tracking-tight">Agentic Ops</div>
            <div className="text-muted-foreground truncate text-[11px]">MCP Control Plane</div>
          </div>
        </div>

        <Button
          variant="ghost"
          size="icon"
          onClick={onToggleTheme}
          aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
          className="size-8"
        >
          {isDark ? (
            <Sun className="size-4" aria-hidden="true" />
          ) : (
            <Moon className="size-4" aria-hidden="true" />
          )}
        </Button>
      </div>

      <Separator />

      {/* Operator / Persona Selector */}
      <div className="space-y-3 p-4">
        <div className="flex items-center justify-between">
          <span className="text-muted-foreground text-[11px] font-semibold uppercase tracking-wider">
            Active Operator
          </span>
          <Badge variant="outline" className="font-mono text-[10px]">
            {persona.tenantSlug}
          </Badge>
        </div>

        <Select
          value={persona.id}
          onValueChange={(id) => {
            const next = PERSONAS.find((p) => p.id === id);
            if (next) onSelectPersona(next);
          }}
        >
          <SelectTrigger className="h-auto bg-card py-2">
            <SelectValue>
              <div className="flex items-center gap-2.5 text-left">
                <Avatar className="size-7">
                  <AvatarFallback className="bg-primary/10 text-primary text-[11px] font-semibold">
                    {initials(persona.name)}
                  </AvatarFallback>
                </Avatar>
                <div className="min-w-0">
                  <div className="truncate text-xs font-semibold leading-tight">{persona.name}</div>
                  <div className="text-muted-foreground truncate text-[11px] leading-tight">
                    {persona.shortRole}
                  </div>
                </div>
              </div>
            </SelectValue>
          </SelectTrigger>
          <SelectContent>
            {PERSONAS.map((p) => (
              <SelectItem key={p.id} value={p.id}>
                <div className="flex flex-col">
                  <span className="text-xs font-medium">
                    {p.name} — {p.shortRole}
                  </span>
                  <span className="text-muted-foreground font-mono text-[10px]">
                    {p.tenantSlug} • Cap: {p.approvalCapLabel}
                  </span>
                </div>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>

        {/* RBAC Scope Summary Card */}
        <Card className="bg-background shadow-none">
          <CardContent className="space-y-2.5 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-muted-foreground inline-flex items-center gap-1.5">
                <Building2 className="size-3.5" aria-hidden="true" /> Approval Cap
              </span>
              <span className="font-mono text-[11px] font-semibold tabular-nums">
                {persona.approvalCapLabel}
              </span>
            </div>
            <Separator />
            <div className="space-y-1.5">
              <div className="text-muted-foreground inline-flex items-center gap-1 text-[11px]">
                <Lock className="size-3" aria-hidden="true" /> SQL Pre-Filter Scope
              </div>
              <div className="flex flex-wrap gap-1">
                {allowedLevels.length > 0 ? (
                  allowedLevels.map((lvl) => (
                    <Badge key={lvl} variant="secondary" className="font-mono text-[10px]">
                      {lvl}
                    </Badge>
                  ))
                ) : (
                  <span className="text-muted-foreground font-mono text-[10px]">Loading…</span>
                )}
              </div>
            </div>
          </CardContent>
        </Card>

        {pendingCount > 0 && (
          <Button
            variant="outline"
            size="sm"
            onClick={onOpenApprovals}
            className="w-full justify-between border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100 dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-200 dark:hover:bg-amber-500/25"
          >
            <span className="inline-flex items-center gap-1.5 font-medium">
              <ShieldAlert className="size-3.5 text-amber-600 dark:text-amber-400" aria-hidden="true" />
              Pending HITL Approvals
            </span>
            <Badge variant="warning" className="font-mono text-[10px] tabular-nums">
              {pendingCount}
            </Badge>
          </Button>
        )}
      </div>

      <Separator />

      {/* Demo Scenarios */}
      <div className="flex-1 overflow-y-auto p-4">
        <div className="text-muted-foreground mb-2 text-[11px] font-semibold uppercase tracking-wider">
          Quick Scenarios
        </div>
        <div className="space-y-1">
          {scenarios.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={isStreaming}
              onClick={() => onRunScenario(s.prompt)}
              className="hover:bg-accent group flex w-full flex-col gap-0.5 rounded-lg border border-transparent px-2.5 py-2 text-left transition-colors duration-150 hover:border-border disabled:opacity-50"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate text-xs font-medium text-foreground">{s.label}</span>
                <Play
                  className="text-primary size-3 shrink-0 opacity-0 transition-opacity duration-150 group-hover:opacity-100"
                  aria-hidden="true"
                />
              </div>
              <span className="text-muted-foreground font-mono text-[10px]">{s.tag}</span>
            </button>
          ))}
        </div>
      </div>

      <Separator />

      {/* Stack Health Footer */}
      <div className="p-3.5">
        <div className="bg-background flex items-center justify-between rounded-lg border border-border px-3 py-2 text-[11px]">
          <div className="flex items-center gap-2">
            <span
              className={`size-2 rounded-full ${isHealthy ? "bg-emerald-500" : "bg-amber-500"}`}
              aria-hidden="true"
            />
            <span className="font-medium text-foreground">
              {isHealthy ? "Stack Online" : "Connecting…"}
            </span>
          </div>
          <div className="text-muted-foreground flex items-center gap-2 font-mono text-[10px]">
            <span className="inline-flex items-center gap-1" title="PostgreSQL + pgvector">
              <Database className="size-3" aria-hidden="true" /> pgv
            </span>
            <span className="inline-flex items-center gap-1" title="MCP Server">
              <Terminal className="size-3" aria-hidden="true" /> mcp
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}
