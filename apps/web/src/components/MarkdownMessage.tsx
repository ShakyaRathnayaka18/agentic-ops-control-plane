"use client";

import React from "react";

function renderInline(line: string, keyPrefix: string): React.ReactNode[] {
  // Tokenize **bold**, `code`, and [doc § section] citations cleanly
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\[\]]+§[^\[\]]+\])/g;
  const parts = line.split(pattern);

  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={key} className="font-semibold text-foreground">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={key}
          className="bg-muted text-foreground rounded px-1.5 py-0.5 font-mono text-[12px]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("[") && part.endsWith("]") && part.includes("§")) {
      return (
        <span
          key={key}
          className="border-border bg-secondary/70 text-muted-foreground mx-0.5 inline-flex items-center rounded border px-1.5 py-0.5 align-baseline font-mono text-[11px]"
        >
          {part.slice(1, -1)}
        </span>
      );
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

export function MarkdownMessage({ content }: { content: string }) {
  const lines = content.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];
  let listItems: { ordered: boolean; text: string }[] = [];

  const flushList = (key: string) => {
    if (listItems.length === 0) return;
    const isOrdered = listItems[0].ordered;
    const Tag = isOrdered ? "ol" : "ul";
    blocks.push(
      <Tag
        key={key}
        className={`my-2 space-y-1 pl-5 text-sm leading-relaxed ${
          isOrdered ? "list-decimal" : "list-disc"
        }`}
      >
        {listItems.map((item, i) => (
          <li key={`${key}-${i}`} className="text-foreground/90">
            {renderInline(item.text, `${key}-li-${i}`)}
          </li>
        ))}
      </Tag>
    );
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(`list-${idx}`);
      return;
    }

    const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
    const orderedMatch = line.match(/^\d+\.\s+(.*)$/);

    if (bulletMatch) {
      if (listItems.length > 0 && listItems[0].ordered) flushList(`list-${idx}`);
      listItems.push({ ordered: false, text: bulletMatch[1] });
      return;
    }
    if (orderedMatch) {
      if (listItems.length > 0 && !listItems[0].ordered) flushList(`list-${idx}`);
      listItems.push({ ordered: true, text: orderedMatch[1] });
      return;
    }

    flushList(`list-${idx}`);

    const headingMatch = line.match(/^#{1,3}\s+(.*)$/);
    if (headingMatch) {
      blocks.push(
        <h4 key={`h-${idx}`} className="mt-3 mb-1 text-sm font-semibold text-foreground">
          {renderInline(headingMatch[1], `h-${idx}`)}
        </h4>
      );
      return;
    }

    blocks.push(
      <p key={`p-${idx}`} className="my-1.5 text-sm leading-relaxed text-foreground/90">
        {renderInline(line, `p-${idx}`)}
      </p>
    );
  });

  flushList("list-end");

  return <div className="space-y-0.5">{blocks}</div>;
}
