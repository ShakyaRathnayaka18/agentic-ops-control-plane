import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
});

export const metadata: Metadata = {
  title: "Agentic Ops & MCP Control Plane",
  description:
    "Permission-aware Hybrid RAG, MCP Tool Boundary, LangGraph HITL Console & Live Trace Inspector",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable}`} suppressHydrationWarning>
      <body className="antialiased selection:bg-blue-600/20 selection:text-blue-700 dark:selection:text-blue-200">
        {children}
      </body>
    </html>
  );
}
