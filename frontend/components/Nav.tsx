"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import Mark from "./Mark";
import { Sun, Moon } from "lucide-react";
import { useTheme } from "@/lib/theme";
import { health } from "@/lib/reports";

export default function Nav() {
  const path = usePathname();
  const { mode, toggle } = useTheme();
  const [status, setStatus] = useState("Checking API");
  useEffect(() => {
    let active = true;
    async function refresh() {
      try {
        const h = await health();
        if (active)
          setStatus(
            h.status === "ok" && h.ready
              ? "API ready"
              : h.status === "reports_only"
                ? path === "/predict"
                  ? "Classification offline"
                  : "Reports live"
                : h.status === "degraded_missing_weights"
                  ? "Weights missing"
                  : "API unavailable",
          );
      } catch {
        if (active) setStatus("API offline");
      }
    }
    refresh();
    const timer = setInterval(refresh, 60000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [path]);
  return (
    <header className="mast">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4">
        <Link
          href="/"
          className="flex items-center gap-2 text-xl font-semibold tracking-tight"
        >
          <Mark />
          AMPscan
        </Link>
        <nav className="order-last flex w-full justify-between gap-3 text-sm sm:order-none sm:w-auto sm:gap-7">
          {[
            ["/", "Overview"],
            ["/metrics", "Benchmarks"],
            ["/about", "Methods"],
            ["/studio", "Previews"],
          ].map(([href, label]) => (
            <Link
              key={href}
              href={href}
              aria-current={path === href ? "page" : undefined}
            >
              {label}
            </Link>
          ))}
        </nav>
        <div className="flex items-center gap-3">
          <span role="status" className="text-xs text-muted">
            <i
              className="dot"
              data-ready={status === "API ready" || status === "Reports live"}
            />
            {status}
          </span>
          <button
            onClick={toggle}
            aria-label={mode === "dark" ? "Use light theme" : "Use dark theme"}
            className="rounded-full border border-[var(--line)] p-2"
          >
            {mode === "dark" ? <Sun size={17} /> : <Moon size={17} />}
          </button>
        </div>
      </div>
    </header>
  );
}
