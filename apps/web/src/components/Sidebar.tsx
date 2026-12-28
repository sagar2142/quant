/**
 * The way around the console, and the two facts that explain an empty screen —
 * MASTER_PLAN §12.6, §12.7.
 *
 * Labelled, because an icon on its own makes every screen a guess. The market
 * and the prices sit underneath, always in the same place: "nothing is moving"
 * at four on a Friday is a closed market, not a broken feed, and the answer has
 * to be on screen at the moment the question comes up.
 */

import type { ReactNode } from "react";
import { formatClock, formatDay, formatMoment } from "../format";
import type { Workspace } from "../location";
import type { Vitals } from "../vitals";
import { Icon, type IconName } from "./Icon";
import { Logo } from "./Logo";

export const WORKSPACES: { id: Workspace; label: string; icon: IconName; hint: string }[] = [
  { id: "today", label: "Today", icon: "today", hint: "Is everything all right, and what needs you" },
  { id: "markets", label: "Markets", icon: "market", hint: "Charts and your watchlist" },
  { id: "research", label: "Research", icon: "research", hint: "Study a security, test an idea" },
  { id: "paper", label: "Paper account", icon: "paper", hint: "The simulated portfolio" },
  { id: "live", label: "Live trading", icon: "live", hint: "Order ticket and the broker's book" },
  { id: "system", label: "System", icon: "system", hint: "Evening run, data, readiness and limits" },
  { id: "guide", label: "Guide", icon: "guide", hint: "How the research loop works" },
];

function market(vitals: Vitals): { tone: string; title: string; detail: string } {
  if (vitals.marketPhase === "open")
    return {
      tone: "good",
      title: "Market open",
      detail: `Closes ${formatClock(vitals.marketClosesAt)}`,
    };
  if (vitals.marketPhase === "pre_open")
    return {
      tone: "warn",
      title: "Market pre-open",
      detail: `Trading from ${formatClock(vitals.marketNextOpen)}`,
    };
  return {
    tone: "off",
    title: "Market closed",
    detail: vitals.marketNextOpen ? `Opens ${formatMoment(vitals.marketNextOpen)}` : "",
  };
}

function prices(vitals: Vitals): { tone: string; title: string; detail: string } {
  if (vitals.pricesThrough === null)
    return { tone: "bad", title: "No prices held", detail: "Run the data fetch" };
  if (vitals.pricesDue !== null && vitals.pricesThrough < vitals.pricesDue)
    return {
      tone: "warn",
      title: "Prices behind",
      detail: `To ${formatDay(vitals.pricesThrough)}, ${formatDay(vitals.pricesDue)} is out`,
    };
  return {
    tone: "good",
    title: "Prices up to date",
    detail: `To ${formatDay(vitals.pricesThrough)}`,
  };
}

function Fact({ tone, title, detail }: { tone: string; title: string; detail: string }) {
  return (
    <div className="side-fact" title={detail ? `${title}. ${detail}` : title}>
      <span className={`dot ${tone}`} aria-hidden="true" />
      <b>{title}</b>
      {detail && <small>{detail}</small>}
    </div>
  );
}

export interface SidebarProps {
  active: Workspace;
  onPick: (workspace: Workspace) => void;
  vitals: Vitals;
  /** How many things need fixing now, shown beside Today. */
  attention: { count: number; urgent: boolean };
  /** The account control. */
  children: ReactNode;
}

export function Sidebar({ active, onPick, vitals, attention, children }: SidebarProps) {
  return (
    <aside className="side">
      <div className="side-brand">
        <Logo size={22} />
        <span>Neutron</span>
      </div>

      <nav className="side-links" aria-label="Main">
        {WORKSPACES.map((item, index) => (
          <button
            key={item.id}
            type="button"
            className={active === item.id ? "side-link on" : "side-link"}
            aria-current={active === item.id ? "page" : undefined}
            onClick={() => onPick(item.id)}
            title={`${item.label}: ${item.hint} (press ${index + 1})`}
          >
            <Icon name={item.icon} />
            <span>{item.label}</span>
            {item.id === "today" && attention.count > 0 && (
              <span
                className={attention.urgent ? "side-count urgent" : "side-count"}
                aria-label={`${attention.count} to fix`}
              >
                {attention.count}
              </span>
            )}
          </button>
        ))}
      </nav>

      {vitals.known && (
        <div className="side-state">
          <Fact {...market(vitals)} />
          <Fact {...prices(vitals)} />
          {!vitals.marketHolidaysKnown && (
            <Fact tone="warn" title="Holidays unknown" detail="A holiday would show as a session" />
          )}
        </div>
      )}

      {children}
    </aside>
  );
}
