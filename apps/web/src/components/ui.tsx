/**
 * The pieces the reading pages share: a page, a card, a tab strip, a figure, a
 * badge — MASTER_PLAN §12.4.
 *
 * Small on purpose. Each holds one decision that several screens would
 * otherwise make differently: a card's heading level, how a failed read looks,
 * which word goes with which colour.
 */

import type { ReactNode } from "react";
import { Icon } from "./Icon";
import type { Loaded } from "../useApi";

/** A page that scrolls, at a width text stays readable at. */
export function Page({ children }: { children: ReactNode }) {
  return (
    <div className="page">
      <div className="page-inner">{children}</div>
    </div>
  );
}

export function Card({
  title,
  aside,
  children,
}: {
  title: string;
  /** Beside the title: a date, a count, a control. */
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="card">
      <header className="card-head">
        <h2>{title}</h2>
        {aside !== undefined && <div className="aside">{aside}</div>}
      </header>
      {children}
    </section>
  );
}

export type Tone = "good" | "warn" | "bad" | "plain";

/** A state as a word. The colour repeats what the word already says. */
export function Badge({ tone = "plain", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function Figure({
  label,
  value,
  note,
  tone = "",
}: {
  label: string;
  value: ReactNode;
  note?: ReactNode;
  /** A text class such as `text-loss`, from `signClass`. */
  tone?: string;
}) {
  return (
    <div className="stat">
      <dt>{label}</dt>
      <dd className={tone}>{value}</dd>
      {note !== undefined && <small>{note}</small>}
    </div>
  );
}

export interface TabEntry<T extends string> {
  id: T;
  label: string;
  hint?: string;
  /** Starts a new group: a thin rule is drawn before it. */
  breakBefore?: boolean;
}

export function Tabs<T extends string>({
  label,
  tabs,
  active,
  onPick,
  end,
}: {
  label: string;
  tabs: readonly TabEntry<T>[];
  active: string;
  onPick: (tab: T) => void;
  /** At the far end of the strip, such as a book switch. */
  end?: ReactNode;
}) {
  return (
    <nav className="tabstrip" aria-label={label}>
      {tabs.map((tab) => (
        <span key={tab.id} style={{ display: "contents" }}>
          {tab.breakBefore && <span className="tab-break" aria-hidden="true" />}
          <button
            type="button"
            className={active === tab.id ? "tab on" : "tab"}
            aria-current={active === tab.id ? "page" : undefined}
            onClick={() => onPick(tab.id)}
            title={tab.hint}
          >
            {tab.label}
          </button>
        </span>
      ))}
      {end !== undefined && <div className="tabstrip-end">{end}</div>}
    </nav>
  );
}

/** Progress towards a count, with the count said in words underneath. */
export function Meter({ value, of, children }: { value: number; of: number; children: ReactNode }) {
  const share = of > 0 ? Math.min(1, Math.max(0, value / of)) : 0;
  return (
    <div className="meter">
      <div
        className="meter-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={of}
        aria-valuenow={Math.min(value, of)}
      >
        <div className="meter-fill" style={{ width: `${share * 100}%` }} />
      </div>
      <p>{children}</p>
    </div>
  );
}

/**
 * What a panel shows while it has nothing to show: still reading, or failed.
 *
 * Renders nothing once there is data and no error. A read that failed after an
 * earlier one worked keeps the old figures and says that they are old.
 */
export function ReadState({ read, what }: { read: Loaded<unknown>; what: string }) {
  if (read.error) {
    return (
      <div className="empty" role="status">
        <p>
          {read.data === null
            ? `Could not read ${what}. `
            : `Could not refresh ${what}; the figures below are from the last read. `}
          {read.error}
        </p>
        <p style={{ marginTop: "var(--space-2)" }}>
          <button type="button" className="ghost small" onClick={read.reload}>
            <Icon name="refresh" /> Try again
          </button>
        </p>
      </div>
    );
  }
  if (read.data === null) return <p className="empty">Reading {what}…</p>;
  return null;
}
