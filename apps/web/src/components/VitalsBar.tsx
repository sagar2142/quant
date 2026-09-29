/**
 * The vitals bar — MASTER_PLAN §12.7.
 *
 * 40px, fixed, present on every screen, never scrolls. The operator must be
 * able to read the system's true state in under three seconds, at 2am, under
 * stress — and that is only possible if the answer is always in the same place.
 *
 * Staleness above the critical threshold **also fires a Telegram alert**. The
 * UI is never the only alarm, because you will not be looking at it (§12.7).
 *
 * The kill button is deliberately oversized (40px, `--control-danger`) and
 * requires a typed confirmation. Every other control on screen is 24-32px; this
 * one is meant to be unmissable and impossible to hit by accident.
 */

import { useEffect, useRef, useState } from "react";
import {
  directionGlyph,
  formatLevel,
  formatPercent,
  formatPnL,
  formatStaleness,
  signClass,
} from "../format";

export type FeedHealth = "ok" | "degraded" | "down";

/**
 * Every quantity is nullable, and the distinction is load-bearing: null means
 * "not measured" and renders as an em dash. These were previously fixed zeros,
 * so a book three days stale with a real drawdown displayed as live and flat.
 */
export interface Vitals {
  feeds: { name: string; health: FeedHealth }[];
  stalenessSeconds: number | null;
  //: Whether a broker account was read at all. Every money field below
  //: is null when it is false, and the badge says so.
  accountConnected: boolean;
  dayPnl: number | null;
  dayPnlPct: number | null;
  /** Negative, matching the rungs: -0.0015 is a 0.15% drawdown. */
  drawdown: number | null;
  /** Ladder rungs, shallowest first, e.g. [-0.05, -0.08, -0.10]. */
  ladderRungs: number[];
  riskUtilisation: number | null;
  killEngaged: boolean;
  /** Which broker the stored credentials are for, e.g. "groww". */
  broker: string;
  /**
   * Scheduled NSE session state. A stopped feed and a closed market look
   * identical on a bar that reports only staleness, and they call for
   * opposite responses -- one is a thing to fix, the other a thing to wait
   * for.
   */
  marketPhase: "open" | "pre_open" | "closed";
  /** ISO, set only while open. */
  marketClosesAt: string | null;
  /** ISO, set only while not open. */
  marketNextOpen: string | null;
  /**
   * False while no declared holiday list exists, which is the case today.
   * The chip says so: an exchange holiday reads as a scheduled session, and
   * a confident wrong answer is worse than a named gap.
   */
  marketHolidaysKnown: boolean;
}

/** "4h 12m", "12m", "45s" — the coarsest unit that still says something. */
function formatCountdown(iso: string | null): string {
  if (iso === null) return "";
  const seconds = (new Date(iso).getTime() - Date.now()) / 1000;
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m`;
  return `${Math.floor(seconds)}s`;
}

/** "Mon 09:15" in the viewer's own zone, since that is the clock they read. */
function formatWhen(iso: string | null): string {
  if (iso === null) return "";
  const when = new Date(iso);
  const day = when.toLocaleDateString(undefined, { weekday: "short" });
  const clock = when.toLocaleTimeString(undefined, {
    hour: "2-digit",
    minute: "2-digit",
  });
  const sameDay = when.toDateString() === new Date().toDateString();
  return sameDay ? clock : `${day} ${clock}`;
}

function marketLabel(vitals: Vitals): string {
  if (vitals.marketPhase === "open") {
    const left = formatCountdown(vitals.marketClosesAt);
    return left ? `OPEN · ${left} to close` : "OPEN";
  }
  if (vitals.marketPhase === "pre_open") {
    const left = formatCountdown(vitals.marketNextOpen);
    return left ? `PRE-OPEN · ${left}` : "PRE-OPEN";
  }
  const next = formatWhen(vitals.marketNextOpen);
  return next ? `CLOSED · opens ${next}` : "CLOSED";
}

/**
 * The paper loop runs once per session, so its staleness is judged in hours.
 * §12.7's 2s/10s thresholds describe a live tick feed; applied to a daily
 * batch they would paint the bar red permanently, which teaches the operator
 * to stop reading the colour.
 */
const CYCLE_WARN_SECONDS = 36 * 3600;
const CYCLE_CRITICAL_SECONDS = 96 * 3600;

function stalenessClass(seconds: number | null): string {
  // Unknown staleness is critical, not neutral: a cycle that has never run is
  // not a healthy one.
  if (seconds === null) return "text-critical";
  if (seconds > CYCLE_CRITICAL_SECONDS) return "text-critical";
  if (seconds > CYCLE_WARN_SECONDS) return "text-warn";
  return "text-secondary";
}

function healthClass(health: FeedHealth): string {
  return health === "ok"
    ? "text-profit"
    : health === "degraded"
      ? "text-warn"
      : "text-critical";
}

/**
 * Drawdown position on the pre-committed ladder (§8). Filled blocks show how
 * many rungs have engaged — the same information the risk engine acts on.
 */
function LadderMeter({
  drawdown,
  rungs,
}: {
  drawdown: number | null;
  rungs: number[];
}) {
  // An unmeasured drawdown engages nothing. Rungs are negative, and so is
  // `drawdown`, so this comparison reads "deeper than the rung".
  const engaged =
    drawdown === null ? 0 : rungs.filter((rung) => drawdown <= rung).length;
  return (
    <span
      className="ladder"
      title={`ladder: ${engaged}/${rungs.length} rungs engaged`}
    >
      {rungs.map((rung, index) => (
        <span
          key={rung}
          className={index < engaged ? "rung rung-on" : "rung rung-off"}
          aria-hidden="true"
        />
      ))}
    </span>
  );
}

function KillButton({
  engaged,
  onEngage,
}: {
  engaged: boolean;
  onEngage: (reason: string) => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const [typed, setTyped] = useState("");
  const box = useRef<HTMLSpanElement | null>(null);

  //: Clicking anywhere else puts the switch away.
  //:
  //: It used to stay armed until Escape or a confirm, so a stray click left a
  //: text field occupying the command bar with no obvious way out — the one
  //: control that must never be in the way was permanently in the way.
  //:
  //: The typed reason is deliberately kept. Dismissing is not cancelling: an
  //: operator halfway through writing why they are halting should not lose it
  //: to a misplaced click, and re-arming restores what they had.
  useEffect(() => {
    if (!confirming) return;
    const away = (event: MouseEvent) => {
      if (box.current && !box.current.contains(event.target as Node))
        setConfirming(false);
    };
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, [confirming]);

  if (engaged) {
    // No release button, deliberately. Engaging a halt is fail-safe; releasing
    // one is the last thing standing between a known-bad book and the market,
    // and it should cost more than a click from the screen that halted it. The
    // badge names the path out so the operator is not left guessing.
    return (
      <span
        className="kill-engaged"
        title="Release is manual: POST /kill/release, or `python -m apps.cli.paper --clear-halt`"
      >
        KILLED
      </span>
    );
  }

  if (!confirming) {
    return (
      <button
        type="button"
        className="kill"
        onClick={() => setConfirming(true)}
        aria-label="Engage kill switch"
      >
        KILL
      </button>
    );
  }

  // Typed confirmation, never a bare button (§12.8). The reason is mandatory
  // because an unattributed halt cannot be reviewed afterwards.
  return (
    <span className="kill-confirm" ref={box}>
      <input
        autoFocus
        value={typed}
        onChange={(event) => setTyped(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            setConfirming(false);
            setTyped("");
          }
        }}
        placeholder="type KILL + reason"
        aria-label="Confirm kill switch"
      />
      <button
        type="button"
        className="kill"
        disabled={!typed.startsWith("KILL ") || typed.length < 8}
        onClick={() => {
          onEngage(typed.slice(5).trim());
          setConfirming(false);
          setTyped("");
        }}
      >
        CONFIRM
      </button>
    </span>
  );
}

export function VitalsBar({
  vitals,
  environment,
  onKill,
}: {
  vitals: Vitals;
  environment: "dev" | "paper" | "live";
  onKill: (reason: string) => void;
}) {
  return (
    <header className="vitals" role="banner">
      <span className="feeds">
        {vitals.feeds.map((feed) => (
          <span key={feed.name} className="feed">
            <span
              className={`dot ${healthClass(feed.health)}`}
              aria-hidden="true"
            >
              ●
            </span>
            <span className="feed-name">{feed.name}</span>
          </span>
        ))}
      </span>

      <span className={`stale ${stalenessClass(vitals.stalenessSeconds)}`}>
        stale {formatStaleness(vitals.stalenessSeconds)}
      </span>

      <span className="divider" aria-hidden="true" />

      {/* Is there a broker to ask. Separate from the plane badge on purpose:
          "a socket is open" and "orders reach an exchange" are different
          facts, and the badge beside this one is the only thing that should
          ever say LIVE. */}
      <span
        className={`broker ${vitals.accountConnected ? "text-profit" : "text-secondary"}`}
        title={
          vitals.accountConnected
            ? `${vitals.broker} credentials resolve; account reads are live.`
            : "No broker connected. Store an API key in Account settings."
        }
      >
        <span className="dot" aria-hidden="true">
          {vitals.accountConnected ? "●" : "○"}
        </span>
        {/* Keyed on the connection, not on `broker` -- that is configuration
            and reads "groww" on an install that has never stored a key, so
            naming it here would have said GROWW at an account with no
            credentials at all.

            The wording is in its own span so a narrow bar can drop it and
            keep the dot, which carries the same state in less room. */}
        <span className="label">
          {vitals.accountConnected ? (vitals.broker || "broker").toUpperCase() : "NO BROKER"}
        </span>
      </span>

      {/* Whether the exchange is open. Without it, "nothing is moving" reads
          as a broken feed at 16:00 on a Friday. */}
      <span
        className={`market ${
          vitals.marketPhase === "open"
            ? "text-profit"
            : vitals.marketPhase === "pre_open"
              ? "text-warn"
              : "text-secondary"
        }`}
        title={
          "Scheduled NSE session, 09:15-15:30 IST (pre-open from 09:00)." +
          (vitals.marketHolidaysKnown
            ? ""
            : " No exchange holiday list is configured, so a holiday shows as a scheduled session.")
        }
      >
        <span className="dot" aria-hidden="true">
          {vitals.marketPhase === "open" ? "●" : "○"}
        </span>
        <span className="label">
          {marketLabel(vitals)}
          {vitals.marketHolidaysKnown ? "" : "*"}
        </span>
      </span>

      <span className="divider" aria-hidden="true" />

      {/* Which book this money belongs to, attached to the money itself.
          The bar showed a P&L, a drawdown and a risk level with nothing
          anywhere saying they were simulated, and the first question anyone
          asks on seeing a number in rupees is whether it is theirs. The badge
          is not decoration: `dev` and `paper` are ledgers nobody funded, and
          the difference between them and `live` is the whole of §21. */}
      <span
        className={
          vitals.accountConnected
            ? `plane plane-${environment}`
            : "plane plane-none"
        }
        title={
          !vitals.accountConnected
            ? "No broker connected, so there is no account to report. The figures beside this are unmeasured, not zero."
            : environment === "live"
              ? "Real orders, real money."
              : "Orders are simulated. Nothing reaches an exchange."
        }
      >
        {!vitals.accountConnected
          ? "NO ACCOUNT"
          : environment === "live"
            ? "LIVE"
            : environment.toUpperCase()}
      </span>

      {/* Sign and glyph both present, so direction survives a colourblind
          palette and a monochrome print (§12.2). */}
      <span className={`pnl num ${signClass(vitals.dayPnl)}`}>
        P&amp;L {formatPnL(vitals.dayPnl)} {directionGlyph(vitals.dayPnl)}
        <span className="pnl-pct">{formatPercent(vitals.dayPnlPct)}</span>
      </span>

      <span className="divider" aria-hidden="true" />

      <span className={`drawdown num ${signClass(vitals.drawdown)}`}>
        DD {formatPercent(vitals.drawdown)}
      </span>
      <LadderMeter drawdown={vitals.drawdown} rungs={vitals.ladderRungs} />

      <span className="divider" aria-hidden="true" />

      <span className="risk num">
        risk {formatLevel(vitals.riskUtilisation)}
      </span>

      <span className="spacer" />
      <KillButton engaged={vitals.killEngaged} onEngage={onKill} />
    </header>
  );
}
