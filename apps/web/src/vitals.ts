/**
 * The system's live state: which mode it is in, whether trading is stopped,
 * whether the market is open and how fresh the prices are — MASTER_PLAN §12.7.
 *
 * The console is a client. It polls, holds no trading state, and closing it
 * must never affect trading.
 */

import { useCallback, useEffect, useState } from "react";
import { failure, UNREACHABLE } from "./useApi";

/** Quick enough that a halt shows at once, slow enough to be free. */
const POLL_MS = 3000;

export type MarketPhase = "open" | "pre_open" | "closed";
export type Environment = "dev" | "paper" | "live";

/**
 * Every figure is nullable, and the difference matters: null means "not
 * measured" and shows as an em dash. A null turned into a zero reads as a flat
 * day on a healthy book, about an account nobody has read.
 */
export interface Vitals {
  /** False until the first answer, and whenever the last request failed. */
  online: boolean;
  /** True once anything has been read at all. */
  known: boolean;
  environment: Environment;
  killEngaged: boolean;
  killReason: string;
  /** False when a restart of the server would undo the stop. */
  killSaved: boolean;

  /** Whether a broker account was read. Every money field is null if not. */
  accountConnected: boolean;
  broker: string;
  dayPnl: number | null;
  dayPnlPct: number | null;
  /** Negative, matching the rungs: -0.0015 is a 0.15% drawdown. */
  drawdown: number | null;
  /** Ladder rungs, shallowest first, e.g. [-0.05, -0.08, -0.10]. */
  ladderRungs: number[];
  riskUtilisation: number | null;

  marketPhase: MarketPhase;
  marketClosesAt: string | null;
  marketNextOpen: string | null;
  /** False when no holiday list is held, so a holiday would look like a session. */
  marketHolidaysKnown: boolean;

  /** Last session held on disk, and the last one that should be there. */
  pricesThrough: string | null;
  pricesDue: string | null;
}

const UNKNOWN: Vitals = {
  online: true,
  known: false,
  environment: "dev",
  killEngaged: false,
  killReason: "",
  killSaved: true,
  accountConnected: false,
  broker: "",
  dayPnl: null,
  dayPnlPct: null,
  drawdown: null,
  ladderRungs: [],
  riskUtilisation: null,
  marketPhase: "closed",
  marketClosesAt: null,
  marketNextOpen: null,
  marketHolidaysKnown: false,
  pricesThrough: null,
  pricesDue: null,
};

/**
 * A JSON number, or null when the API could not measure it.
 *
 * `Number(null)` is 0, so converting these with `Number` would turn "not
 * measured" into "measured, and it is zero".
 */
function nullable(value: unknown): number | null {
  if (value === null || value === undefined) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function phase(value: unknown): MarketPhase {
  // An unknown value falls to the quiet one rather than reading as open.
  return value === "open" || value === "pre_open" ? value : "closed";
}

function fromApi(
  vitals: Record<string, unknown>,
  health: Record<string, unknown> | null,
  previous: Vitals,
): Vitals {
  const environment = health?.environment;
  return {
    online: true,
    known: true,
    // Unknown stays as it was. The badge tells the operator whose money this
    // is, so it must never assert a mode it has not read.
    environment:
      environment === "live" || environment === "paper" || environment === "dev"
        ? environment
        : previous.environment,
    killEngaged: Boolean(vitals.kill_engaged),
    killReason: String(vitals.kill_reason ?? ""),
    killSaved: vitals.kill_saved !== false,
    accountConnected: Boolean(vitals.account_connected),
    broker: String(vitals.broker ?? ""),
    dayPnl: nullable(vitals.day_pnl),
    dayPnlPct: nullable(vitals.day_pnl_pct),
    drawdown: nullable(vitals.drawdown),
    ladderRungs: Array.isArray(vitals.ladder_rungs) ? vitals.ladder_rungs.map(Number) : [],
    riskUtilisation: nullable(vitals.risk_utilisation),
    marketPhase: phase(vitals.market_phase),
    marketClosesAt: (vitals.market_closes_at as string | null) ?? null,
    marketNextOpen: (vitals.market_next_open as string | null) ?? null,
    marketHolidaysKnown: Boolean(vitals.market_holidays_known),
    pricesThrough: (vitals.prices_through as string | null) ?? null,
    pricesDue: (vitals.prices_due as string | null) ?? null,
  };
}

export interface VitalsState {
  vitals: Vitals;
  /** Stop trading. Resolves to "" when it worked, or to why it did not. */
  stop: (reason: string) => Promise<string>;
}

export function useVitals(): VitalsState {
  const [vitals, setVitals] = useState<Vitals>(UNKNOWN);

  const poll = useCallback(async () => {
    try {
      const [vitalsAnswer, healthAnswer] = await Promise.all([
        fetch("/api/vitals"),
        fetch("/api/health"),
      ]);
      if (!vitalsAnswer.ok) throw new Error(String(vitalsAnswer.status));
      const read = (await vitalsAnswer.json()) as Record<string, unknown>;
      const health = healthAnswer.ok
        ? ((await healthAnswer.json()) as Record<string, unknown>)
        : null;
      setVitals((previous) => fromApi(read, health, previous));
    } catch {
      // The last figures stay, labelled as old. The operator must be able to
      // tell "nothing is happening" from "I cannot see".
      setVitals((previous) => ({ ...previous, online: false }));
    }
  }, []);

  useEffect(() => {
    void poll();
    const timer = window.setInterval(() => void poll(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [poll]);

  const stop = useCallback(
    async (reason: string): Promise<string> => {
      try {
        const response = await fetch("/api/kill", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reason, operator: "console" }),
        });
        if (!response.ok) return await failure(response);
        // Whether it was also saved comes back with the vitals, and is shown
        // in the banner. This dialog closes the moment trading is stopped, and
        // a warning inside it would close with it.
        void poll();
        return "";
      } catch {
        return UNREACHABLE;
      }
    },
    [poll],
  );

  return { vitals, stop };
}
