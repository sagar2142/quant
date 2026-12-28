/**
 * Prices as they move — MASTER_PLAN §12.7.
 *
 * The server keeps one copy fresh however many windows ask, so a screen just
 * names the shares it is showing. For looking at only: nothing here reaches an
 * order, a risk check or the algorithm, which decides on closing prices.
 */

import { formatClock, formatDay } from "./format";
import { useApi } from "./useApi";

export interface LivePrice {
  price: number;
  previous_close: number | null;
  change_pct: number | null;
  struck_at: string;
  age_seconds: number;
}

interface Live {
  phase: "open" | "pre_open" | "closed";
  source: string;
  every_seconds: number;
  prices: Record<string, LivePrice>;
  missing: string[];
  error: string;
}

export interface LivePrices {
  /** Empty until the first answer, and for a share the source does not have. */
  prices: Record<string, LivePrice>;
  /** True while the exchange is open and prices are arriving. */
  moving: boolean;
  /** What these prices are, in words. Empty before the first answer. */
  label: string;
  /** The same for a narrow panel. */
  brief: string;
}

const POLL = 3_000;

//: Older than this during a session and the price is no longer worth calling live.
const OLD = 90;

const NONE: Record<string, LivePrice> = {};

/** "8 s old" or "2 min old". Empty when there is nothing to date. */
function age(prices: LivePrice[]): string {
  if (prices.length === 0) return "";
  const seconds = Math.min(...prices.map((price) => price.age_seconds));
  return seconds > OLD ? `${Math.round(seconds / 60)} min old` : `${Math.round(seconds)} s old`;
}

/** In words, because "12:42" and "yesterday" are different kinds of news. */
function describe(live: Live, prices: LivePrice[]): string {
  if (prices.length === 0) {
    return live.error ? "Live prices could not be read" : "No live price";
  }
  const newest = prices.reduce((a, b) => (a.age_seconds < b.age_seconds ? a : b));
  if (live.phase !== "open") {
    return `Last trade ${formatDay(newest.struck_at)}, ${formatClock(newest.struck_at)}`;
  }
  if (live.error) return `Stopped updating at ${formatClock(newest.struck_at)}`;
  if (newest.age_seconds > OLD) return `${Math.round(newest.age_seconds / 60)} minutes behind`;
  return `Live, ${Math.round(newest.age_seconds)} seconds old`;
}

/** Follow these shares. Pass an empty list to follow none. */
export function useLivePrices(symbols: readonly string[]): LivePrices {
  // Sorted, so the same shares in another order are the same question.
  const wanted = [...new Set(symbols)].sort();
  const read = useApi<Live>(
    wanted.length > 0 ? `/live/prices?symbols=${encodeURIComponent(wanted.join(","))}` : null,
    POLL,
  );
  if (!read.data) {
    const label = read.error ? "Live prices could not be read" : "";
    return { prices: NONE, moving: false, label, brief: "" };
  }
  const prices = Object.values(read.data.prices);
  return {
    prices: read.data.prices,
    moving: read.data.phase === "open" && prices.length > 0,
    // The console's own connection counts too: prices that stopped arriving
    // here are as frozen as prices that stopped arriving there.
    label: describe(read.error ? { ...read.data, error: read.error } : read.data, prices),
    brief: age(prices),
  };
}
