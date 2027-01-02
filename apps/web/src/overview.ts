/** What `/overview` answers, and where its links lead. */

export interface Notice {
  /** urgent: act now. fix: something is wrong. look: the market did something
   *  worth knowing. decide: only the owner can. */
  level: "urgent" | "fix" | "look" | "decide";
  title: string;
  detail: string;
  /** A route without its leading hash, such as "system/evening". */
  link: string;
}

export interface Overview {
  as_of: string;
  notices: Notice[];
  services: { name: string; up: boolean; detail: string }[];
}

/** The paper books, from `/paper/books`. */
export interface PaperBook {
  book: string;
  strategy: string;
  equity: number | null;
  last_change: number | null;
  last_change_pct: number | null;
  growth: number | null;
  fees_paid: number | null;
  cycles: number;
  first_session: string | null;
  last_session: string | null;
  halted: boolean;
  halt_reason: string;
  /** Over the sessions both books traded. Null until there are two. */
  shared: { growth: number; worst_fall: number; fees: number } | null;
  /** How far under its best it closed, as a fraction. */
  below_best: number | null;
  /** So far under that the risk checks refuse every order it makes. */
  refused: boolean;
  /** Beside the average of the shares it chose from. Only the earnings book
   *  is judged this way. */
  against_list: { since: string; account: number; average: number } | null;
}

export interface PaperBooks {
  books: PaperBook[];
  shared_sessions: number;
  shared_from: string | null;
  shared_to: string | null;
  sessions_to_conclude: number;
}

/** One evening run, from `/system/evening`. */
export interface EveningRun {
  started: string;
  ended: string;
  kind: string;
  outcome: string;
  problem: string;
  warnings: string[];
  steps: { name: string; outcome: string }[];
}

export interface Evening {
  late: string[];
  due: string | null;
  prices_through: string | null;
  paper_through: string | null;
  runs: EveningRun[];
}

export interface Schedule {
  installed: boolean | null;
  next_run: string | null;
}

/** Equity at the close of one completed cycle. Amounts arrive as text. */
export interface CycleRow {
  session?: string;
  equity?: string;
}

/** Points for a chart. A row that does not parse is dropped, never drawn as 0. */
export function equityPoints(rows: CycleRow[] | null): { session: string; value: number }[] {
  return (rows ?? [])
    .map((row) => ({ session: String(row.session ?? "").slice(0, 10), value: Number(row.equity) }))
    .filter((point) => point.session !== "" && Number.isFinite(point.value));
}

//: How a book is named on screen.
export const BOOK_NAMES: Record<string, string> = {
  main: "Daily book",
  monthly: "Monthly book",
  ai: "AI-checked book",
  earnings: "Earnings book",
};

export function bookName(book: string): string {
  return BOOK_NAMES[book] ?? book;
}
