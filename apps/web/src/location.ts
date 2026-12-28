/**
 * Where you are, in the URL — MASTER_PLAN §12.9.
 *
 * A refresh, a bookmark and a pasted link all arrive the same way, so the
 * console rebuilds itself from the address instead of resetting to a default
 * nobody asked for.
 *
 * **The hash, not the path.** A hash route needs no server rewrite rule, which
 * matters because this is served by Vite in development and by a static bundle
 * in production, and neither should have to learn the console's routes.
 *
 * **The symbol and venue travel in the URL too**, which makes an address a
 * complete instruction: `#/research/security?symbol=TCS`.
 *
 * **Old addresses still work.** The screens were renamed, and a bookmark made
 * before that must not land somewhere arbitrary.
 */

export type Workspace =
  | "today"
  | "markets"
  | "research"
  | "paper"
  | "live"
  | "system"
  | "guide";
export type AccountView = "none" | "auth" | "settings";

/** The tabs of each workspace that has any, first one being the default. */
export const TABS = {
  research: [
    "security",
    "decision",
    "screener",
    "crosssection",
    "pairs",
    "sectors",
    "questions",
    "factors",
    "lab",
    "riskmodel",
  ],
  paper: ["overview", "orders", "holdings", "trades", "check", "tax"],
  live: ["desk", "journal"],
  system: ["evening", "data", "readiness", "limits"],
} as const;

export type ResearchTab = (typeof TABS.research)[number];
export type PaperTab = (typeof TABS.paper)[number];
export type LiveTab = (typeof TABS.live)[number];
export type SystemTab = (typeof TABS.system)[number];

export interface Location {
  workspace: Workspace;
  /** Which tab inside the workspace. Empty where it has none. */
  tab: string;
  symbol: string;
  venue: string;
  /** The account surface, when one is covering the console. */
  account: AccountView;
  /** Which settings section, when `account` is "settings". */
  section: string;
}

const WORKSPACES: Workspace[] = [
  "today",
  "markets",
  "research",
  "paper",
  "live",
  "system",
  "guide",
];

//: Addresses from before the screens were renamed.
const RENAMED: Record<string, string> = {
  market: "markets",
  trade: "live/desk",
  tutorial: "guide",
  "research/forward": "paper/check",
};

export const DEFAULT_LOCATION: Location = {
  workspace: "today",
  tab: "",
  symbol: "",
  venue: "NSE",
  account: "none",
  section: "profile",
};

/** The tab to open: the one asked for if the workspace has it, else its first. */
export function tabFor(workspace: Workspace, asked: string | undefined): string {
  const tabs: readonly string[] = workspace in TABS ? TABS[workspace as keyof typeof TABS] : [];
  if (asked && tabs.includes(asked)) return asked;
  return tabs[0] ?? "";
}

/** Parse `#/research/security?symbol=TCS&venue=NSE` into a location. */
export function readLocation(hash: string = window.location.hash): Location {
  const raw = hash.replace(/^#\/?/, "");
  if (!raw) return { ...DEFAULT_LOCATION };

  const [path = "", query = ""] = raw.split("?");
  const current = RENAMED[path] ?? path;
  const [head = "", second] = current.split("/").filter(Boolean);
  const params = new URLSearchParams(query);
  const venue = (params.get("venue") ?? "NSE").toUpperCase();
  const symbol = (params.get("symbol") ?? "").toUpperCase();
  const base = { ...DEFAULT_LOCATION, symbol, venue };

  // The account surfaces are routes of their own, so signing in or opening
  // settings survives a refresh rather than dropping you back on the console.
  if (head === "settings") return { ...base, account: "settings", section: second ?? "profile" };
  if (head === "signin") return { ...base, account: "auth" };

  // An address nobody recognises opens Today, with nothing carried over from
  // it. Keeping part of a bad address would make the same link read back
  // differently from how it was written.
  const workspace = WORKSPACES.includes(head as Workspace) ? (head as Workspace) : "today";
  return { ...base, workspace, tab: tabFor(workspace, second) };
}

/** Render a location back into a hash. */
export function writeLocation(location: Location): string {
  const params = new URLSearchParams();
  if (location.symbol) params.set("symbol", location.symbol);
  // Only when it is not the default, so an ordinary URL stays short enough to
  // read at a glance.
  if (location.venue && location.venue !== "NSE") params.set("venue", location.venue);
  const query = params.toString();

  let path: string;
  if (location.account === "settings") path = `settings/${location.section}`;
  else if (location.account === "auth") path = "signin";
  else path = location.tab ? `${location.workspace}/${location.tab}` : location.workspace;

  return `#/${path}${query ? `?${query}` : ""}`;
}
