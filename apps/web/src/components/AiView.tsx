/**
 * What the AI said about a share the algorithm chose — MASTER_PLAN §20.
 *
 * Read from the evening's record. Nothing here asks it anything, so the same
 * words are here tomorrow and can be held against what happened.
 */

import { formatMoment, plural } from "../format";
import { useApi, type Loaded } from "../useApi";
import { Badge, type Tone } from "./ui";

export interface AiShare {
  instrument_id: string;
  symbol: string;
  view: "fine" | "careful" | "avoid";
  reason: string;
  source: string;
}

export interface AiCheck {
  enabled: boolean;
  note: {
    session: string;
    asked_at: string;
    summary: string;
    shares: AiShare[];
    searches: number;
    problem: string;
  } | null;
}

const VIEWS: Record<AiShare["view"], { word: string; tone: Tone }> = {
  fine: { word: "No objection", tone: "good" },
  careful: { word: "Careful", tone: "warn" },
  avoid: { word: "Avoid", tone: "bad" },
};

export function useAiCheck(): Loaded<AiCheck> {
  return useApi<AiCheck>("/paper/ai-check", 5 * 60_000);
}

/** Its view of one share, from a check made on the same close or not at all. */
export function viewOf(check: AiCheck | null, session: string, id: string): AiShare | undefined {
  if (check?.note?.session !== session) return undefined;
  return check.note.shares.find((share) => share.instrument_id === id);
}

export function AiBadge({ share }: { share: AiShare | undefined }) {
  if (!share) return <Badge>Not checked</Badge>;
  const view = VIEWS[share.view];
  return <Badge tone={view.tone}>{view.word}</Badge>;
}

/** The sentence over the views: what stood out, or why there are none. */
export function AiSummary({ check, session }: { check: AiCheck; session: string }) {
  const note = check.note;
  if (!check.enabled) return <p className="prose">The AI check is switched off.</p>;
  if (note?.session !== session)
    return (
      <p className="prose">
        The AI has not looked at these yet. The evening run asks it after the paper account trades.
      </p>
    );
  if (note.problem) return <p className="prose">No AI check for these shares: {note.problem}.</p>;
  return (
    <p className="prose">
      <strong>AI check.</strong> {note.summary}{" "}
      <small>
        Claude, {formatMoment(note.asked_at)}, after {plural(note.searches, "web search", "web searches")}
        . It can be wrong; follow the source before relying on one.
      </small>
    </p>
  );
}
