/**
 * How far the algorithm has been tested — MASTER_PLAN §6, §20.
 *
 * Shown wherever its choices are, because an untested algorithm sounds exactly
 * as sure of itself as a tested one.
 */

import { Badge, type Tone } from "./ui";

export interface Evidence {
  state: "proven" | "unproven" | "unknown";
  detail: string;
}

const STATES: Record<Evidence["state"], { word: string; tone: Tone }> = {
  proven: { word: "Confirmed in testing", tone: "good" },
  unproven: { word: "Not proven", tone: "warn" },
  unknown: { word: "Proof not known", tone: "warn" },
};

export function Proof({ evidence }: { evidence: Evidence }) {
  const state = STATES[evidence.state];
  return (
    <div className="proof">
      <Badge tone={state.tone}>{state.word}</Badge>
      <p>
        {evidence.detail} Read this as what the algorithm does, and not as advice to buy or sell.
      </p>
    </div>
  );
}
