/**
 * The research workspace — MASTER_PLAN §12.6, §5.5.
 *
 * Three groups of tabs, in the order the work happens. First looking: one
 * security, all of them, and how they relate. Then testing: the questions
 * registered, the factor scores, the backtests. Then measuring: what a book
 * built from all that would really be exposed to.
 *
 * **The symbol is the shell's, not this screen's.** Picking a name in the
 * screener moves the whole console to it, so the chart, the analysis and the
 * ticket cannot disagree about which security is under discussion.
 */

import type { ResearchTab } from "../location";
import { Analytics } from "./Analytics";
import { Decision } from "./Decision";
import { Factors } from "./Factors";
import { Lab } from "./Lab";
import { Research } from "./Research";
import { RiskModel } from "./RiskModel";
import { Screener } from "./Screener";
import { Pairs } from "./Pairs";
import { Questions } from "./Questions";
import { Sectors } from "./Sectors";
import type { ContractTerms } from "./Ticket";
import { Tabs, type TabEntry } from "./ui";

export const RESEARCH_TABS: readonly TabEntry<ResearchTab>[] = [
  { id: "security", label: "Security", hint: "One name, taken apart" },
  { id: "decision", label: "Decision", hint: "Would the algorithm hold it, and which rule decided" },
  { id: "screener", label: "Screener", hint: "Which names, by what they have done" },
  { id: "crosssection", label: "Cross-section", hint: "Correlation, clusters and weights" },
  { id: "pairs", label: "Pairs", hint: "Which names keep a steady spread" },
  { id: "sectors", label: "Sectors", hint: "What the market is made of" },
  {
    id: "questions",
    label: "Questions",
    hint: "What was asked, what would settle it, and what happened",
    breakBefore: true,
  },
  { id: "factors", label: "Factors", hint: "Does a signal predict anything, after costs" },
  { id: "lab", label: "Lab", hint: "Run a backtest, or the twelve-check validation" },
  {
    id: "riskmodel",
    label: "Risk model",
    hint: "What a book is really exposed to",
    breakBefore: true,
  },
];

export interface ResearchDeskProps {
  tab: ResearchTab;
  onTab: (tab: ResearchTab) => void;
  symbol: string;
  venue: string;
  onSymbol: (symbol: string) => void;
  onTrade: (symbol: string) => void;
  onTradeContract: (symbol: string, terms: ContractTerms) => void;
}

export function ResearchDesk({
  tab,
  onTab,
  symbol,
  venue,
  onSymbol,
  onTrade,
  onTradeContract,
}: ResearchDeskProps) {
  return (
    <div className="deskspace">
      <Tabs label="Research views" tabs={RESEARCH_TABS} active={tab} onPick={onTab} />

      <div className="deskspace-body">
        {tab === "security" && (
          <Research
            symbol={symbol}
            venue={venue}
            onTrade={onTrade}
            onDecision={() => onTab("decision")}
            onTradeContract={onTradeContract}
          />
        )}
        {tab === "decision" && <Decision symbol={symbol} venue={venue} />}
        {tab === "screener" && (
          <Screener
            onPick={(picked) => {
              onSymbol(picked);
              onTab("security");
            }}
          />
        )}
        {tab === "crosssection" && (
          <Analytics key={symbol || "none"} initialSymbols={symbol} />
        )}
        {tab === "pairs" && <Pairs />}
        {tab === "sectors" && <Sectors />}
        {tab === "questions" && <Questions />}
        {tab === "factors" && <Factors />}
        {tab === "riskmodel" && <RiskModel />}
        {tab === "lab" && <Lab />}
      </div>
    </div>
  );
}
