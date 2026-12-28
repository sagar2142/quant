/**
 * The guide — MASTER_PLAN §12.6.
 *
 * **What a new operator is missing is not button locations, it is the order of
 * operations.** This system is built to reject ideas, and someone who starts
 * at the backtester will read a rising line as a discovery rather than as the
 * first of twelve questions. So this teaches the loop, cheapest stage first,
 * and says at each step what a failure there means.
 *
 * `python -m apps.cli.tutorial` prints the same loop. Keep the two in step.
 *
 * **The list of screens is built from the tabs themselves.** It used to be
 * typed out here, and went on naming screens and keys that no longer existed.
 */

import { useState } from "react";
import { PAPER_TABS } from "./PaperAccount";
import { RESEARCH_TABS } from "./ResearchDesk";
import { WORKSPACES } from "./Sidebar";
import { SYSTEM_TABS } from "./SystemDesk";
import { LIVE_TABS } from "./TradeDesk";
import { Card, Page, Tabs, type TabEntry } from "./ui";

interface Step {
  title: string;
  cost: string;
  what: string;
  command: string;
  /** The same thing in the console, where it has a screen. */
  screen?: { name: string; link: string };
  failure: string;
}

const STEPS: Step[] = [
  {
    title: "Get data",
    cost: "about 40 minutes the first time, seconds a day after",
    what:
      "NSE publishes every security that traded, every session. A stock that was later " +
      "delisted stays in the files up to its last day, so the archive includes the " +
      "companies that failed.",
    command: "python -m apps.cli.ingest_nse --start 2019-01-01",
    screen: { name: "System, Data", link: "#/system/data" },
    failure: "Interrupted? Run it again. Sessions already stored are skipped.",
  },
  {
    title: "Check the data",
    cost: "seconds",
    what:
      "Gaps, stale prices, impossible bars, unexplained jumps. Run it after every download, " +
      "before trusting any number computed from it.",
    command: "python -m apps.cli.quality",
    failure:
      "Bad data does not raise an error later. It produces a believable result, which is worse.",
  },
  {
    title: "Score a signal",
    cost: "minutes for the whole library",
    what:
      "Does this idea predict anything at all? It is scored at four horizons, sorted into " +
      "five groups, and charged for its own turnover at the 0.33% a round trip costs on NSE.",
    command: "python -m apps.cli.factor --all",
    screen: { name: "Research, Factors", link: "#/research/factors" },
    failure: "Dying on costs is the normal outcome. Stop here and lose minutes, not an afternoon.",
  },
  {
    title: "Check for duplicates",
    cost: "seconds",
    what:
      "Two signals that measure the same thing count one effect twice and call it " +
      "diversification. The library holds far fewer separate ideas than it has signals.",
    command: "python -m apps.cli.factor --overlap",
    screen: { name: "Research, Risk model", link: "#/research/riskmodel" },
    failure: "Overlap is not fatal. It says which signal to drop before combining.",
  },
  {
    title: "Combine what survived",
    cost: "seconds",
    what:
      "Put the signals on one scale, remove the overlap, weight each by how well it " +
      "predicted. Pair a survivor with a different effect, not with a second version of itself.",
    command: "python -m apps.cli.factor --combine residual_momentum,reversal_5d",
    failure:
      "The weights are fitted on the same data they are scored on. This is a candidate, not evidence.",
  },
  {
    title: "Backtest it",
    cost: "minutes",
    what:
      "Now ask what it earns with real Indian costs: transaction tax on both sides, " +
      "depository charges, market impact. A decision made on one session fills on the next.",
    command: "python -m apps.cli.backtest --strategy momentum --top 30",
    screen: { name: "Research, Lab", link: "#/research/lab" },
    failure:
      "A signal that predicts well routinely loses money. The gap between the two is mostly costs.",
  },
  {
    title: "Run the twelve checks",
    cost: "about 48 backtests",
    what:
      "The question is written down first, with what would settle it. Then the result is " +
      "judged against every test ever run, on held-out periods, with stocks removed, and " +
      "against random entries. All twelve must pass.",
    command: "python -m apps.cli.validate --top 30",
    screen: { name: "Research, Questions", link: "#/research/questions" },
    failure:
      "Expect rejection. A strategy that passes everything first time is usually broken somewhere.",
  },
  {
    title: "Simulate it forward",
    cost: "six weeks or more",
    what:
      "One cycle a session against real closing prices, with simulated fills and no money. " +
      "It measures the gap between what the backtest promised and what the market did.",
    command: "python -m apps.cli.paper --top 30",
    screen: { name: "Paper account, Next orders", link: "#/paper/orders" },
    failure:
      "If the book and the record disagree it halts, and stays halted through restarts until " +
      "you clear it with --clear-halt.",
  },
  {
    title: "Only then, consider capital",
    cost: "your judgement",
    what:
      "Legal and tax position settled, the stop tested this month, loss limits written down " +
      "while calm, and an amount small enough that losing all of it changes nothing.",
    command: "python -m apps.cli.readiness",
    screen: { name: "System, Readiness", link: "#/system/readiness" },
    failure:
      "Several separate locks stand between this software and a real order. System, Limits " +
      "shows the state of each.",
  },
];

const PRINCIPLES = [
  {
    title: "It exists to reject ideas",
    body:
      "Its own momentum strategy fails the twelve checks. A set of checks that passes " +
      "everything is not checking anything.",
  },
  {
    title: "Cheapest question first",
    body:
      "Minutes, then dozens of backtests, then six weeks. Most ideas should die at the first " +
      "stage. In the wrong order, one bad idea takes a month.",
  },
  {
    title: "Wrong numbers look right",
    body:
      "One missed share split turned a three-year return of +1.2% into −49.4%. Nothing " +
      "raised an error. That is why the data checks come before everything else.",
  },
  {
    title: "Not measured is not zero",
    body:
      "Where a number has not been measured you see a dash. A book nobody has checked is not " +
      "a clean one, and prices that were never read are not a flat day.",
  },
  {
    title: "Money is counted exactly",
    body:
      "Anything a broker could disagree with you about is held to the paisa. Estimates and " +
      "statistics are kept apart from it.",
  },
];

type GuideTab = "loop" | "principles" | "screens";

const TABS: readonly TabEntry<GuideTab>[] = [
  { id: "loop", label: "The loop", hint: "Nine stages, from data to money" },
  { id: "principles", label: "Why it works this way", hint: "The ideas behind the design" },
  { id: "screens", label: "Screens", hint: "What each one answers" },
];

const VIEWS: Record<string, readonly TabEntry<string>[]> = {
  research: RESEARCH_TABS,
  paper: PAPER_TABS,
  live: LIVE_TABS,
  system: SYSTEM_TABS,
};

function StepCard({ step, number }: { step: Step; number: number }) {
  return (
    <li className="tut-step">
      <div className="tut-step-head">
        <span className="tut-num">{number}</span>
        <h3 className="tut-title">{step.title}</h3>
        <span className="tut-cost">{step.cost}</span>
      </div>
      <p>{step.what}</p>
      <p className="tut-failure">{step.failure}</p>
      <code className="tut-cmd">{step.command}</code>
      {step.screen && (
        <p className="tut-failure">
          In the console: <a href={step.screen.link}>{step.screen.name}</a>
        </p>
      )}
    </li>
  );
}

function Screens() {
  return (
    <>
      {WORKSPACES.filter((space) => space.id !== "guide").map((space) => (
        <Card key={space.id} title={space.label} aside={<a href={`#/${space.id}`}>Open</a>}>
          <div className="card-body">
            <p className="text-secondary">{space.hint}.</p>
            {VIEWS[space.id] && (
              <dl className="screen-list">
                {VIEWS[space.id]?.map((view) => (
                  <div key={view.id}>
                    <dt>
                      <a href={`#/${space.id}/${view.id}`}>{view.label}</a>
                    </dt>
                    <dd>{view.hint}</dd>
                  </div>
                ))}
              </dl>
            )}
          </div>
        </Card>
      ))}
    </>
  );
}

export function Guide() {
  const [tab, setTab] = useState<GuideTab>("loop");

  return (
    <div className="deskspace">
      <Tabs label="Guide sections" tabs={TABS} active={tab} onPick={setTab} />
      <div className="deskspace-body">
        <Page>
          {tab === "loop" && (
            <>
              <p className="tut-lede">
                Nine stages, cheapest first. Each one is a filter, and most ideas should die at
                stage 3: a few minutes of work instead of six weeks.
              </p>
              <ol className="tut-steps">
                {STEPS.map((step, index) => (
                  <StepCard key={step.title} step={step} number={index + 1} />
                ))}
              </ol>
            </>
          )}

          {tab === "principles" &&
            PRINCIPLES.map((principle) => (
              <section className="tut-step" key={principle.title}>
                <h3 className="tut-title">{principle.title}</h3>
                <p>{principle.body}</p>
              </section>
            ))}

          {tab === "screens" && <Screens />}
        </Page>
      </div>
    </div>
  );
}
