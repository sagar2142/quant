/**
 * What comes of one share — MASTER_PLAN §12.6, §20.
 *
 * The other research screens describe a share. This one answers the question
 * they lead up to: would the algorithm hold it, which rule decided, and what
 * would have to be different.
 *
 * **Three answers.** Hold, do not hold, and no view. Most shares get the third,
 * because only the thirty most traded are ranked, and "do not hold" would claim
 * a judgement nobody made.
 *
 * **The state of the proof is on the same card as the answer.** An algorithm
 * that has not passed its tests gives confident-looking answers too.
 */

import {
  directionGlyph,
  formatDay,
  formatLevel,
  formatPercent,
  formatPrice,
  plural,
  signClass,
} from "../format";
import { useLivePrices } from "../livePrices";
import { useApi } from "../useApi";
import { Proof, type Evidence } from "./Proof";
import { Badge, Card, Figure, Meter, Page, ReadState, type Tone } from "./ui";

interface Check {
  name: string;
  state: "ok" | "watch" | "stops" | "unknown";
  detail: string;
}

interface Answer {
  symbol: string;
  answer: "hold" | "leave" | "no_view";
  reason: string;
  session: string;
  last_close: number;
  price_date: string;
  weight: number;
  paper_quantity: number | null;
  past_return: number | null;
  needed: number | null;
  place: number | null;
  ranked: number;
  places: number;
  trading_place: number | null;
  considered: number;
  lookback: number;
  skip: number;
  checks: Check[];
  evidence: Evidence;
}

interface Signal {
  key: string;
  label: string;
  meaning: string;
  beats: number | null;
  ranked: number;
  session: string | null;
  status: string;
  detail: string;
}

const ANSWERS: Record<Answer["answer"], { word: (symbol: string) => string; tone: Tone }> = {
  hold: { word: (symbol) => `The algorithm would hold ${symbol}`, tone: "good" },
  leave: { word: (symbol) => `The algorithm would not hold ${symbol}`, tone: "plain" },
  no_view: { word: (symbol) => `The algorithm has no view on ${symbol}`, tone: "plain" },
};

const CHECKS: Record<Check["state"], { word: string; tone: Tone }> = {
  ok: { word: "Fine", tone: "good" },
  watch: { word: "Watch", tone: "warn" },
  stops: { word: "Stops it", tone: "bad" },
  unknown: { word: "Not known", tone: "warn" },
};

const TESTS: Record<string, { word: string; tone: Tone }> = {
  OPEN: { word: "Still being tested", tone: "plain" },
  CONFIRMED: { word: "Confirmed", tone: "good" },
  REJECTED: { word: "Rejected", tone: "bad" },
  ABANDONED: { word: "Dropped", tone: "warn" },
};

export function Decision({ symbol, venue }: { symbol: string; venue: string }) {
  if (!symbol) {
    return (
      <Page>
        <p className="empty">Find a share with the search at the top, or press Ctrl K.</p>
      </Page>
    );
  }
  if (venue !== "NSE") {
    return (
      <Page>
        <p className="empty">
          The algorithm trades NSE only. Switch the exchange at the top to see its answer for{" "}
          {symbol}.
        </p>
      </Page>
    );
  }
  // Keyed, so nothing about the last share can linger under the next one's name.
  return <ForShare key={symbol} symbol={symbol} />;
}

function ForShare({ symbol }: { symbol: string }) {
  const read = useApi<Answer>(`/decision/${encodeURIComponent(symbol)}`);
  const live = useLivePrices([symbol]);
  const found = read.data;

  return (
    <Page>
      <ReadState read={read} what={`the algorithm's answer for ${symbol}`} />
      {found && (
        <>
          <Verdict found={found} />
          <div className="columns">
            <div>
              <Card title="How it ranked" aside={`At the close of ${formatDay(found.session, true)}`}>
                <div className="card-body">
                  <Ranking found={found} />
                </div>
              </Card>
              <Signals symbol={symbol} />
            </div>
            <div>
              <Card title="Price" aside={live.label}>
                <div className="card-body">
                  <PriceNow found={found} now={live.prices[symbol]} />
                </div>
              </Card>
              <Card title="Could anything stop an order">
                <div className="card-body">
                  <ul className="rows">
                    {found.checks.map((check) => (
                      <li key={check.name} className="check-row">
                        <span>
                          <strong>{check.name}</strong>
                          <small>{check.detail}</small>
                        </span>
                        <Badge tone={CHECKS[check.state].tone}>{CHECKS[check.state].word}</Badge>
                      </li>
                    ))}
                  </ul>
                </div>
              </Card>
            </div>
          </div>
        </>
      )}
    </Page>
  );
}

function Verdict({ found }: { found: Answer }) {
  const answer = ANSWERS[found.answer];
  const stopped = found.answer === "hold" && found.checks.some((check) => check.state === "stops");
  return (
    <section className="card decision" data-answer={found.answer}>
      <div className="headline">
        <h2>{answer.word(found.symbol)}</h2>
        <p>{found.reason}</p>
        {found.answer === "hold" && (
          <p>
            It gets {formatLevel(found.weight, 0)} of the account.
            {stopped && " A check on the right would stop a purchase today."}
          </p>
        )}
        {found.paper_quantity !== null && (
          <p>
            {found.paper_quantity > 0
              ? `The paper account holds ${plural(found.paper_quantity, "share")}.`
              : "The paper account holds none."}
          </p>
        )}
      </div>
      <Proof evidence={found.evidence} />
    </section>
  );
}

function Ranking({ found }: { found: Answer }) {
  const days = found.lookback - found.skip;
  return (
    <>
      <p className="prose">
        Of the {found.considered} most-traded shares, it holds the {found.places} that rose the
        most over about {days} sessions. The last {found.skip} sessions are left out, because very
        recent moves tend to reverse.
      </p>
      <dl className="stats">
        <Figure
          label="Its rise"
          value={formatPercent(found.past_return)}
          note={found.past_return === null ? "Too little history" : `Over about ${days} sessions traded`}
          tone={signClass(found.past_return)}
        />
        <Figure
          label="Needed to be held"
          value={formatPercent(found.needed)}
          note="The weakest one chosen"
        />
        <Figure
          label="Rank by rise"
          value={found.place ?? "—"}
          note={found.place === null ? "Not ranked" : `Of ${found.ranked}`}
        />
        <Figure
          label="Rank by trading"
          value={found.trading_place?.toLocaleString("en-IN") ?? "—"}
          note={`The first ${found.considered} are considered`}
        />
      </dl>
    </>
  );
}

function PriceNow({
  found,
  now,
}: {
  found: Answer;
  now: { price: number; change_pct: number | null } | undefined;
}) {
  return (
    <dl className="stats">
      {now && (
        <Figure
          label="Now"
          value={formatPrice(now.price)}
          note={
            <span className={signClass(now.change_pct)}>
              {formatPercent(now.change_pct)} {directionGlyph(now.change_pct)}
            </span>
          }
        />
      )}
      <Figure
        label="Decided at"
        value={formatPrice(found.last_close)}
        note={`Close of ${formatDay(found.price_date, true)}`}
      />
    </dl>
  );
}

function Signals({ symbol }: { symbol: string }) {
  const read = useApi<Signal[]>(`/decision/${encodeURIComponent(symbol)}/signals`);
  return (
    <Card title="Other signals being researched" aside="No part in the answer above">
      <ReadState read={read} what="the other signals" />
      {read.data && (
        <div className="card-body">
          <ul className="rows">
            {read.data.map((signal) => (
              <SignalRow key={signal.key} signal={signal} />
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}

function SignalRow({ signal }: { signal: Signal }) {
  const test = TESTS[signal.status];
  return (
    <li className="signal-row">
      <div className="signal-head">
        <strong>{signal.label}</strong>
        {test && <Badge tone={test.tone}>{test.word}</Badge>}
      </div>
      <p className="prose">{signal.meaning}</p>
      {signal.beats === null ? (
        <p className="muted">{signal.detail}</p>
      ) : (
        <Meter value={Math.round(signal.beats * 100)} of={100}>
          Better than {formatLevel(signal.beats, 0)} of {plural(signal.ranked, "share")}
        </Meter>
      )}
    </li>
  );
}
