/**
 * The opening page: is everything all right, and what needs you —
 * MASTER_PLAN §12.6, §12.7.
 *
 * Answers in words before figures. Everything here exists on another screen;
 * what this page adds is the order to read it in, so that a system which is
 * fine takes five seconds to check and one that is not says where to go.
 */

import {
  directionGlyph,
  formatDay,
  formatMoment,
  formatMoney,
  formatPercent,
  formatPnL,
  plural,
  signClass,
} from "../format";
import {
  bookName,
  equityPoints,
  type CycleRow,
  type Evening,
  type EveningRun,
  type Notice,
  type Overview,
  type PaperBooks,
  type Schedule,
} from "../overview";
import { useApi, type Loaded } from "../useApi";
import { EquityChart } from "./EquityChart";
import { Picks } from "./Picks";
import { Badge, Card, Page, ReadState, type Tone } from "./ui";

//: What each level is called, and the colour that repeats it.
const LEVELS: Record<Notice["level"], { word: string; tone: Tone }> = {
  urgent: { word: "Act now", tone: "bad" },
  fix: { word: "Fix", tone: "warn" },
  look: { word: "Look", tone: "warn" },
  decide: { word: "Your call", tone: "plain" },
};

//: The button on a notice, by where it leads.
const DESTINATIONS: Record<string, string> = {
  "system/evening": "Evening run",
  "system/data": "Data",
  "system/readiness": "Readiness",
  "system/limits": "Limits",
  "research/questions": "Questions",
  "paper/overview": "Paper account",
  "paper/orders": "Next orders",
};

export const RUN_OUTCOMES: Record<string, { word: string; tone: Tone }> = {
  ok: { word: "Completed", tone: "good" },
  running: { word: "Running now", tone: "plain" },
  failed: { word: "Failed", tone: "bad" },
  halted: { word: "Halted", tone: "bad" },
  unfinished: { word: "Cut short", tone: "warn" },
};

function headline(notices: Notice[]): string {
  const urgent = notices.filter((n) => n.level === "urgent").length;
  const fix = notices.filter((n) => n.level === "fix").length;
  if (urgent > 0) return `${plural(urgent, "thing needs", "things need")} you now`;
  if (fix > 0) return `Running, with ${plural(fix, "thing")} to fix`;
  return "Everything is running";
}

/** The sentence under the headline: how current things are, and what is next. */
function standing(evening: Evening | null, schedule: Schedule | null): string {
  if (!evening) return "";
  const parts: string[] = [];
  if (evening.late.length === 0 && evening.prices_through) {
    parts.push(
      evening.paper_through === evening.prices_through
        ? `Prices and the paper account are complete to ${formatDay(evening.prices_through, true)}.`
        : `Prices are complete to ${formatDay(evening.prices_through, true)}, the paper account to ${formatDay(evening.paper_through, true)}.`,
    );
  } else if (evening.prices_through) {
    parts.push(
      `Prices are held to ${formatDay(evening.prices_through, true)} and ${formatDay(evening.due, true)} is due.`,
    );
  }
  if (schedule?.next_run) parts.push(`The next evening run is ${formatMoment(schedule.next_run)}.`);
  return parts.join(" ");
}

function LastRun({ run, late }: { run: EveningRun; late: boolean }) {
  const outcome = RUN_OUTCOMES[run.outcome] ?? { word: run.outcome, tone: "plain" as Tone };
  const bad = outcome.tone === "bad" || outcome.tone === "warn";
  return (
    <>
      <li>
        <span>Last run, {formatMoment(run.started)}</span>
        <Badge tone={bad && !late ? "plain" : outcome.tone}>{outcome.word}</Badge>
      </li>
      {bad && !late && (
        // A failed line on its own reads as a fault. When nothing is overdue,
        // an earlier run already did the work, and this one had none to do.
        <li>
          <span className="text-secondary">
            Nothing is missing. An earlier run already covered every session due.
          </span>
        </li>
      )}
    </>
  );
}

export function Today({
  overview,
  onGo,
  onSecurity,
}: {
  overview: Loaded<Overview>;
  /** Follow a link such as "system/evening". */
  onGo: (link: string) => void;
  /** Open a security in Research. */
  onSecurity: (symbol: string) => void;
}) {
  const evening = useApi<Evening>("/system/evening", 60_000);
  const schedule = useApi<Schedule>("/system/schedule");
  const books = useApi<PaperBooks>("/paper/books", 60_000);
  const curve = useApi<CycleRow[]>("/paper/equity?book=main", 60_000);

  const notices = overview.data?.notices ?? [];
  const main = books.data?.books.find((book) => book.book === "main");
  const lastRun = evening.data?.runs[0];

  return (
    <Page>
      <div className="headline">
        <h2>
          {overview.data
            ? headline(notices)
            : overview.error
              ? "The state of the system could not be read"
              : "Checking…"}
        </h2>
        <p>{overview.data ? standing(evening.data, schedule.data) : overview.error}</p>
      </div>

      {notices.length > 0 && (
        <section className="card" aria-label="What needs you">
          <ul className="notices">
            {notices.map((notice) => (
              <li key={notice.title} className="notice">
                <span>
                  <Badge tone={LEVELS[notice.level].tone}>{LEVELS[notice.level].word}</Badge>
                </span>
                <div>
                  <h3>{notice.title}</h3>
                  <p>{notice.detail}</p>
                </div>
                <button type="button" className="ghost small" onClick={() => onGo(notice.link)}>
                  {DESTINATIONS[notice.link] ?? "Open"}
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      <Picks onSecurity={onSecurity} onOrders={() => onGo("paper/orders")} />

      <div className="columns">
        <div>
          <Card
            title="Paper account"
            aside={
              <button type="button" className="link" onClick={() => onGo("paper/overview")}>
                Open
              </button>
            }
          >
            <ReadState read={books} what="the paper account" />
            {main && (
              <div className="card-body">
                <div>
                  <div className="hero">
                    <span className="hero-value num">
                      {formatMoney(main.equity, "₹", "indian", 0)}
                    </span>
                    <span className={`hero-change num ${signClass(main.last_change)}`}>
                      {formatPnL(main.last_change)} {directionGlyph(main.last_change)}{" "}
                      {formatPercent(main.last_change_pct)}
                      <small> on {formatDay(main.last_session)}</small>
                    </span>
                  </div>
                  <p className="prose">
                    Simulated money. {formatPercent(main.growth)} since{" "}
                    {formatDay(main.first_session, true)}, over {plural(main.cycles, "session")}.{" "}
                    <button type="button" className="link" onClick={() => onGo("paper/orders")}>
                      See its next orders
                    </button>
                  </p>
                </div>
                <EquityChart
                  height={230}
                  series={[
                    {
                      name: bookName("main"),
                      colour: "var(--series-1)",
                      points: equityPoints(curve.data),
                    },
                  ]}
                />
              </div>
            )}
            {books.data && !main && (
              <p className="empty">
                No simulation has run yet. Start one from System, under Evening run.
              </p>
            )}
          </Card>
        </div>

        <div>
          <Card
            title="Evening run"
            aside={
              <button type="button" className="link" onClick={() => onGo("system/evening")}>
                History
              </button>
            }
          >
            <ReadState read={evening} what="the evening run" />
            {evening.data && (
              <div className="card-body">
                <ul className="rows">
                  {lastRun && <LastRun run={lastRun} late={evening.data.late.length > 0} />}
                  <li>
                    <span>Next run</span>
                    <span className="value">
                      {schedule.data === null
                        ? "Asking Windows…"
                        : schedule.data.next_run
                          ? formatMoment(schedule.data.next_run)
                          : schedule.data.installed === false
                            ? "Not scheduled"
                            : "Unknown"}
                    </span>
                  </li>
                  <li>
                    <span>Prices to</span>
                    <span className="value">{formatDay(evening.data.prices_through, true)}</span>
                  </li>
                  <li>
                    <span>Paper account to</span>
                    <span className="value">{formatDay(evening.data.paper_through, true)}</span>
                  </li>
                </ul>
              </div>
            )}
          </Card>

          <Card title="Connections">
            <ReadState read={overview} what="the connections" />
            {overview.data && (
              <div className="card-body">
                <ul className="rows">
                  {overview.data.services.map((service) => (
                    <li key={service.name}>
                      <span className="what">
                        <span className={service.up ? "dot good" : "dot off"} aria-hidden="true" />
                        {service.name}
                      </span>
                      <span className="value">{service.detail}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Card>
        </div>
      </div>
    </Page>
  );
}
