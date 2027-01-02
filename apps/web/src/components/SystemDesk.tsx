/**
 * The machine behind the console — MASTER_PLAN §12.7, §13.4, §21.
 *
 *     Evening run   did tonight's work happen, and start it by hand
 *     Data          what each feed holds against what has been published
 *     Readiness     what still stands between this and real money
 *     Limits        what the risk engine enforces, and why trading is off
 *
 * All four existed only as terminal commands or as one crowded grid. They are
 * separate because each answers a question asked on a different day.
 */

import { useCallback, useEffect, useState } from "react";
import {
  formatCount,
  formatDay,
  formatDuration,
  formatMoment,
  formatMoney,
  formatLevel,
  formatRatio,
  plural,
} from "../format";
import type { SystemTab } from "../location";
import type { Evening, EveningRun, Schedule } from "../overview";
import { failure, UNREACHABLE, useApi } from "../useApi";
import type { Vitals } from "../vitals";
import { Icon } from "./Icon";
import { RUN_OUTCOMES } from "./Today";
import { Badge, Card, Page, ReadState, Tabs, type TabEntry, type Tone } from "./ui";

export const SYSTEM_TABS: readonly TabEntry<SystemTab>[] = [
  { id: "evening", label: "Evening run", hint: "Did tonight's work happen" },
  { id: "data", label: "Data", hint: "What each feed holds" },
  { id: "readiness", label: "Readiness", hint: "What stands between this and real money" },
  { id: "limits", label: "Limits", hint: "Risk limits, live-trading locks and the stop" },
];

export function SystemDesk({
  tab,
  onTab,
  vitals,
}: {
  tab: SystemTab;
  onTab: (tab: SystemTab) => void;
  vitals: Vitals;
}) {
  return (
    <div className="deskspace">
      <Tabs label="System views" tabs={SYSTEM_TABS} active={tab} onPick={onTab} />
      <div className="deskspace-body">
        <Page>
          {tab === "evening" && <EveningTab />}
          {tab === "data" && <DataTab />}
          {tab === "readiness" && <ReadinessTab />}
          {tab === "limits" && <LimitsTab vitals={vitals} />}
        </Page>
      </div>
    </div>
  );
}

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

// ── evening run ───────────────────────────────────────────────────────────

interface Job {
  id: string;
  state: string;
  progress: string;
  error: string;
  result: { exit_code?: number; output?: string[] } | null;
}

/** Starts a job and follows it. `onDone` runs once, when it finishes. */
function useJob(onDone: () => void) {
  const [job, setJob] = useState<Job | null>(null);
  const [problem, setProblem] = useState("");
  const running = job?.state === "running" || job?.state === "queued";
  const id = job?.id;

  // Polls only while something is running.
  useEffect(() => {
    if (!running || !id) return;
    const timer = window.setInterval(() => {
      void fetch(`/api/lab/jobs/${id}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((next: Job | null) => {
          if (!next) return;
          setJob(next);
          if (next.state !== "running" && next.state !== "queued") onDone();
        })
        .catch(() => undefined);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [running, id, onDone]);

  const start = useCallback(async (path: string, body: Record<string, unknown>) => {
    setJob(null);
    setProblem("");
    try {
      const response = await fetch(`/api/system/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (response.ok) setJob((await response.json()) as Job);
      else setProblem(await failure(response));
    } catch {
      setProblem(UNREACHABLE);
    }
  }, []);

  return { job, problem, running, start };
}

function runTime(run: EveningRun): string {
  return formatDuration((Date.parse(run.ended) - Date.parse(run.started)) / 1000);
}

const KINDS: Record<string, string> = {
  evening: "Evening",
  "catch-up": "Catch-up",
  run: "Started by hand",
};

//: The steps as the log names them, in words for somebody who did not write it.
const STEPS: Record<string, string> = {
  ingest: "Data fetched",
  "simulation cycle": "session simulated",
  "drift vs backtest": "backtest checked",
  "monthly book": "monthly book traded",
  "AI check": "AI asked",
  "AI-checked account": "AI-checked book traded",
  "earnings account": "earnings book traded",
};

/** What a run did, or what stopped it, with anything it warned about. */
function runDetail(run: EveningRun): string {
  const done = run.steps
    .filter((step) => step.outcome === "ok")
    .map((step) => STEPS[step.name] ?? step.name)
    .join(", ");
  return [run.problem || done, ...run.warnings]
    .filter(Boolean)
    .map((line) => sentence(line.replace(" -- ", ": ")))
    .join(". ");
}

function EveningTab() {
  const evening = useApi<Evening>("/system/evening", 60_000);
  const schedule = useApi<Schedule>("/system/schedule");
  const { reload } = evening;
  const { job, problem, running, start } = useJob(reload);
  const failed = job !== null && !running && (Boolean(job.error) || (job.result?.exit_code ?? 0) > 0);

  return (
    <>
      <div className="headline">
        <h2>
          {!evening.data
            ? "Evening run"
            : evening.data.late.length > 0
              ? "The evening run is overdue"
              : "Up to date"}
        </h2>
        <p>
          {evening.data && evening.data.late.length > 0
            ? `${evening.data.late.map((line) => line.charAt(0).toUpperCase() + line.slice(1)).join(". ")}.`
            : "After the market closes, this fetches the day's prices and trades one simulated session."}{" "}
          {schedule.data?.next_run
            ? `Next run ${formatMoment(schedule.data.next_run)}.`
            : schedule.data?.installed === false
              ? "It is not scheduled on this computer."
              : ""}
        </p>
      </div>

      <Card title="Run it now">
        <div className="card-body">
          <p className="prose">
            Fetching only asks for files that are missing and already published. Simulating a
            session that was already traded does nothing. Both are safe to press twice.
          </p>
          <div className="actions">
            <button
              type="button"
              className="primary"
              disabled={running}
              onClick={() => void start("ingest", { events: true, alerts: true, pause: 1.0 })}
            >
              <Icon name="refresh" /> Fetch missing data
            </button>
            <button
              type="button"
              className="ghost"
              disabled={running}
              onClick={() => void start("cycle", { top: 30 })}
            >
              Simulate the latest session
            </button>
            {job && (
              <Badge tone={running ? "plain" : failed ? "bad" : "good"}>
                {running ? job.progress || "Running" : failed ? "Failed" : "Finished"}
              </Badge>
            )}
          </div>
          {(problem || job?.error) && (
            <p className="ticket-message text-critical" role="alert">
              {problem || job?.error}
            </p>
          )}
          {/* What the command printed. "Failed" on its own leaves nowhere to look. */}
          {job?.result?.output && job.result.output.length > 0 && (
            <pre className="output">{job.result.output.join("\n")}</pre>
          )}
        </div>
      </Card>

      <Card title="Recent runs" aside="Newest first">
        <ReadState read={evening} what="the run history" />
        {evening.data && (
          <div className="card-table">
            <table>
              <thead>
                <tr>
                  <th>Started</th>
                  <th>Kind</th>
                  <th>Result</th>
                  <th className="num">Took</th>
                  <th>Detail</th>
                </tr>
              </thead>
              <tbody>
                {evening.data.runs.map((run) => {
                  const outcome = RUN_OUTCOMES[run.outcome] ?? {
                    word: run.outcome,
                    tone: "plain" as Tone,
                  };
                  return (
                    <tr key={run.started}>
                      <td className="fit">{formatMoment(run.started)}</td>
                      <td className="fit">{KINDS[run.kind] ?? run.kind}</td>
                      <td>
                        <Badge tone={outcome.tone}>{outcome.word}</Badge>
                      </td>
                      <td className="num fit">{runTime(run)}</td>
                      <td className="text-secondary">{runDetail(run)}</td>
                    </tr>
                  );
                })}
                {evening.data.runs.length === 0 && (
                  <tr>
                    <td colSpan={5} className="empty">
                      No run has been recorded on this computer.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}

// ── data ──────────────────────────────────────────────────────────────────

interface Feed {
  name: string;
  description: string;
  required: boolean;
  sessions: number;
  first: string | null;
  newest: string | null;
  due: string | null;
  behind: number;
  state: "current" | "behind" | "empty";
}

function feedState(feed: Feed): { word: string; tone: Tone } {
  if (feed.state === "current") return { word: "Up to date", tone: "good" };
  if (feed.state === "behind")
    return { word: `${plural(feed.behind, "session")} behind`, tone: "warn" };
  return { word: "Nothing held", tone: feed.required ? "bad" : "plain" };
}

function DataTab() {
  const feeds = useApi<Feed[]>("/system/feeds", 60_000);
  const underlyings = useApi<string[]>("/options/underlyings");
  return (
    <Card
      title="Data feeds"
      aside={
        underlyings.data ? `${plural(underlyings.data.length, "underlying")} with options` : undefined
      }
    >
      <ReadState read={feeds} what="the feeds" />
      {feeds.data && (
        <div className="card-table">
          <table>
            <thead>
              <tr>
                <th>Feed</th>
                <th>State</th>
                <th>Newest</th>
                <th>Published to</th>
                <th>From</th>
                <th className="num">Sessions held</th>
              </tr>
            </thead>
            <tbody>
              {feeds.data.map((feed) => {
                const state = feedState(feed);
                return (
                  <tr key={feed.name}>
                    <td>
                      {feed.description}
                      {!feed.required && <span className="text-secondary"> (optional)</span>}
                    </td>
                    <td>
                      <Badge tone={state.tone}>{state.word}</Badge>
                    </td>
                    <td>{formatDay(feed.newest, true)}</td>
                    <td>{formatDay(feed.due, true)}</td>
                    <td>{formatDay(feed.first, true)}</td>
                    <td className="num">{feed.sessions.toLocaleString("en-IN")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <div className="card-body">
        <p className="prose">
          A feed is behind when a trading day has been published and is not held. Weekends and
          exchange holidays do not count. Missing days are fetched by the evening run, or by hand
          from the Evening run tab.
        </p>
      </div>
    </Card>
  );
}

// ── readiness ─────────────────────────────────────────────────────────────

interface SignOff {
  slug: string;
  title: string;
  why: string;
  current: boolean;
  operator: string;
  note: string;
  signed_at: string | null;
  expires_at: string | null;
  valid_days: number | null;
}

interface Readiness {
  progress: { name: string; passed: boolean; detail: string }[];
  signoffs: SignOff[];
}

function SignOffEntry({ item, onChanged }: { item: SignOff; onChanged: () => void }) {
  const [operator, setOperator] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");

  const send = async (method: "POST" | "DELETE") => {
    setBusy(true);
    setProblem("");
    try {
      const response = await fetch(`/api/system/signoffs/${item.slug}`, {
        method,
        ...(method === "POST"
          ? {
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ operator: operator.trim(), note: note.trim() }),
            }
          : {}),
      });
      if (response.ok) onChanged();
      else setProblem(await failure(response));
    } catch {
      setProblem(UNREACHABLE);
    } finally {
      setBusy(false);
    }
  };

  const lapsed = !item.current && item.signed_at !== null;
  return (
    <details className="entry">
      <summary>
        <span className="entry-title">{item.title}</span>
        <Badge tone={item.current ? "good" : lapsed ? "warn" : "plain"}>
          {item.current ? "Signed" : lapsed ? "Lapsed" : "Not signed"}
        </Badge>
        <span className="entry-sub">
          {item.signed_at
            ? `${item.operator}, ${formatDay(item.signed_at, true)}${
                item.expires_at ? `, valid to ${formatDay(item.expires_at, true)}` : ""
              }${item.note ? `. ${item.note}` : ""}`
            : item.valid_days
              ? `Has to be repeated every ${item.valid_days} days`
              : ""}
        </span>
      </summary>
      <div className="entry-body">
        <p className="prose">{item.why}</p>
        {item.current ? (
          <div className="actions">
            <button
              type="button"
              className="ghost danger"
              disabled={busy}
              onClick={() => void send("DELETE")}
            >
              Take back this sign-off
            </button>
          </div>
        ) : (
          <form
            className="sign-form"
            onSubmit={(event) => {
              event.preventDefault();
              void send("POST");
            }}
          >
            <label>
              <span>Your name</span>
              <input
                value={operator}
                maxLength={80}
                autoComplete="name"
                onChange={(event) => setOperator(event.target.value)}
              />
            </label>
            <label>
              <span>What you checked</span>
              <input
                value={note}
                maxLength={500}
                onChange={(event) => setNote(event.target.value)}
              />
            </label>
            <button type="submit" className="primary" disabled={busy || !operator.trim()}>
              {busy ? "Signing…" : "Sign"}
            </button>
          </form>
        )}
        {problem && (
          <p className="ticket-message text-critical" role="alert">
            {problem}
          </p>
        )}
      </div>
    </details>
  );
}

function ReadinessTab() {
  const read = useApi<Readiness>("/system/readiness");
  const found = read.data;
  const signed = found?.signoffs.filter((item) => item.current).length ?? 0;
  const open =
    (found?.progress.filter((item) => !item.passed).length ?? 0) +
    ((found?.signoffs.length ?? 0) - signed);

  return (
    <>
      <div className="headline">
        <h2>
          {!found
            ? "Readiness"
            : open === 0
              ? "Every check here is complete"
              : `${plural(open, "check")} left before real money`}
        </h2>
        <p>
          Nothing on this page switches live trading on. That stays a deliberate change in the{" "}
          <code>.env</code> file. The full technical checklist is{" "}
          <code>python -m apps.cli.readiness</code>.
        </p>
      </div>

      <ReadState read={read} what="the checklist" />
      {found && (
        <>
          <Card title="Shown by the record">
            <div className="card-body">
              <ul className="check-list">
                {found.progress.map((item) => (
                  <li key={item.name} className={item.passed ? "pass" : "fail"}>
                    <span className="check-mark">
                      <Icon
                        name={item.passed ? "check" : "cross"}
                        title={item.passed ? "Done" : "Not yet"}
                      />
                    </span>
                    <span className="check-name">{sentence(item.name)}</span>
                    <span className="check-detail">{sentence(item.detail)}</span>
                  </li>
                ))}
              </ul>
            </div>
          </Card>

          <Card
            title="Signed by you"
            aside={`${signed} of ${found.signoffs.length} signed`}
          >
            <div className="card-body" style={{ paddingBottom: "var(--space-3)" }}>
              <p className="prose">
                Statements no program can check. Sign one only when it is true: your name and the
                date are kept with it.
              </p>
            </div>
            <div style={{ borderTop: "1px solid var(--border)" }}>
              {found.signoffs.map((item) => (
                <SignOffEntry
                  key={`${item.slug}-${item.signed_at ?? "unsigned"}`}
                  item={item}
                  onChanged={read.reload}
                />
              ))}
            </div>
          </Card>
        </>
      )}
    </>
  );
}

// ── limits ────────────────────────────────────────────────────────────────

interface LimitRow {
  name: string;
  threshold: number;
  unit: string;
  detail: string;
  observed: number | null;
  passed: boolean | null;
}

interface TradeStatus {
  can_trade: boolean;
  gates: { name: string; ready: boolean; detail: string }[];
}

function limitValue(value: number | null, unit: string): string {
  if (unit === "INR") return formatMoney(value, "₹", "indian", 0);
  if (unit === "count") return formatCount(value);
  if (unit.startsWith("pct")) return formatLevel(value, 2);
  return formatRatio(value);
}

const RELEASE = 'python -m apps.cli.release_stop --operator NAME --reason "what was fixed"';

function LimitsTab({ vitals }: { vitals: Vitals }) {
  const limits = useApi<LimitRow[]>("/risk/limits");
  const trade = useApi<TradeStatus>("/trade/status", 30_000);

  return (
    <>
      <Card title="Stop switch">
        <div className="card-body">
          <div className="actions">
            <Badge tone={vitals.killEngaged ? "bad" : "good"}>
              {vitals.killEngaged ? "Trading is stopped" : "Not engaged"}
            </Badge>
          </div>
          <p className="prose">
            {vitals.killEngaged ? "To allow orders again, run " : "If it is ever used, release it with "}
            <code className="command">{RELEASE}</code>. There is no button for it here on purpose:
            starting again should take more thought than stopping.
          </p>
        </div>
      </Card>

      <Card
        title="Live trading locks"
        aside={
          trade.data ? (
            <Badge tone={trade.data.can_trade ? "bad" : "plain"}>
              {trade.data.can_trade ? "Orders can be sent" : "Orders are blocked"}
            </Badge>
          ) : undefined
        }
      >
        <ReadState read={trade} what="the locks" />
        {trade.data && (
          <div className="card-body">
            <p className="prose">All of these must be open before an order can reach the exchange.</p>
            <ul className="check-list">
              {trade.data.gates.map((gate) => (
                <li key={gate.name} className={gate.ready ? "pass" : ""}>
                  <span className="check-mark">
                    <Icon
                      name={gate.ready ? "check" : "cross"}
                      title={gate.ready ? "Open" : "Closed"}
                    />
                  </span>
                  <span className="check-name">{gate.name}</span>
                  <span className="check-detail">{gate.detail}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </Card>

      <Card title="Risk limits" aside="Checked on every order">
        <ReadState read={limits} what="the limits" />
        {limits.data && (
          <div className="card-table">
            <table>
              <thead>
                <tr>
                  <th>Limit</th>
                  <th className="num">Now</th>
                  <th className="num">Allowed</th>
                  <th>State</th>
                </tr>
              </thead>
              <tbody>
                {limits.data.map((row) => (
                  <tr key={row.name}>
                    <td>
                      {sentence(row.name.replace(/_/g, " "))}
                      {row.detail && <span className="text-secondary">: {row.detail}</span>}
                    </td>
                    <td className="num">{limitValue(row.observed, row.unit)}</td>
                    <td className="num">{limitValue(row.threshold, row.unit)}</td>
                    <td>
                      {/* Null is "not measured", never "passing". */}
                      {row.passed === null ? (
                        <span className="text-secondary">Measured when an order is placed</span>
                      ) : row.passed ? (
                        <Badge tone="good">Within limit</Badge>
                      ) : (
                        <Badge tone="bad">Over the limit</Badge>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
