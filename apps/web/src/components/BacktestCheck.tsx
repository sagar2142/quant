/**
 * Does the simulation match what the backtest promised — MASTER_PLAN §M9, §35.
 *
 * Six weeks of running forward over sessions nobody chose is the gate between a
 * strategy and real money, and this is the number it produces.
 *
 * **Tracking error is the headline, not the return.** Two curves can end in
 * the same place having disagreed every session, and that is a broken model
 * rather than a working one.
 */

import { useCallback, useState } from "react";
import { formatDay, formatLevel, formatPercent, signClass } from "../format";
import { failure, UNREACHABLE, useApi } from "../useApi";
import { Card, Figure, Meter, ReadState } from "./ui";

interface Status {
  started: boolean;
  cycles: number;
  sessions_required: number;
  halted: boolean;
  halt_reason: string;
  drift_reason: string;
}

interface Drift {
  measurable: boolean;
  reason: string;
  sessions: number;
  paper_return: number | null;
  backtest_return: number | null;
  gap: number | null;
  tracking_error: number | null;
  worst_session: string | null;
  worst_gap: number | null;
  missed: number;
  paper_ahead: boolean;
}

export function BacktestCheck() {
  const status = useApi<Status>("/paper/status");
  const [drift, setDrift] = useState<Drift | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");

  // On demand, because it replays the strategy over the whole price history
  // and takes a while. The server keeps the answer until the next cycle.
  const measure = useCallback(async () => {
    setBusy(true);
    setProblem("");
    try {
      const response = await fetch("/api/paper/drift");
      if (response.ok) setDrift((await response.json()) as Drift);
      else setProblem(await failure(response));
    } catch {
      setProblem(UNREACHABLE);
    } finally {
      setBusy(false);
    }
  }, []);

  if (!status.data) return <ReadState read={status} what="the simulation" />;
  if (!status.data.started)
    return (
      <p className="empty">
        No session has been simulated yet, so there is nothing to compare. Start one from System,
        under Evening run.
      </p>
    );

  return (
    <Card title="Daily book against its backtest">
      <div className="card-body">
        <p className="prose">
          Replays the strategy over the same sessions and compares the two, session by session. A
          small steady gap is expected: the simulation pays costs the backtest only estimates.
        </p>

        <Meter value={status.data.cycles} of={status.data.sessions_required}>
          {status.data.cycles} sessions simulated, {status.data.sessions_required} needed for a
          result worth reading.
        </Meter>

        {status.data.drift_reason && <p className="prose">{status.data.drift_reason}</p>}

        <div className="actions">
          <button
            type="button"
            className={drift ? "ghost" : "primary"}
            onClick={() => void measure()}
            disabled={busy}
          >
            {busy ? "Replaying the strategy…" : drift ? "Measure again" : "Measure"}
          </button>
          {!drift && !busy && <span className="muted">Takes up to a minute.</span>}
        </div>

        {problem && (
          <p className="ticket-message text-critical" role="alert">
            {problem}
          </p>
        )}
        {drift && !drift.measurable && <p className="prose">Cannot be measured: {drift.reason}</p>}

        {drift?.measurable && (
          <>
            <dl className="stats">
              <Figure
                label="Tracking error"
                value={formatLevel(drift.tracking_error, 2)}
                note="The number to watch"
              />
              <Figure
                label="Simulation"
                value={formatPercent(drift.paper_return)}
                tone={signClass(drift.paper_return)}
              />
              <Figure
                label="Backtest"
                value={formatPercent(drift.backtest_return)}
                tone={signClass(drift.backtest_return)}
              />
              <Figure
                label="Gap"
                value={formatPercent(drift.gap)}
                note={`${drift.sessions} sessions`}
                tone={drift.paper_ahead ? "text-critical" : ""}
              />
              <Figure
                label="Worst session"
                value={formatPercent(drift.worst_gap)}
                note={formatDay(drift.worst_session, true)}
              />
            </dl>
            {drift.missed > 0 && (
              <p className="ticket-message">
                The evening run missed {drift.missed} sessions and the backtest traded them all, so
                the two chose at different times. Until the run stops missing evenings, this gap
                says more about that than about the backtest.
              </p>
            )}
            {drift.paper_ahead && drift.missed === 0 && (
              <p className="ticket-message">
                The simulation beat the backtest, which is a worse sign than trailing it. The
                backtest was pessimistic in a way nobody designed, and that usually means the two
                are not running the same strategy.
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  );
}
