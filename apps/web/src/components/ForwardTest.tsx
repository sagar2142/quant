/**
 * The forward test — MASTER_PLAN §M9, §35.
 *
 * **A simulation, reported as research.** This ran the strategy forward over
 * sessions nobody chose, through the code path that will place real orders,
 * against a notional book. It is the only measurement here that reality gets a
 * vote in, and six weeks of it is the gate M9 puts between a strategy and real
 * money.
 *
 * **It is not an account, and it no longer pretends to be one.** These figures
 * used to feed the vitals bar, the positions screen and the blotter, so a
 * console with no broker connected still showed a P&L in rupees and a drawdown
 * derived from a notional ten lakh nobody had funded. They live here now,
 * beside the backtests they are compared against.
 *
 * **Tracking error is the headline, not the return.** Two curves can end in
 * the same place having disagreed every session, and that is a broken model
 * rather than a working one.
 */

import { useCallback, useEffect, useState } from "react";

interface Status {
  started: boolean;
  cycles: number;
  sessions_required: number;
  first_session: string | null;
  last_session: string | null;
  days_since_last: number | null;
  halted: boolean;
  halt_reason: string;
  strategies: string[];
  drift_reason: string;
}

interface Drift {
  measurable: boolean;
  reason: string;
  sessions: number;
  sessions_required: number;
  paper_return: number | null;
  backtest_return: number | null;
  gap: number | null;
  tracking_error: number | null;
  worst_session: string | null;
  worst_gap: number | null;
  paper_ahead: boolean;
}

interface Cycle {
  session?: string;
  equity?: string;
  strategy?: string;
}

/** A rate as a signed percentage, or an em dash for unmeasured. */
function pct(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "—";
  return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(2)}%`;
}

/** A notional rupee amount. Labelled notional wherever it is shown. */
function money(raw: string | undefined): string {
  const value = Number(raw);
  if (!Number.isFinite(value)) return "—";
  return `₹${value.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}

export function ForwardTest({ apiBase = "/api" }: { apiBase?: string }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [cycles, setCycles] = useState<Cycle[]>([]);
  const [drift, setDrift] = useState<Drift | null>(null);
  const [driftBusy, setDriftBusy] = useState(false);

  const load = useCallback(async () => {
    const [s, e] = await Promise.all([
      fetch(`${apiBase}/paper/status`).then((r) => (r.ok ? r.json() : null)),
      fetch(`${apiBase}/paper/equity`).then((r) => (r.ok ? r.json() : [])),
    ]);
    setStatus(s as Status | null);
    setCycles(Array.isArray(e) ? (e as Cycle[]) : []);
  }, [apiBase]);

  useEffect(() => {
    void load();
  }, [load]);

  // On demand, because it replays the strategy over the whole panel and takes
  // seconds. The API caches it against the cycle log.
  const measure = useCallback(async () => {
    setDriftBusy(true);
    try {
      const response = await fetch(`${apiBase}/paper/drift`);
      setDrift(response.ok ? ((await response.json()) as Drift) : null);
    } finally {
      setDriftBusy(false);
    }
  }, [apiBase]);

  const opening = Number(cycles[0]?.equity);
  const latest = Number(cycles[cycles.length - 1]?.equity);
  const change =
    Number.isFinite(opening) && Number.isFinite(latest) && opening > 0
      ? latest / opening - 1
      : null;

  return (
    <div className="forward-test">
      <p className="block-note">
        A simulation run forward on real NSE prices, against a{" "}
        <strong>notional</strong> book. No order has reached an exchange and
        none of the rupee figures below is money — they exist so the strategy
        can be compared against the backtest that predicted it.
      </p>

      {!status?.started ? (
        <p className="empty">
          No cycle has run yet. Start one from System → Run a simulation cycle,
          or
          <code> python -m apps.cli.paper</code>.
        </p>
      ) : (
        <>
          <dl className="stats">
            <div className="stat">
              <dt>cycles</dt>
              <dd className="mono">
                {status.cycles} / {status.sessions_required}
              </dd>
            </div>
            <div className="stat">
              <dt>first session</dt>
              <dd className="mono">{status.first_session ?? "—"}</dd>
            </div>
            <div className="stat">
              <dt>last session</dt>
              <dd className="mono">{status.last_session ?? "—"}</dd>
            </div>
            <div className="stat">
              <dt>strategy</dt>
              <dd className="mono">{status.strategies.join(", ") || "—"}</dd>
            </div>
            <div className="stat">
              <dt>notional change</dt>
              <dd className="mono">{pct(change)}</dd>
            </div>
            <div className="stat">
              <dt>notional equity</dt>
              <dd className="mono">
                {money(cycles[cycles.length - 1]?.equity)}
              </dd>
            </div>
          </dl>

          {status.halted && (
            <p className="analytics-note text-critical">{status.halt_reason}</p>
          )}

          <div className="drift">
            <header className="panel-header">
              Drift vs backtest
              <button
                type="button"
                className="ghost"
                onClick={() => void measure()}
                disabled={driftBusy}
              >
                {driftBusy ? "measuring…" : drift ? "re-measure" : "measure"}
              </button>
            </header>

            {!drift && !driftBusy && (
              <p className="block-note">
                {status.drift_reason ||
                  "The one comparison where reality gets a vote. Replays the strategy over the panel, so it is not run on a timer."}
              </p>
            )}

            {drift && !drift.measurable && (
              <p className="block-note">Not measurable — {drift.reason}</p>
            )}

            {drift?.measurable && (
              <>
                <dl className="stats">
                  <div className="stat">
                    <dt>sessions</dt>
                    <dd className="mono">{drift.sessions}</dd>
                  </div>
                  <div className="stat">
                    <dt>forward</dt>
                    <dd className="mono">{pct(drift.paper_return)}</dd>
                  </div>
                  <div className="stat">
                    <dt>backtest</dt>
                    <dd className="mono">{pct(drift.backtest_return)}</dd>
                  </div>
                  <div className="stat">
                    <dt>gap</dt>
                    {/* Negative is expected: the forward run pays costs the
                        model only estimated. Positive is the alarming one. */}
                    <dd
                      className={
                        drift.paper_ahead ? "mono text-critical" : "mono"
                      }
                    >
                      {pct(drift.gap)}
                    </dd>
                  </div>
                  <div className="stat">
                    <dt>tracking error</dt>
                    <dd className="mono">{pct(drift.tracking_error)}</dd>
                  </div>
                  <div className="stat">
                    <dt>worst session</dt>
                    <dd className="mono">{drift.worst_session ?? "—"}</dd>
                  </div>
                </dl>
                {drift.paper_ahead && (
                  <p className="analytics-note text-critical">
                    The forward run beat the model, which is worse than trailing
                    it: the backtest was pessimistic in a way nobody designed,
                    and that usually means the two are not running the same
                    strategy.
                  </p>
                )}
                <p className="block-note">
                  Tracking error is the headline, not the gap. Two curves can
                  end in the same place having disagreed every session, and that
                  is a broken model rather than a working one.
                </p>
              </>
            )}
          </div>
        </>
      )}
    </div>
  );
}
