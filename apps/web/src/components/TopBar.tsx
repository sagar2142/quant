/**
 * The bar across the top: where you are, what you are looking at, whose money
 * it is, and how to stop — MASTER_PLAN §12.7.
 */

import type { ReactNode } from "react";
import {
  directionGlyph,
  formatLevel,
  formatPercent,
  formatPnL,
  signClass,
} from "../format";
import type { Theme, ThemeChoice } from "../theme";
import type { Vitals } from "../vitals";
import { Icon } from "./Icon";
import { Popover } from "./Popover";
import { StopTrading } from "./StopTrading";

/**
 * Whose money the console is acting on.
 *
 * Live mode without a connected broker gets its own wording. "Live" on its own
 * would claim orders can reach an exchange, and they cannot.
 */
function MoneyBadge({ vitals }: { vitals: Vitals }) {
  if (!vitals.known) return null;
  if (vitals.environment !== "live")
    return (
      <span className="money-badge" title="Orders are simulated. Nothing reaches an exchange.">
        Paper money
      </span>
    );
  if (!vitals.accountConnected)
    return (
      <span
        className="money-badge waiting"
        title="The system is set to live, but no broker account answers, so no order can be sent."
      >
        Live<span className="roomy"> mode</span>, no broker
      </span>
    );
  return (
    <span className="money-badge live" title="Real orders, real money.">
      Real money
    </span>
  );
}

function Display({ theme }: { theme: Theme }) {
  const choices: { id: ThemeChoice; label: string }[] = [
    { id: "system", label: "Automatic" },
    { id: "light", label: "Light" },
    { id: "dark", label: "Dark" },
  ];
  return (
    <Popover label="Display" className="icon-button" button={<Icon name="sun" />}>
      {() => (
        <>
          <h2>Display</h2>
          <div className="segmented" role="group" aria-label="Theme">
            {choices.map((entry) => (
              <button
                key={entry.id}
                type="button"
                className={theme.choice === entry.id ? "on" : ""}
                aria-pressed={theme.choice === entry.id}
                onClick={() => theme.setChoice(entry.id)}
              >
                {entry.label}
              </button>
            ))}
          </div>
          <label>
            <input
              type="checkbox"
              checked={theme.colourblind}
              onChange={(event) => theme.setColourblind(event.target.checked)}
            />
            Blue and orange instead of green and red
          </label>
        </>
      )}
    </Popover>
  );
}

export interface TopBarProps {
  title: string;
  vitals: Vitals;
  theme: Theme;
  onStop: (reason: string) => Promise<string>;
  /** The security search. */
  finder: ReactNode;
  /** The menu of windows. */
  windows: ReactNode;
}

export function TopBar({ title, vitals, theme, onStop, finder, windows }: TopBarProps) {
  return (
    <header className="topbar">
      <h1>{title}</h1>
      {finder}
      <div className="topbar-end">
        <MoneyBadge vitals={vitals} />
        {windows}
        <Display theme={theme} />
        <StopTrading engaged={vitals.killEngaged} onStop={onStop} />
      </div>
    </header>
  );
}

/** The two states that must not be missed, whatever screen is open. */
export function Banners({
  vitals,
  onStop,
  onShowLimits,
}: {
  vitals: Vitals;
  onStop: (reason: string) => Promise<string>;
  onShowLimits: () => void;
}) {
  return (
    <>
      {vitals.killEngaged && (
        <div className="banner halted" role="alert">
          <strong>Trading is stopped{vitals.killReason ? `: ${vitals.killReason}` : ""}.</strong>
          <span>
            {vitals.killSaved
              ? "No order leaves until it is released from the terminal."
              : "It could not be saved, so restarting the server would undo it. Start the database, then save it."}
          </span>
          {!vitals.killSaved && (
            <button
              type="button"
              className="link"
              style={{ color: "inherit" }}
              onClick={() => void onStop(vitals.killReason)}
            >
              Save it
            </button>
          )}
          <button
            type="button"
            className="link"
            style={{ color: "inherit" }}
            onClick={onShowLimits}
          >
            How to release it
          </button>
        </div>
      )}
      {!vitals.online && (
        <div className="banner offline" role="alert">
          <strong>The server is not answering.</strong>
          <span>
            Figures on screen are from the last answer. If it does not come back, start it again
            with <code>.\dev.ps1</code>.
          </span>
        </div>
      )}
    </>
  );
}

/** The broker account's day. Shown only when an account was actually read. */
export function AccountStrip({ vitals }: { vitals: Vitals }) {
  if (!vitals.accountConnected) return null;
  const rungs = vitals.ladderRungs;
  // Rungs are negative and so is the drawdown: this reads "deeper than".
  const engaged =
    vitals.drawdown === null ? 0 : rungs.filter((rung) => Number(vitals.drawdown) <= rung).length;
  return (
    <div className="account-strip num">
      <span>
        <span>Today</span>
        <b className={signClass(vitals.dayPnl)}>
          {formatPnL(vitals.dayPnl)} {directionGlyph(vitals.dayPnl)} {formatPercent(vitals.dayPnlPct)}
        </b>
      </span>
      <span title={`${engaged} of ${rungs.length} loss limits reached`}>
        <span>Below peak</span>
        <b className={signClass(vitals.drawdown)}>{formatPercent(vitals.drawdown)}</b>
        <span className="ladder" aria-hidden="true">
          {rungs.map((rung, index) => (
            <span key={rung} className={index < engaged ? "rung rung-on" : "rung"} />
          ))}
        </span>
      </span>
      <span>
        <span>Risk used</span>
        <b>{formatLevel(vitals.riskUtilisation)}</b>
      </span>
    </div>
  );
}
