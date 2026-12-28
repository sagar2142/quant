/**
 * The kill switch — MASTER_PLAN §8, §12.8.
 *
 * On every screen, in the same place. Engaging it takes a typed word and a
 * reason: the word so it cannot be hit by accident, the reason because a halt
 * nobody explained cannot be reviewed afterwards.
 *
 * **The server's refusal is shown.** This button used to send the request and
 * ignore the answer, so a stop that was turned down looked exactly like one
 * that worked. That is the one failure this control must never hide.
 *
 * **There is no release button.** Stopping is safe in every direction;
 * resuming is the last thing between a known-bad state and the market, and it
 * should cost more than a click from the screen that stopped it.
 */

import { useState } from "react";
import { Popover } from "./Popover";

const WORD = "KILL ";

export function StopTrading({
  engaged,
  onStop,
}: {
  engaged: boolean;
  /** Resolves to "" when it worked, or to why it did not. */
  onStop: (reason: string) => Promise<string>;
}) {
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");

  if (engaged) return <span className="stop-done">Trading stopped</span>;

  const ready = typed.startsWith(WORD) && typed.trim().length >= 8;

  const submit = async (close: () => void) => {
    setBusy(true);
    setProblem("");
    const answer = await onStop(typed.slice(WORD.length).trim());
    setBusy(false);
    if (answer) {
      setProblem(answer);
      return;
    }
    setTyped("");
    close();
  };

  return (
    <Popover label="Stop trading" className="stop" button="Stop trading" wide>
      {(close) => (
        <form
          style={{ display: "contents" }}
          onSubmit={(event) => {
            event.preventDefault();
            if (ready && !busy) void submit(close);
          }}
        >
          <h2>Stop all trading</h2>
          <p>
            Blocks every new order until it is released from the terminal. It does not sell
            anything you hold.
          </p>
          <label className="field">
            <span>Type KILL, then the reason</span>
            <input
              autoFocus
              value={typed}
              onChange={(event) => setTyped(event.target.value)}
              placeholder="KILL prices look wrong"
              spellCheck={false}
              autoComplete="off"
            />
          </label>
          {problem && (
            <p className="text-critical" role="alert">
              Trading may still be running. {problem}
            </p>
          )}
          <div className="pop-row end">
            <button type="button" className="ghost" onClick={close}>
              Cancel
            </button>
            <button type="submit" className="danger" disabled={!ready || busy}>
              {busy ? "Stopping…" : "Stop trading"}
            </button>
          </div>
        </form>
      )}
    </Popover>
  );
}
