/**
 * The evening's result in one table — MASTER_PLAN §20.
 *
 * What the algorithm picked, what the AI found out about each, and what the
 * paper account did about it. The rest of the console explains these; this is
 * the part worth reading every day.
 */

import { formatDay, formatPercent, signClass } from "../format";
import { useApi } from "../useApi";
import { AiBadge, AiSummary, useAiCheck, viewOf } from "./AiView";
import type { Order, Plan, Target } from "./NextOrders";
import { Proof } from "./Proof";
import { Badge, Card, ReadState, type Tone } from "./ui";

/** What the paper account did, or will do, about one pick. */
function action(target: Target, orders: Order[]): { word: string; tone: Tone } {
  const mine = orders.filter((order) => order.instrument_id === target.instrument_id);
  const bought = mine.find((order) => order.side === "BUY");
  if (bought?.status === "blocked") return { word: "Refused by a limit", tone: "bad" };
  if (bought?.status === "done") return { word: "Bought", tone: "good" };
  if (bought) return { word: "To buy", tone: "plain" };
  if (target.quantity > 0) return { word: "Held", tone: "plain" };
  return { word: "Too dear for its slice", tone: "warn" };
}

export function Picks({
  onSecurity,
  onOrders,
}: {
  onSecurity: (symbol: string) => void;
  onOrders: () => void;
}) {
  const read = useApi<Plan>("/paper/plan", 5 * 60_000);
  const check = useAiCheck();
  const plan = read.data;

  return (
    <Card
      title="What the algorithm picked"
      aside={
        plan && (
          <>
            Close of {formatDay(plan.session, true)}{" "}
            <button type="button" className="link" onClick={onOrders}>
              Orders
            </button>
          </>
        )
      }
    >
      <ReadState read={read} what="the picks" />
      {plan && (
        <>
          <div className="card-body">
            {check.data && <AiSummary check={check.data} session={plan.session} />}
            {check.error && <p className="prose">The AI check could not be read. {check.error}</p>}
          </div>
          <div className="card-table">
            <table>
              <thead>
                <tr>
                  <th className="num">Rank</th>
                  <th>Share</th>
                  <th className="num">Its rise</th>
                  <th>Paper account</th>
                  <th>AI check</th>
                </tr>
              </thead>
              <tbody>
                {plan.targets.map((target) => {
                  const did = action(target, plan.orders);
                  const share = viewOf(check.data, plan.session, target.instrument_id);
                  return (
                    <tr key={target.instrument_id}>
                      <td className="num">{target.place}</td>
                      <td>
                        <button
                          type="button"
                          className="link"
                          onClick={() => onSecurity(target.symbol)}
                        >
                          {target.symbol}
                        </button>
                      </td>
                      <td className={`num ${signClass(target.past_return)}`}>
                        {formatPercent(target.past_return)}
                      </td>
                      <td>
                        <Badge tone={did.tone}>{did.word}</Badge>
                      </td>
                      <td className="reasons wide">
                        <AiBadge share={share} />
                        {share && (
                          <small>
                            {share.reason}
                            {share.source && ` Source: ${share.source}.`}
                          </small>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="card-body">
            <Proof evidence={plan.evidence} />
          </div>
        </>
      )}
    </Card>
  );
}
