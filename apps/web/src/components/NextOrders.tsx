/**
 * The orders the algorithm wants placed — MASTER_PLAN §20.
 *
 * It decides after the close, so a person following it places these the next
 * morning. They are the evening run's own orders, risk checks included, worked
 * out on a copy of an account and thrown away.
 *
 * **There is no send button here.** This is a list to read. Orders are written
 * on the Live trading screen, one at a time, behind its own checks.
 */

import { useState } from "react";
import {
  directionGlyph,
  formatDay,
  formatLevel,
  formatMoney,
  formatPercent,
  formatPrice,
  plural,
  signClass,
} from "../format";
import { useLivePrices, type LivePrices } from "../livePrices";
import { useApi } from "../useApi";
import { AiBadge, useAiCheck, viewOf } from "./AiView";
import { Proof, type Evidence } from "./Proof";
import { Badge, Card, Figure, ReadState, type Tone } from "./ui";

export interface Order {
  instrument_id: string;
  symbol: string;
  side: "BUY" | "SELL";
  quantity: number;
  /** The close it was decided on. */
  close: number;
  /** What the simulation pays, a little worse than the close. */
  price: number;
  value: number;
  costs: number;
  status: "done" | "ready" | "blocked";
  reasons: string[];
}

export interface Target {
  instrument_id: string;
  symbol: string;
  place: number;
  past_return: number;
  weight: number;
  quantity: number;
  results_in_days: number | null;
}

export interface Plan {
  session: string;
  start: "paper" | "cash";
  capital: number;
  orders: Order[];
  targets: Target[];
  cash_after: number;
  costs: number;
  considered: number;
  places: number;
  lookback: number;
  skip: number;
  evidence: Evidence;
}

const STATUSES: Record<Order["status"], { word: string; tone: Tone }> = {
  done: { word: "Done in simulation", tone: "good" },
  ready: { word: "To place", tone: "plain" },
  blocked: { word: "Refused", tone: "bad" },
};

const SMALLEST = 10_000;
const LARGEST = 100_000_000;

export function NextOrders({ onSecurity }: { onSecurity: (symbol: string) => void }) {
  const [start, setStart] = useState<Plan["start"]>("paper");
  //: What is in the box, and what was last asked for. Apart, so a half-typed
  //: amount is not sent off as somebody's whole account.
  const [typed, setTyped] = useState("1000000");
  const [capital, setCapital] = useState(1_000_000);
  const read = useApi<Plan>(
    start === "paper" ? "/paper/plan" : `/paper/plan?start=cash&capital=${capital}`,
  );
  const plan = read.data;
  const live = useLivePrices(
    plan ? [...plan.orders, ...plan.targets].map((row) => row.symbol) : [],
  );

  const amount = Number(typed.replace(/[,\s₹]/g, ""));
  const usable = Number.isInteger(amount) && amount >= SMALLEST && amount <= LARGEST;

  return (
    <>
      <Card title="Whose orders">
        <div className="card-body">
          <div className="actions">
            <div className="segmented" role="group" aria-label="Which account to start from">
              <button
                type="button"
                className={start === "paper" ? "on" : ""}
                aria-pressed={start === "paper"}
                onClick={() => setStart("paper")}
              >
                The paper account
              </button>
              <button
                type="button"
                className={start === "cash" ? "on" : ""}
                aria-pressed={start === "cash"}
                onClick={() => setStart("cash")}
              >
                Starting from cash
              </button>
            </div>
            {start === "cash" && (
              <form
                className="amount-form"
                onSubmit={(event) => {
                  event.preventDefault();
                  if (usable) setCapital(amount);
                }}
              >
                <label>
                  Amount in rupees
                  <input
                    value={typed}
                    inputMode="numeric"
                    aria-invalid={!usable}
                    onChange={(event) => setTyped(event.target.value)}
                  />
                </label>
                <button type="submit" className="ghost" disabled={!usable || amount === capital}>
                  Work it out
                </button>
              </form>
            )}
          </div>
          {start === "cash" && !usable && (
            <p className="prose" role="status">
              Enter a whole amount from {formatMoney(SMALLEST, "₹", "indian", 0)} to{" "}
              {formatMoney(LARGEST, "₹", "indian", 0)}.
            </p>
          )}
          <p className="prose">
            A list to read. Nothing on this page places an order.
          </p>
          {plan && <Proof evidence={plan.evidence} />}
        </div>
      </Card>

      <ReadState read={read} what="the orders" />
      {plan && (
        <>
          <Orders plan={plan} live={live} onSecurity={onSecurity} />
          <Targets plan={plan} live={live} onSecurity={onSecurity} />
        </>
      )}
    </>
  );
}

interface SectionProps {
  plan: Plan;
  live: LivePrices;
  onSecurity: (symbol: string) => void;
}

function Orders({ plan, live, onSecurity }: SectionProps) {
  const decided = `Decided at the close of ${formatDay(plan.session, true)}`;
  if (plan.orders.length === 0) {
    return (
      <Card title="No orders" aside={decided}>
        <p className="empty">The account already holds what the algorithm wants.</p>
      </Card>
    );
  }
  return (
    <Card title={plural(plan.orders.length, "order")} aside={decided}>
      <div className="card-table">
        <table>
          <thead>
            <tr>
              <th>Order</th>
              <th>Share</th>
              <th className="num">Quantity</th>
              <th className="num">Close</th>
              <th className="num">Now</th>
              <th className="num">Moved</th>
              <th className="num">Value</th>
              <th className="num">Costs</th>
              <th>State</th>
            </tr>
          </thead>
          <tbody>
            {plan.orders.map((order) => (
              <OrderRow
                key={`${order.instrument_id}-${order.status}-${order.side}`}
                order={order}
                now={live.prices[order.symbol]?.price ?? null}
                onSecurity={onSecurity}
              />
            ))}
          </tbody>
        </table>
      </div>
      <div className="card-body">
        <dl className="stats">
          <Figure label="Costs" value={formatMoney(plan.costs)} note="Tax and fees" />
          <Figure
            label="Cash left"
            value={formatMoney(plan.cash_after, "₹", "indian", 0)}
            note={`${formatLevel(plan.cash_after / plan.capital)} of the account`}
          />
          <Figure
            label="Account"
            value={formatMoney(plan.capital, "₹", "indian", 0)}
            note={plan.start === "paper" ? "Simulated" : "The amount you entered"}
          />
        </dl>
        <p className="prose">
          {live.label && `${live.label}. `}“Moved” is how far the price has gone since the close
          the order was decided on. Value allows for a slightly worse price than that close.
        </p>
      </div>
    </Card>
  );
}

function OrderRow({
  order,
  now,
  onSecurity,
}: {
  order: Order;
  now: number | null;
  onSecurity: (symbol: string) => void;
}) {
  const moved = now === null ? null : now / order.close - 1;
  const status = STATUSES[order.status];
  return (
    <tr>
      <td>{order.side === "BUY" ? "Buy" : "Sell"}</td>
      <td>
        <button type="button" className="link" onClick={() => onSecurity(order.symbol)}>
          {order.symbol}
        </button>
      </td>
      <td className="num">{order.quantity.toLocaleString("en-IN")}</td>
      <td className="num">{formatPrice(order.close)}</td>
      <td className="num">{formatPrice(now)}</td>
      <td className={`num ${signClass(moved)}`}>
        {formatPercent(moved)} {directionGlyph(moved)}
      </td>
      <td className="num">{formatMoney(order.value, "₹", "indian", 0)}</td>
      <td className="num">{formatMoney(order.status === "blocked" ? null : order.costs)}</td>
      <td className="reasons">
        <Badge tone={status.tone}>{status.word}</Badge>
        {order.reasons.length > 0 && <small>{order.reasons.join(". ")}</small>}
      </td>
    </tr>
  );
}

function Targets({ plan, live, onSecurity }: SectionProps) {
  const days = plan.lookback - plan.skip;
  const check = useAiCheck();
  return (
    <Card title="What it wants to hold" aside={plural(plan.targets.length, "share")}>
      <div className="card-body">
        <p className="prose">
          The {plan.places} strongest of {plan.considered} ranked shares, by their rise over about{" "}
          {days} sessions. A share too dear for its slice of the account shows a quantity of 0.
        </p>
      </div>
      <div className="card-table">
        <table>
          <thead>
            <tr>
              <th className="num">Rank</th>
              <th>Share</th>
              <th className="num">Its rise</th>
              <th className="num">Slice</th>
              <th className="num">Holds after</th>
              <th className="num">Now</th>
              <th className="num">Today</th>
              <th className="num">Results in</th>
              <th>AI check</th>
            </tr>
          </thead>
          <tbody>
            {plan.targets.map((row) => {
              const now = live.prices[row.symbol];
              return (
                <tr key={row.instrument_id}>
                  <td className="num">{row.place}</td>
                  <td>
                    <button type="button" className="link" onClick={() => onSecurity(row.symbol)}>
                      {row.symbol}
                    </button>
                  </td>
                  <td className={`num ${signClass(row.past_return)}`}>
                    {formatPercent(row.past_return)}
                  </td>
                  <td className="num">{formatLevel(row.weight, 0)}</td>
                  <td className="num">{row.quantity.toLocaleString("en-IN")}</td>
                  <td className="num">{formatPrice(now?.price)}</td>
                  <td className={`num ${signClass(now?.change_pct)}`}>
                    {formatPercent(now?.change_pct)}
                  </td>
                  <td className="num">
                    {row.results_in_days === null ? "—" : plural(row.results_in_days, "day")}
                  </td>
                  <td>
                    <AiBadge share={viewOf(check.data, plan.session, row.instrument_id)} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
