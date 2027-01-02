/**
 * The paper account: a strategy traded forward with simulated money —
 * MASTER_PLAN §M9, §35.
 *
 * **It says "simulated" wherever it says rupees.** These figures come from a
 * notional ten lakh nobody funded. They sit on their own screen, apart from
 * live trading, because the first question anyone asks of a number in rupees
 * is whether it is theirs.
 *
 * Three books run one strategy: every day, once a month, and with the AI's
 * objections. Which earns more after costs is a question with a stated length,
 * so the comparison says how far along it is rather than declaring a leader
 * after a week. The fourth holds the best earnings surprises, and is judged
 * against the average of the shares it chose from.
 */

import { useState } from "react";
import {
  directionGlyph,
  formatDay,
  formatLevel,
  formatMoney,
  formatPercent,
  formatPnL,
  formatPrice,
  plural,
  signClass,
} from "../format";
import type { PaperTab } from "../location";
import { bookName, equityPoints, type CycleRow, type PaperBook, type PaperBooks } from "../overview";
import { useLivePrices } from "../livePrices";
import { useApi } from "../useApi";
import { BacktestCheck } from "./BacktestCheck";
import { EquityChart } from "./EquityChart";
import { NextOrders } from "./NextOrders";
import { Th } from "./Th";
import { Badge, Card, Figure, Meter, Page, ReadState, Tabs, type TabEntry } from "./ui";

export const PAPER_TABS: readonly TabEntry<PaperTab>[] = [
  { id: "overview", label: "Overview", hint: "What each book is worth, and how it got there" },
  { id: "orders", label: "Next orders", hint: "What the algorithm wants bought and sold" },
  { id: "holdings", label: "Holdings", hint: "What the book holds now" },
  { id: "trades", label: "Trades", hint: "Every simulated fill" },
  { id: "check", label: "Backtest check", hint: "Does the simulation match what the backtest promised" },
  { id: "tax", label: "Tax", hint: "What these trades would owe" },
];

const COLOURS: Record<string, string> = {
  main: "var(--series-1)",
  monthly: "var(--series-2)",
  ai: "var(--series-3)",
  earnings: "var(--series-4)",
};

interface Holding {
  instrument_id: string;
  symbol: string;
  quantity: number;
  average_price: number;
  last_price: number;
  market_value: number;
  unrealised_pnl: number;
  weight_pct: number;
  price_date: string | null;
  price_is_old: boolean;
  restricted: boolean;
}

interface Book {
  positions: Holding[];
  cash: number;
  equity: number;
  realised_pnl: number;
  unrealised_pnl: number;
  fees_paid: number;
}

interface Fill {
  session: string;
  symbol: string;
  side: string;
  quantity: string;
  price: string;
  costs: string;
}

interface Tax {
  years: {
    year: string;
    short_term: number;
    long_term: number;
    estimated_tax: number;
    unmatched: number;
  }[];
  lots_held: number;
  turning_long_term: { symbol: string; quantity: number; days_left: number }[];
  short_term_rate: number;
  long_term_rate: number;
  long_term_exempt: number;
}

export interface PaperAccountProps {
  tab: PaperTab;
  onTab: (tab: PaperTab) => void;
  /** Open a security in Research. */
  onSecurity: (symbol: string) => void;
}

export function PaperAccount({ tab, onTab, onSecurity }: PaperAccountProps) {
  const [book, setBook] = useState("main");
  const books = useApi<PaperBooks>("/paper/books", 60_000);
  const names = books.data?.books.map((entry) => entry.book) ?? [];

  return (
    <div className="deskspace">
      <Tabs
        label="Paper account views"
        tabs={PAPER_TABS}
        active={tab}
        onPick={onTab}
        end={
          tab !== "check" && tab !== "orders" && names.length > 1 ? (
            <div className="segmented small" role="group" aria-label="Which book">
              {names.map((name) => (
                <button
                  key={name}
                  type="button"
                  className={book === name ? "on" : ""}
                  aria-pressed={book === name}
                  onClick={() => setBook(name)}
                >
                  {bookName(name)}
                </button>
              ))}
            </div>
          ) : undefined
        }
      />
      <div className="deskspace-body">
        <Page>
          {tab === "overview" && (
            <>
              <ReadState read={books} what="the paper books" />
              {books.data && <OverviewTab books={books.data} book={book} />}
            </>
          )}
          {tab === "orders" && <NextOrders onSecurity={onSecurity} />}
          {tab === "holdings" && <HoldingsTab book={book} onSecurity={onSecurity} />}
          {tab === "trades" && <TradesTab book={book} onSecurity={onSecurity} />}
          {tab === "check" && <BacktestCheck />}
          {tab === "tax" && <TaxTab book={book} />}
        </Page>
      </div>
    </div>
  );
}

function OverviewTab({ books, book }: { books: PaperBooks; book: string }) {
  const chosen = books.books.find((entry) => entry.book === book);
  const detail = useApi<Book>(`/paper/book?book=${book}`);
  const main = useApi<CycleRow[]>("/paper/equity?book=main");
  const monthly = useApi<CycleRow[]>("/paper/equity?book=monthly");
  const checked = useApi<CycleRow[]>("/paper/equity?book=ai");
  const earnings = useApi<CycleRow[]>("/paper/equity?book=earnings");

  if (!chosen) {
    return (
      <p className="empty">
        This book has not traded yet. The evening run starts it, or start one from System, under
        Evening run.
      </p>
    );
  }

  return (
    <>
      <div>
        <div className="hero">
          <span className="hero-value num">{formatMoney(chosen.equity, "₹", "indian", 0)}</span>
          <span className={`hero-change num ${signClass(chosen.last_change)}`}>
            {formatPnL(chosen.last_change)} {directionGlyph(chosen.last_change)}{" "}
            {formatPercent(chosen.last_change_pct)}
            <small> on {formatDay(chosen.last_session)}</small>
          </span>
        </div>
        <p className="prose">
          Simulated money, traded on real NSE closing prices. No order has reached an exchange.
        </p>
      </div>

      {chosen.halted && (
        <p className="ticket-message text-critical" role="alert">
          This book is halted: {chosen.halt_reason}
        </p>
      )}
      {chosen.refused && !chosen.halted && (
        <p className="ticket-message" role="status">
          This book is {formatPercent(chosen.below_best)} from its best. The safety checks refuse
          every order, sales included, until it recovers.
        </p>
      )}

      <Card title={bookName(chosen.book)} aside={<code>{chosen.strategy}</code>}>
        <div className="card-body">
          <ReadState read={detail} what="this book" />
          <dl className="stats">
            <Figure
              label="Since the start"
              value={formatPercent(chosen.growth)}
              note={`${formatDay(chosen.first_session, true)}, ${plural(chosen.cycles, "session")}`}
              tone={signClass(chosen.growth)}
            />
            <Figure
              label="Banked profit"
              value={formatPnL(detail.data?.realised_pnl)}
              note="From shares sold"
              tone={signClass(detail.data?.realised_pnl)}
            />
            <Figure
              label="Open profit"
              value={formatPnL(detail.data?.unrealised_pnl)}
              note="On shares still held"
              tone={signClass(detail.data?.unrealised_pnl)}
            />
            <Figure
              label="Costs paid"
              value={formatMoney(chosen.fees_paid)}
              note="Tax, fees and slippage"
            />
            <Figure
              label="Cash"
              value={formatMoney(detail.data?.cash, "₹", "indian", 0)}
              note={
                detail.data && detail.data.equity > 0
                  ? `${formatLevel(detail.data.cash / detail.data.equity)} of the book`
                  : undefined
              }
            />
          </dl>
        </div>
      </Card>

      {chosen.against_list && <AgainstList span={chosen.against_list} />}

      <Card title="Value over time" aside="Close of each session traded">
        <div className="card-body">
          <EquityChart
            height={280}
            series={[
              { name: bookName("main"), colour: "var(--series-1)", points: equityPoints(main.data) },
              {
                name: bookName("monthly"),
                colour: "var(--series-2)",
                points: equityPoints(monthly.data),
              },
              { name: bookName("ai"), colour: "var(--series-3)", points: equityPoints(checked.data) },
              {
                name: bookName("earnings"),
                colour: "var(--series-4)",
                points: equityPoints(earnings.data),
              },
            ]}
          />
          <p className="prose">
            Dates are spaced by the calendar. A long straight stretch is a period when no session
            was simulated.
          </p>
        </div>
      </Card>

      {books.books.length > 1 && <Comparison books={books} />}
    </>
  );
}

/** The earnings book beside the average of its list, which is what judges it. */
function AgainstList({ span }: { span: NonNullable<PaperBook["against_list"]> }) {
  const ahead = span.account - span.average;
  return (
    <Card title="Against the shares it chose from" aside={`Since ${formatDay(span.since, true)}`}>
      <div className="card-body">
        <dl className="stats">
          <Figure
            label="This book"
            value={formatPercent(span.account)}
            note="All costs, the first evening's included"
            tone={signClass(span.account)}
          />
          <Figure
            label="Average of the 200"
            value={formatPercent(span.average)}
            note="All of them in equal amounts, no costs"
            tone={signClass(span.average)}
          />
          <Figure
            label="Difference"
            value={formatPercent(ahead)}
            note={ahead > 0 ? "Ahead" : "Not ahead"}
            tone={signClass(ahead)}
          />
        </dl>
        <p className="prose">
          It holds the fifth of the 200 most traded shares whose earnings grew most on a year
          before, and chooses again every 21 sessions. In its last test year it was 0.6% ahead,
          which cannot be told from luck. Telling skill from luck here takes years, not months.
        </p>
      </div>
    </Card>
  );
}

function Comparison({ books }: { books: PaperBooks }) {
  const enough = books.shared_sessions >= books.sessions_to_conclude;
  return (
    <Card title="The books compared">
      <div className="card-body">
        <p className="prose">
          The daily book buys what has risen most and adjusts every session. The monthly one does
          the same once a month, to find out whether trading less keeps more after costs. The
          AI-checked one trades daily and does not buy what the AI says to avoid, to find out
          whether its objections help. The earnings one goes by company results instead of past
          prices. Only sessions all of them traded are counted.
        </p>
        <Meter value={books.shared_sessions} of={books.sessions_to_conclude}>
          {books.shared_sessions} of {books.sessions_to_conclude} shared sessions.{" "}
          {enough ? "Long enough to compare." : "Too early to compare."}
        </Meter>
      </div>
      {books.books.some((entry) => entry.shared) && (
        <div className="card-table">
          <table>
            <thead>
              <tr>
                <th>Book</th>
                <th className="num">Growth</th>
                <th className="num">Worst fall</th>
                <th className="num">Costs</th>
              </tr>
            </thead>
            <tbody>
              {books.books.map((entry) => (
                <ComparisonRow key={entry.book} entry={entry} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

function ComparisonRow({ entry }: { entry: PaperBook }) {
  return (
    <tr>
      <td>
        <span className="legend">
          <span>
            <span className="legend-key" style={{ background: COLOURS[entry.book] }} />
            {bookName(entry.book)}
          </span>
        </span>
      </td>
      <td className={`num ${signClass(entry.shared?.growth)}`}>
        {formatPercent(entry.shared?.growth)}
      </td>
      <td className={`num ${signClass(entry.shared?.worst_fall)}`}>
        {formatPercent(entry.shared?.worst_fall)}
      </td>
      <td className="num">{formatMoney(entry.shared?.fees)}</td>
    </tr>
  );
}

/** A symbol that opens its own analysis. */
function SymbolLink({ symbol, onOpen }: { symbol: string; onOpen: (symbol: string) => void }) {
  return (
    <button type="button" className="link" onClick={() => onOpen(symbol)}>
      {symbol}
    </button>
  );
}

function HoldingsTab({ book, onSecurity }: { book: string; onSecurity: (s: string) => void }) {
  const read = useApi<Book>(`/paper/book?book=${book}`);
  const held = read.data;
  const rows = [...(held?.positions ?? [])].sort((a, b) => b.market_value - a.market_value);
  const live = useLivePrices(rows.map((row) => row.symbol));
  // Only while the market is moving: afterwards the closing price is the price,
  // and a second total beside it would be the same figure twice.
  const worthNow =
    held && live.moving
      ? rows.reduce(
          (sum, row) => sum + row.quantity * (live.prices[row.symbol]?.price ?? row.last_price),
          held.cash,
        )
      : null;

  return (
    <>
      <ReadState read={read} what="the holdings" />
      {held && (
        <Card
          title={bookName(book)}
          aside={
            worthNow === null
              ? `${plural(rows.length, "holding")}, simulated`
              : `Worth ${formatMoney(worthNow, "₹", "indian", 0)} now, simulated`
          }
        >
          <div className="card-table">
            <table>
              <thead>
                <tr>
                  <Th>symbol</Th>
                  <Th className="num">qty</Th>
                  <Th className="num">avg</Th>
                  <Th className="num">last</Th>
                  <th className="num">Now</th>
                  <th className="num">Value</th>
                  <th className="num">Share of book</th>
                  <Th className="num">unrealised</Th>
                  <th className="num">Gain</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.instrument_id}>
                    <td>
                      <SymbolLink symbol={row.symbol} onOpen={onSecurity} />
                      <PriceNote row={row} />
                    </td>
                    <td className="num">{row.quantity.toLocaleString("en-IN")}</td>
                    <td className="num">{formatPrice(row.average_price)}</td>
                    <td className="num">{formatPrice(row.last_price)}</td>
                    <td className={`num ${signClass(live.prices[row.symbol]?.change_pct)}`}>
                      {formatPrice(live.prices[row.symbol]?.price)}
                    </td>
                    <td className="num">{formatMoney(row.market_value, "₹", "indian", 0)}</td>
                    <td className="num">{formatLevel(row.weight_pct)}</td>
                    <td className={`num ${signClass(row.unrealised_pnl)}`}>
                      {formatPnL(row.unrealised_pnl)}
                    </td>
                    <td className={`num ${signClass(row.unrealised_pnl)}`}>
                      {formatPercent(
                        row.average_price > 0 ? row.last_price / row.average_price - 1 : null,
                      )}
                    </td>
                  </tr>
                ))}
                {rows.length === 0 && (
                  <tr>
                    <td colSpan={9} className="empty">
                      This book holds only cash.
                    </td>
                  </tr>
                )}
              </tbody>
              <tfoot>
                <tr>
                  <td colSpan={5}>Cash</td>
                  <td className="num">{formatMoney(held.cash, "₹", "indian", 0)}</td>
                  <td className="num">
                    {formatLevel(held.equity > 0 ? held.cash / held.equity : null)}
                  </td>
                  <td colSpan={2} />
                </tr>
                <tr>
                  <td colSpan={5}>Total</td>
                  <td className="num">{formatMoney(held.equity, "₹", "indian", 0)}</td>
                  <td className="num">{formatLevel(1)}</td>
                  <td className={`num ${signClass(held.unrealised_pnl)}`}>
                    {formatPnL(held.unrealised_pnl)}
                  </td>
                  <td />
                </tr>
              </tfoot>
            </table>
          </div>
          <div className="card-body">
            <p className="prose">
              Value and profit are at the last close.{" "}
              {live.label && `Now: ${live.label.charAt(0).toLowerCase()}${live.label.slice(1)}.`}
            </p>
          </div>
        </Card>
      )}
    </>
  );
}

/** What is unusual about a holding's price, if anything. */
function PriceNote({ row }: { row: Holding }) {
  if (row.price_is_old) {
    return (
      <>
        {" "}
        <Badge tone="warn">
          {row.price_date ? `No price since ${formatDay(row.price_date)}` : "No price"}
        </Badge>
      </>
    );
  }
  if (!row.restricted) return null;
  return (
    <>
      {" "}
      <span title="NSE has limited it to trade-for-trade. It can be sold, and is not bought.">
        <Badge tone="warn">Restricted</Badge>
      </span>
    </>
  );
}

function TradesTab({ book, onSecurity }: { book: string; onSecurity: (s: string) => void }) {
  const read = useApi<Fill[]>(`/paper/fills?book=${book}`);
  const [filter, setFilter] = useState("");
  const wanted = filter.trim().toUpperCase();
  // Newest first: a list of trades is read from the top.
  const rows = [...(read.data ?? [])]
    .reverse()
    .filter((fill) => !wanted || fill.symbol.includes(wanted));

  return (
    <>
      <ReadState read={read} what="the trades" />
      {read.data && (
        <Card
          title={`${bookName(book)} trades`}
          aside={
            <input
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
              placeholder="Filter by symbol"
              aria-label="Filter by symbol"
              spellCheck={false}
            />
          }
        >
          <div className="card-table">
            <table>
              <thead>
                <tr>
                  <th>Session</th>
                  <Th>symbol</Th>
                  <Th>side</Th>
                  <Th className="num">qty</Th>
                  <Th className="num">price</Th>
                  <th className="num">Value</th>
                  <Th className="num">costs</Th>
                </tr>
              </thead>
              <tbody>
                {rows.map((fill, index) => (
                  <tr key={`${fill.session}-${fill.symbol}-${fill.side}-${index}`}>
                    <td>{formatDay(fill.session, true)}</td>
                    <td>
                      <SymbolLink symbol={fill.symbol} onOpen={onSecurity} />
                    </td>
                    <td>{fill.side === "SELL" ? "Sell" : "Buy"}</td>
                    <td className="num">{Number(fill.quantity).toLocaleString("en-IN")}</td>
                    <td className="num">{formatPrice(Number(fill.price))}</td>
                    <td className="num">
                      {formatMoney(Number(fill.quantity) * Number(fill.price), "₹", "indian", 0)}
                    </td>
                    <td className="num">{formatMoney(Number(fill.costs))}</td>
                  </tr>
                ))}
                {rows.length === 0 && (
                  <tr>
                    <td colSpan={7} className="empty">
                      {wanted ? `No trade in a symbol containing ${wanted}.` : "No trades yet."}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}

function TaxTab({ book }: { book: string }) {
  const read = useApi<Tax>(`/paper/tax?book=${book}`);
  const tax = read.data;
  return (
    <>
      <ReadState read={read} what="the tax estimate" />
      {tax && (
        <>
          <Card title="If these had been real trades" aside="Estimate, before cess and surcharge">
            <div className="card-table">
              <table>
                <thead>
                  <tr>
                    <th>Financial year</th>
                    <th className="num">Short-term gain</th>
                    <th className="num">Long-term gain</th>
                    <th className="num">Estimated tax</th>
                    <th className="num">Shares sold with no matching buy</th>
                  </tr>
                </thead>
                <tbody>
                  {tax.years.map((year) => (
                    <tr key={year.year}>
                      <td>{year.year}</td>
                      <td className={`num ${signClass(year.short_term)}`}>
                        {formatPnL(year.short_term)}
                      </td>
                      <td className={`num ${signClass(year.long_term)}`}>
                        {formatPnL(year.long_term)}
                      </td>
                      <td className="num">{formatMoney(year.estimated_tax)}</td>
                      <td className="num">{year.unmatched}</td>
                    </tr>
                  ))}
                  {tax.years.length === 0 && (
                    <tr>
                      <td colSpan={5} className="empty">
                        Nothing has been sold, so nothing would be owed.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            <div className="card-body">
              <p className="prose">
                Shares held a year or less are taxed at {formatLevel(tax.short_term_rate, 0)} of the
                gain. Longer holdings are taxed at {formatLevel(tax.long_term_rate)} above{" "}
                {formatMoney(tax.long_term_exempt, "₹", "indian", 0)} a year. The oldest shares are
                treated as sold first. This is an estimate for comparing strategies, not advice.
              </p>
            </div>
          </Card>

          <Card title="Shares about to turn long-term" aside={plural(tax.lots_held, "lot") + " held"}>
            {tax.turning_long_term.length === 0 ? (
              <p className="empty">None soon. Selling any of them now is a short-term gain.</p>
            ) : (
              <div className="card-table">
                <table>
                  <thead>
                    <tr>
                      <Th>symbol</Th>
                      <Th className="num">qty</Th>
                      <th className="num">Days left</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tax.turning_long_term.map((lot) => (
                      <tr key={`${lot.symbol}-${lot.days_left}`}>
                        <td>{lot.symbol}</td>
                        <td className="num">{lot.quantity.toLocaleString("en-IN")}</td>
                        <td className="num">{lot.days_left}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </>
      )}
    </>
  );
}
