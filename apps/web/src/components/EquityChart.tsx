/**
 * The value of one or two paper books over time — MASTER_PLAN §12.6.
 *
 * **Dates are spaced by the calendar, not by row.** The run has gaps, and
 * spacing rows evenly would hide them: a fortnight nobody ran would look like
 * an ordinary step from one session to the next.
 *
 * **One axis, in rupees, for both books.** They start from the same amount, so
 * the same scale compares them honestly.
 *
 * SVG rather than canvas because there are dozens of points, not thousands, and
 * SVG follows the theme and the zoom level for free.
 */

import { useEffect, useMemo, useState } from "react";
import { formatDay, formatMoney, formatPercent } from "../format";

export interface EquityPoint {
  session: string;
  value: number;
}

export interface EquitySeries {
  name: string;
  /** A CSS colour, normally one of the `--series` tokens. */
  colour: string;
  points: EquityPoint[];
}

const MARGIN = { top: 12, right: 16, bottom: 26, left: 62 };
const DAY = 86_400_000;

function dayNumber(session: string): number {
  return Math.round(Date.parse(`${session}T00:00:00Z`) / DAY);
}

/** Round steps that cover the range, so the axis reads in whole amounts. */
function ticks(low: number, high: number, count: number): number[] {
  const raw = (high - low) / count;
  if (!(raw > 0)) return [low];
  const size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * size).find((s) => s >= raw) ?? raw;
  const found: number[] = [];
  for (let at = Math.ceil(low / step) * step; at <= high + step * 1e-6; at += step) found.push(at);
  return found;
}

/** "₹11.2 L": an axis needs the size of a number, not its last rupee. */
function lakh(value: number): string {
  return `₹${(value / 1e5).toFixed(1)} L`;
}

export function EquityChart({
  series,
  height = 240,
}: {
  series: EquitySeries[];
  height?: number;
}) {
  //: State rather than a ref, because the plot is not on the page until there
  //: is something to draw, and measuring has to start when it arrives.
  const [box, setBox] = useState<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  const [at, setAt] = useState<number | null>(null);

  useEffect(() => {
    if (!box) return;
    const observer = new ResizeObserver(() => setWidth(box.clientWidth));
    observer.observe(box);
    return () => observer.disconnect();
  }, [box]);

  const drawn = useMemo(() => series.filter((line) => line.points.length > 0), [series]);
  const sessions = useMemo(
    () => [...new Set(drawn.flatMap((line) => line.points.map((p) => p.session)))].sort(),
    [drawn],
  );

  const first = sessions[0];
  const last = sessions[sessions.length - 1];
  if (first === undefined || last === undefined) {
    return <p className="empty">No session has been recorded yet.</p>;
  }

  const values = drawn.flatMap((line) => line.points.map((p) => p.value));
  const low = Math.min(...values);
  const high = Math.max(...values);
  // A flat line still needs a scale to sit in the middle of.
  const room = (high - low) * 0.08 || Math.abs(high) * 0.01 || 1;
  const floor = low - room;
  const ceiling = high + room;

  const plotWidth = Math.max(1, width - MARGIN.left - MARGIN.right);
  const plotHeight = height - MARGIN.top - MARGIN.bottom;
  const start = dayNumber(first);
  const span = Math.max(1, dayNumber(last) - start);
  const x = (session: string) =>
    MARGIN.left + (sessions.length === 1 ? 0.5 : (dayNumber(session) - start) / span) * plotWidth;
  const y = (value: number) =>
    MARGIN.top + (1 - (value - floor) / (ceiling - floor)) * plotHeight;

  // Dates along the bottom: the ends, and what fits between them.
  const slots = Math.max(1, Math.min(6, Math.floor(plotWidth / 110)));
  const stamps = [
    ...new Set(
      Array.from(
        { length: slots + 1 },
        (_, i) => sessions[Math.round((i / slots) * (sessions.length - 1))] ?? first,
      ),
    ),
  ];

  const shown = at === null ? null : (sessions[at] ?? null);

  const nearest = (clientX: number) => {
    const left = box?.getBoundingClientRect().left ?? 0;
    let best = 0;
    sessions.forEach((session, index) => {
      const here = Math.abs(x(session) - (clientX - left));
      if (here < Math.abs(x(sessions[best] ?? first) - (clientX - left))) best = index;
    });
    return best;
  };

  const step = (by: number) =>
    setAt((now) => {
      const from = now ?? sessions.length - 1;
      return Math.min(sessions.length - 1, Math.max(0, from + by));
    });

  const summary = drawn
    .map((line) => {
      const opening = line.points[0];
      const closing = line.points[line.points.length - 1];
      return opening && closing
        ? `${line.name}: ${formatMoney(opening.value, "₹", "indian", 0)} on ${formatDay(opening.session, true)} to ${formatMoney(closing.value, "₹", "indian", 0)} on ${formatDay(closing.session, true)}`
        : "";
    })
    .join(". ");

  return (
    <div>
      {drawn.length > 1 && (
        <div className="legend">
          {drawn.map((line) => (
            <span key={line.name}>
              <span className="legend-key" style={{ background: line.colour }} />
              {line.name}
            </span>
          ))}
        </div>
      )}
      <div
        ref={setBox}
        className="plot"
        tabIndex={0}
        role="img"
        aria-label={`Value by session. ${summary}. Use the left and right arrow keys to read each session.`}
        style={{ height }}
        onMouseMove={(event) => setAt(nearest(event.clientX))}
        onMouseLeave={() => setAt(null)}
        onBlur={() => setAt(null)}
        onKeyDown={(event) => {
          if (event.key === "ArrowLeft") step(-1);
          else if (event.key === "ArrowRight") step(1);
          else if (event.key === "Escape") setAt(null);
          else return;
          event.preventDefault();
        }}
      >
        {width > 0 && (
          <svg width={width} height={height} aria-hidden="true">
            {ticks(floor, ceiling, 4).map((tick) => (
              <g key={tick}>
                <line
                  x1={MARGIN.left}
                  x2={width - MARGIN.right}
                  y1={y(tick)}
                  y2={y(tick)}
                  stroke="var(--chart-grid)"
                />
                <text x={MARGIN.left - 10} y={y(tick) + 4} textAnchor="end">
                  {lakh(tick)}
                </text>
              </g>
            ))}
            {stamps.map((session, index) => (
              <text
                key={session}
                x={x(session)}
                y={height - 6}
                textAnchor={
                  sessions.length === 1
                    ? "middle"
                    : index === 0
                      ? "start"
                      : index === stamps.length - 1
                        ? "end"
                        : "middle"
                }
              >
                {formatDay(session)}
              </text>
            ))}

            {shown && (
              <line
                x1={x(shown)}
                x2={x(shown)}
                y1={MARGIN.top}
                y2={MARGIN.top + plotHeight}
                stroke="var(--chart-crosshair)"
              />
            )}

            {drawn.map((line) => {
              const path = line.points
                .map((p, i) => `${i === 0 ? "M" : "L"}${x(p.session).toFixed(1)},${y(p.value).toFixed(1)}`)
                .join(" ");
              const end = line.points[line.points.length - 1];
              const marked = shown
                ? line.points.find((p) => p.session === shown)
                : end;
              return (
                <g key={line.name}>
                  <path
                    d={path}
                    fill="none"
                    stroke={line.colour}
                    strokeWidth={2}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                  {marked && (
                    <circle
                      cx={x(marked.session)}
                      cy={y(marked.value)}
                      r={4.5}
                      fill={line.colour}
                      stroke="var(--bg-surface)"
                      strokeWidth={2}
                    />
                  )}
                </g>
              );
            })}
          </svg>
        )}
        {shown && (
          <div
            className="plot-tip"
            style={
              x(shown) > width / 2
                ? { right: width - x(shown) + 12 }
                : { left: x(shown) + 12 }
            }
          >
            <b>{formatDay(shown, true)}</b>
            {drawn.map((line) => {
              const point = line.points.find((p) => p.session === shown);
              const opening = line.points[0];
              if (!point || !opening) return null;
              return (
                <div key={line.name}>
                  <span className="legend-key" style={{ background: line.colour }} />
                  <span>{drawn.length > 1 ? line.name : "Value"}</span>
                  <span>
                    {formatMoney(point.value, "₹", "indian", 0)}
                    <span className="text-secondary">
                      {" "}
                      {formatPercent(point.value / opening.value - 1)}
                    </span>
                  </span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
