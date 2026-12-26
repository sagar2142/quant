/**
 * The security search in the header — MASTER_PLAN §12.9.
 *
 * One symbol and one exchange, held by the shell and shared by every screen,
 * so a chart, its analysis and an order ticket cannot be about three different
 * securities.
 *
 * **The exchange is chosen here too, before the name.** A symbol can exist on
 * one exchange and not the other, and the same company trades at different
 * prices on each.
 *
 * **Ranked by how much of it trades**, which the server does. The name wanted
 * is nearly always one that can actually be bought.
 */

import { useEffect, useRef, useState } from "react";
import { useApi } from "../useApi";
import { Icon } from "./Icon";
import { Badge } from "./ui";

interface Match {
  symbol: string;
  adv: number;
  bars: number;
}

export interface Venue {
  venue: string;
  sessions: number;
  first: string | null;
  last: string | null;
}

/** Daily traded value in crore or lakh rupees. */
function liquidity(adv: number): string {
  if (adv >= 1e7) return `₹${(adv / 1e7).toFixed(1)} Cr a day`;
  if (adv >= 1e5) return `₹${(adv / 1e5).toFixed(1)} L a day`;
  return `₹${adv.toFixed(0)} a day`;
}

export interface FinderProps {
  symbol: string;
  venue: string;
  onSymbol: (symbol: string) => void;
  onVenue: (venue: string) => void;
}

export function Finder({ symbol, venue, onSymbol, onVenue }: FinderProps) {
  const [typing, setTyping] = useState("");
  const [matches, setMatches] = useState<Match[]>([]);
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(0);
  const [hasOptions, setHasOptions] = useState(false);
  const venues = useApi<Venue[]>("/venues").data ?? [];
  const box = useRef<HTMLDivElement | null>(null);
  const input = useRef<HTMLInputElement | null>(null);

  //: Ctrl+K from anywhere. Listens on the document this is rendered into,
  //: which for a detached window is not the main one.
  useEffect(() => {
    const page = input.current?.ownerDocument;
    if (!page) return;
    const shortcut = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        input.current?.focus();
      }
    };
    const away = (event: MouseEvent) => {
      if (box.current && !box.current.contains(event.target as Node)) setOpen(false);
    };
    page.addEventListener("keydown", shortcut);
    page.addEventListener("mousedown", away);
    return () => {
      page.removeEventListener("keydown", shortcut);
      page.removeEventListener("mousedown", away);
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    // A pause after each keystroke, so typing a name is one request, not six.
    const timer = setTimeout(() => {
      fetch(`/api/symbols?q=${encodeURIComponent(typing)}&venue=${encodeURIComponent(venue)}`)
        .then((r) => (r.ok ? r.json() : []))
        .then((rows) => {
          if (cancelled) return;
          setMatches(Array.isArray(rows) ? rows.slice(0, 10) : []);
          setHighlight(0);
        })
        .catch(() => !cancelled && setMatches([]));
    }, 130);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [typing, venue, open]);

  //: Whether the current name has listed options. Only about 216 of three
  //: thousand do, and knowing before looking for a chain saves the trip.
  useEffect(() => {
    setHasOptions(false);
    if (!symbol) return;
    let cancelled = false;
    fetch(`/api/options/underlyings?q=${encodeURIComponent(symbol)}`)
      .then((r) => (r.ok ? r.json() : []))
      .then((rows: string[]) => {
        if (!cancelled) setHasOptions(Array.isArray(rows) && rows.includes(symbol));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [symbol]);

  const commit = (picked: string) => {
    onSymbol(picked.toUpperCase());
    setTyping("");
    setOpen(false);
    input.current?.blur();
  };

  return (
    <div className="finder" ref={box}>
      <div className="finder-field">
        <Icon name="search" />
        <input
          ref={input}
          value={open ? typing : symbol}
          placeholder={symbol && open ? symbol : "Find a security"}
          spellCheck={false}
          autoComplete="off"
          role="combobox"
          aria-expanded={open}
          aria-controls="finder-matches"
          aria-label="Find a security"
          onFocus={() => {
            setOpen(true);
            setTyping("");
          }}
          onChange={(event) => setTyping(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown") {
              event.preventDefault();
              setHighlight((h) => Math.min(h + 1, matches.length - 1));
            } else if (event.key === "ArrowUp") {
              event.preventDefault();
              setHighlight((h) => Math.max(h - 1, 0));
            } else if (event.key === "Enter") {
              const chosen = matches[highlight];
              if (chosen) commit(chosen.symbol);
              else if (typing.trim()) commit(typing.trim());
            } else if (event.key === "Escape" || event.key === "Tab") {
              setOpen(false);
              if (event.key === "Escape") input.current?.blur();
            }
          }}
        />
        <kbd>Ctrl K</kbd>
        {open && (
          <ul className="search-menu" id="finder-matches" role="listbox">
            {matches.map((match, index) => (
              <li key={match.symbol} role="option" aria-selected={index === highlight}>
                <button
                  type="button"
                  tabIndex={-1}
                  className={index === highlight ? "on" : ""}
                  onMouseEnter={() => setHighlight(index)}
                  onClick={() => commit(match.symbol)}
                >
                  <b>{match.symbol}</b>
                  <span className="muted">{liquidity(match.adv)}</span>
                </button>
              </li>
            ))}
            {matches.length === 0 && (
              <li className="search-empty">
                {typing ? `Nothing on ${venue} starts with ${typing.toUpperCase()}` : "Type a symbol"}
              </li>
            )}
          </ul>
        )}
      </div>

      {hasOptions && (
        <span className="finder-tag" title={`${symbol} has listed options`}>
          <Badge>F&amp;O</Badge>
        </span>
      )}

      {venues.length > 1 && (
        <div className="segmented small">
          {venues.map((entry) => (
            <button
              key={entry.venue}
              type="button"
              className={venue === entry.venue ? "on" : ""}
              onClick={() => onVenue(entry.venue)}
              title={`${entry.sessions.toLocaleString("en-IN")} sessions, ${entry.first} to ${entry.last}`}
            >
              {entry.venue}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
