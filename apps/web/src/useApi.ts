/**
 * Reading one endpoint — the loading, failed and loaded states in one place.
 *
 * Every screen used to write its own version of this, and most of them dropped
 * the failure: a request that was refused left the panel looking empty, which
 * reads as "there is nothing here" rather than "this could not be read".
 */

import { useCallback, useEffect, useRef, useState } from "react";

export interface Loaded<T> {
  data: T | null;
  /** Why the last read failed, in words. Empty when it did not. */
  error: string;
  loading: boolean;
  reload: () => void;
}

/** The server's own explanation where it gave one. */
export async function failure(response: Response): Promise<string> {
  const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
  return typeof body?.detail === "string"
    ? body.detail
    : `The server answered ${response.status}.`;
}

export const UNREACHABLE = "The server did not answer.";

/**
 * Read `path`, and again every `every` milliseconds when that is given.
 *
 * `path` may be null, for a read that has to wait for something. What was last
 * read stays on screen through a reload and through a failure, so a refresh
 * never blanks the page; `error` says when it is out of date.
 */
export function useApi<T>(path: string | null, every?: number): Loaded<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(path !== null);
  // Only the newest request may write. Two reads can finish out of order, and
  // the older answer must not land on top of the newer one.
  const newest = useRef(0);

  const load = useCallback(async () => {
    if (path === null) return;
    newest.current += 1;
    const mine = newest.current;
    setLoading(true);
    try {
      const response = await fetch(`/api${path}`);
      if (mine !== newest.current) return;
      if (!response.ok) {
        const reason = await failure(response);
        if (mine === newest.current) setError(reason);
        return;
      }
      const body = (await response.json()) as T;
      if (mine !== newest.current) return;
      setData(body);
      setError("");
    } catch {
      if (mine === newest.current) setError(UNREACHABLE);
    } finally {
      if (mine === newest.current) setLoading(false);
    }
  }, [path]);

  useEffect(() => {
    // A different path is a different question: the old answer does not apply.
    setData(null);
    setError("");
    void load();
    const timer = every ? window.setInterval(() => void load(), every) : undefined;
    return () => {
      newest.current += 1;
      if (timer) window.clearInterval(timer);
    };
  }, [load, every]);

  const reload = useCallback(() => void load(), [load]);
  return { data, error, loading, reload };
}
