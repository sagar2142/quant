/**
 * Light, dark, or whatever the computer is set to — MASTER_PLAN §12.2.
 *
 * The first paint is handled by `public/theme.js`, which runs before this
 * bundle loads. This module owns every change after that, and tells the canvas
 * charts to redraw: a canvas holds pixels, so it cannot follow a CSS variable
 * the way everything else on the page does.
 */

import { useCallback, useEffect, useState } from "react";

export type ThemeChoice = "system" | "light" | "dark";

const THEME_KEY = "neutron.theme";
const COLOURBLIND_KEY = "neutron.colourblind";

/** Storage that may refuse. Losing a preference is harmless; crashing is not. */
function read(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* see above */
  }
}

function resolve(choice: ThemeChoice): "light" | "dark" {
  if (choice !== "system") return choice;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export interface Theme {
  choice: ThemeChoice;
  setChoice: (choice: ThemeChoice) => void;
  colourblind: boolean;
  setColourblind: (on: boolean) => void;
}

/** The theme settings. Used once, by the shell. */
export function useTheme(): Theme {
  const [choice, setChoiceState] = useState<ThemeChoice>(() => {
    const saved = read(THEME_KEY);
    return saved === "light" || saved === "dark" ? saved : "system";
  });
  const [colourblind, setColourblindState] = useState(() => read(COLOURBLIND_KEY) === "1");

  useEffect(() => {
    const root = document.documentElement;
    const apply = () => root.setAttribute("data-theme", resolve(choice));
    apply();
    if (choice !== "system") return;
    // Follows the computer while the choice is "system", so an evening switch
    // to dark reaches an already open console.
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    query.addEventListener("change", apply);
    return () => query.removeEventListener("change", apply);
  }, [choice]);

  useEffect(() => {
    const root = document.documentElement;
    if (colourblind) root.setAttribute("data-colourblind", "true");
    else root.removeAttribute("data-colourblind");
  }, [colourblind]);

  const setChoice = useCallback((next: ThemeChoice) => {
    write(THEME_KEY, next);
    setChoiceState(next);
  }, []);
  const setColourblind = useCallback((on: boolean) => {
    write(COLOURBLIND_KEY, on ? "1" : "0");
    setColourblindState(on);
  }, []);

  return { choice, setChoice, colourblind, setColourblind };
}

/** Calls back when the theme changes. Returns the function that stops it. */
export function onThemeChange(callback: () => void): () => void {
  const observer = new MutationObserver(callback);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme", "data-colourblind"],
  });
  return () => observer.disconnect();
}

/**
 * A number that changes when the theme does.
 *
 * For a component that paints a canvas: put it in the draw callback's
 * dependencies and the picture is repainted in the new colours.
 */
export function useThemeTick(): number {
  const [tick, setTick] = useState(0);
  useEffect(() => onThemeChange(() => setTick((n) => n + 1)), []);
  return tick;
}

/** The current value of a CSS variable, as seen by this element. */
export function cssColour(element: Element, name: string): string {
  return getComputedStyle(element).getPropertyValue(name).trim();
}
