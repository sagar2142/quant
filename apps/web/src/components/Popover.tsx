/**
 * A button with a panel under it. Closes on Escape and on a click elsewhere —
 * MASTER_PLAN §12.8.
 */

import { useEffect, useRef, useState, type ReactNode } from "react";

export interface PopoverProps {
  /** Accessible name, and the tooltip when the button is only an icon. */
  label: string;
  className: string;
  button: ReactNode;
  wide?: boolean;
  children: (close: () => void) => ReactNode;
}

export function Popover({ label, className, button, wide, children }: PopoverProps) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const page = box.current?.ownerDocument;
    if (!open || !page) return;
    const away = (event: MouseEvent) => {
      if (box.current && !box.current.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    page.addEventListener("mousedown", away);
    page.addEventListener("keydown", escape);
    return () => {
      page.removeEventListener("mousedown", away);
      page.removeEventListener("keydown", escape);
    };
  }, [open]);

  return (
    <div className="pop" ref={box}>
      <button
        type="button"
        className={className}
        title={label}
        aria-label={label}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((now) => !now)}
      >
        {button}
      </button>
      {open && (
        <div className={wide ? "pop-panel wide" : "pop-panel"} role="dialog" aria-label={label}>
          {children(() => setOpen(false))}
        </div>
      )}
    </div>
  );
}
