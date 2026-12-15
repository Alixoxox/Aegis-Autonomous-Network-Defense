import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown } from "lucide-react";

export interface SelectOption<T extends string = string> {
  value: T;
  label: string;
  description?: string;
  badge?: string;
  badgeTone?: "neutral" | "emerald" | "blue" | "amber" | "red";
  disabled?: boolean;
}

interface Props<T extends string = string> {
  id?: string;
  label?: string;
  value: T;
  options: SelectOption<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
  placeholder?: string;
  compact?: boolean;
  className?: string;
}

const BADGE_STYLES: Record<NonNullable<SelectOption["badgeTone"]>, string> = {
  neutral: "bg-slate-500/15 text-slate-300 border-slate-500/25",
  emerald: "bg-emerald-500/10 text-emerald-400 border-emerald-500/25",
  blue: "bg-blue-500/10 text-blue-300 border-blue-500/25",
  amber: "bg-amber-500/10 text-amber-400 border-amber-500/25",
  red: "bg-red-500/10 text-red-400 border-red-500/25",
};

function rectFitsBadge(label: string): boolean {
  return label.length <= 18;
}

export function SelectField<T extends string = string>({
  id,
  label,
  value,
  options,
  onChange,
  disabled = false,
  placeholder = "Select an option",
  compact = false,
  className = "",
}: Props<T>) {
  const autoId = useId();
  const triggerId = id ?? autoId;
  const [open, setOpen] = useState(false);
  const [highlighted, setHighlighted] = useState(-1);
  const [coords, setCoords] = useState<{ top: number; left: number; width: number; maxHeight: number }>({
    top: 0,
    left: 0,
    width: 240,
    maxHeight: 280,
  });

  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const selected = options.find((o) => o.value === value);

  const updatePosition = () => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom - 12;
    const spaceAbove = rect.top - 12;
    const desiredHeight = Math.min(320, options.length * (compact ? 38 : 54) + 12);
    const openUp = spaceBelow < Math.min(desiredHeight, 200) && spaceAbove > spaceBelow;
    const maxHeight = Math.max(140, Math.min(320, openUp ? spaceAbove : spaceBelow));
    const width = Math.max(rect.width, compact ? 176 : 360);
    const left = Math.min(rect.left, window.innerWidth - width - 12);
    const top = openUp ? Math.max(12, rect.top - Math.min(desiredHeight, maxHeight) - 6) : rect.bottom + 6;
    setCoords({ top, left: Math.max(12, left), width, maxHeight });
  };

  useEffect(() => {
    if (!open) return;
    updatePosition();
    const idx = options.findIndex((o) => o.value === value && !o.disabled);
    setHighlighted(idx >= 0 ? idx : options.findIndex((o) => !o.disabled));

    const onOutside = (e: MouseEvent) => {
      const target = e.target as Node;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setHighlighted((prev) => {
          for (let step = 1; step <= options.length; step++) {
            const next = (prev + step) % options.length;
            if (!options[next]?.disabled) return next;
          }
          return prev;
        });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setHighlighted((prev) => {
          for (let step = 1; step <= options.length; step++) {
            const next = (prev - step + options.length) % options.length;
            if (!options[next]?.disabled) return next;
          }
          return prev;
        });
      } else if (e.key === "Enter" && highlighted >= 0) {
        e.preventDefault();
        const opt = options[highlighted];
        if (opt && !opt.disabled) {
          onChange(opt.value);
          setOpen(false);
          triggerRef.current?.focus();
        }
      }
    };
    const onReposition = () => updatePosition();

    document.addEventListener("mousedown", onOutside);
    document.addEventListener("keydown", onKey);
    window.addEventListener("resize", onReposition);
    window.addEventListener("scroll", onReposition, true);
    return () => {
      document.removeEventListener("mousedown", onOutside);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", onReposition);
      window.removeEventListener("scroll", onReposition, true);
    };
  }, [open, options, value, highlighted, onChange]);

  return (
    <div className={className}>
      {label && (
        <label htmlFor={triggerId} className="block text-xs font-medium text-[#94A3B8] mb-1.5">
          {label}
        </label>
      )}
      <button
        ref={triggerRef}
        id={triggerId}
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => !disabled && setOpen((v) => !v)}
        className={`w-full flex items-center justify-between gap-2 rounded-lg bg-[#0B0F14] border text-left transition-colors focus:outline-none focus:ring-2 focus:ring-blue-500/40 ${
          open ? "border-blue-500/70" : "border-[#232D3B] hover:border-[#334155]"
        } ${disabled ? "opacity-55 cursor-not-allowed" : "cursor-pointer"} ${
          compact ? "px-2.5 py-1.5 text-xs" : "px-3 py-2 text-sm"
        }`}
      >
        <div className="min-w-0 flex items-center gap-2 flex-1">
          <span className={`truncate ${selected ? "text-[#E6EDF3]" : "text-[#64748B]"}`}>
            {selected ? selected.label : placeholder}
          </span>
          {selected?.badge && !compact && rectFitsBadge(selected.label) && (
            <span
              className={`shrink-0 px-1.5 py-0.5 rounded text-[10px] font-mono border ${
                BADGE_STYLES[selected.badgeTone ?? "neutral"]
              }`}
            >
              {selected.badge}
            </span>
          )}
        </div>
        <ChevronDown
          className={`w-4 h-4 shrink-0 text-[#94A3B8] transition-transform duration-150 ${
            open ? "rotate-180 text-blue-400" : ""
          }`}
        />
      </button>

      {open &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            aria-labelledby={triggerId}
            style={{
              position: "fixed",
              top: coords.top,
              left: coords.left,
              width: coords.width,
              maxHeight: coords.maxHeight,
            }}
            className="z-[100] overflow-y-auto rounded-lg bg-[#11161D] border border-[#232D3B] shadow-xl shadow-black/50 p-1"
          >
            {options.map((opt, idx) => {
              const isSelected = opt.value === value;
              const isHighlighted = idx === highlighted;
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  disabled={opt.disabled}
                  onMouseEnter={() => !opt.disabled && setHighlighted(idx)}
                  onClick={() => {
                    if (opt.disabled) return;
                    onChange(opt.value);
                    setOpen(false);
                  }}
                  className={`w-full text-left rounded-md px-2.5 py-2 flex items-start justify-between gap-2 transition-colors ${
                    opt.disabled
                      ? "opacity-45 cursor-not-allowed"
                      : isSelected
                      ? "bg-blue-600/15 text-[#E6EDF3]"
                      : isHighlighted
                      ? "bg-[#1B2430] text-[#E6EDF3]"
                      : "text-[#E6EDF3] hover:bg-[#1B2430]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className={`truncate font-medium ${compact ? "text-xs" : "text-xs"}`}>
                        {opt.label}
                      </span>
                      {opt.badge && (
                        <span
                          className={`shrink-0 px-1.5 py-0.5 rounded text-[10px] font-mono border ${
                            BADGE_STYLES[opt.badgeTone ?? "neutral"]
                          }`}
                        >
                          {opt.badge}
                        </span>
                      )}
                    </div>
                    {opt.description && (
                      <div className="text-[11px] text-[#94A3B8] mt-0.5 line-clamp-2">{opt.description}</div>
                    )}
                  </div>
                  <Check
                    className={`w-3.5 h-3.5 shrink-0 mt-0.5 ${
                      isSelected ? "text-blue-400 opacity-100" : "opacity-0"
                    }`}
                  />
                </button>
              );
            })}
          </div>,
          document.body
        )}
    </div>
  );
}
