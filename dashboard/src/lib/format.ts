// Display helpers. Stream times are seconds since the server's first frame; wall times are ISO strings.

export function fmtStream(t: number | null | undefined): string {
  if (t === null || t === undefined || !Number.isFinite(t)) return "—";
  const s = Math.max(0, Math.floor(t));
  const h = Math.floor(s / 3600);
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function fmtAgo(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min ago`;
}

export function fmtDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  return seconds < 60 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;
}

export function fmtP(p: number | null | undefined): string {
  return p === null || p === undefined || !Number.isFinite(p) ? "—" : p.toFixed(2);
}

export function fmtWall(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/** Plain-language alert types (the technical rule is in each card's details). */
export const ALERT_KIND: Record<string, string> = {
  red_threshold: "Above the RED alert level",
  rising_trend: "RED risk rising",
};

/** Tooltip for "RED risk": the technical name and meaning of the number. */
export function riskTip(tau: number | null | undefined): string {
  return `RED risk = p_RED, the model's calibrated probability of RED (0 to 1).` +
    (tau !== null && tau !== undefined ? ` RED is suggested at p_RED ≥ τ = ${fmtP(tau)} (the RED alert level).` : "");
}
