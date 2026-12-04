/** Shown whenever the server marks its data as a pipeline test (non-PAHS data or model, ADR-004).
 *  A fixed banner across the top of the screen, so every screenshot of the dashboard carries it.
 *  The faint diagonal overlay was removed for readability (ADR-060); the banner cannot scroll away. */
export function Watermark({ text }: { text: string | null }) {
  if (!text) return null;
  return (
    <div className="watermark-banner" role="note" aria-label="watermark">
      {text} · synthetic / mock data · not for patient care
    </div>
  );
}
