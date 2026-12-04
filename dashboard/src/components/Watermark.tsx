/** Shown whenever the server marks its data as a pipeline test (non-PAHS data or model, ADR-004).
 *  A fixed banner plus a faint repeated overlay, so no screenshot of the dashboard can lose it. */
export function Watermark({ text }: { text: string | null }) {
  if (!text) return null;
  return (
    <>
      <div className="watermark-banner" role="note" aria-label="watermark">
        {text} · synthetic / mock data · not for patient care
      </div>
      <div className="watermark-overlay" aria-hidden="true">
        {Array.from({ length: 24 }, (_, i) => (
          <span key={i}>{text}</span>
        ))}
      </div>
    </>
  );
}
