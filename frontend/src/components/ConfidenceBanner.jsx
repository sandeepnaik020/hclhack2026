import { useState } from "react";
import { pct } from "../utils/format.js";

const TEXT = {
  high: { icon: "✔", title: "High confidence", hint: "Recommendation is well supported by evidence." },
  medium: { icon: "!", title: "Medium confidence", hint: "Please verify the recommendation before acting." },
  low: { icon: "✖", title: "Low confidence: human review needed", hint: "No reliable recommendation. Add details or escalate." },
};

const SIGNALS = { C: "Classifier", S: "Match strength", A: "Agreement", G: "Validated steps" };

// FR-05: confidence band, why, and for low confidence: escalate + clarification
export default function ConfidenceBanner({ confidence, escalation, decision, onEscalate, onClarify, loading }) {
  const [details, setDetails] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  if (!confidence) return null;
  const band = confidence.band || "low";
  const t = TEXT[band] || TEXT.low;
  const group = escalation?.suggested_group || "L2";
  const escalated = decision?.value === "escalated";

  async function escalate() {
    setBusy(true);
    setError(null);
    try {
      await onEscalate(group);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={`alert ${band}`}>
      <div className="banner-main">
        <span className="banner-icon">{t.icon}</span>
        <div>
          <strong>{t.title} · {pct(confidence.score)}</strong>
          <div className="small">{confidence.reason || t.hint}</div>
        </div>
      </div>

      {confidence.signals && (
        <div className="signals">
          {Object.entries(confidence.signals).map(([k, v]) => (
            <span key={k} className="signal" title={SIGNALS[k] || k}>
              {SIGNALS[k] || k}: <b>{pct(v)}</b>
            </span>
          ))}
        </div>
      )}

      {band === "low" && (
        <div className="escalation">
          {escalation?.clarifying_question && (
            <p><b>Ask the user:</b> {escalation.clarifying_question}</p>
          )}
          <p><b>Suggested escalation group:</b> {group}</p>

          <div className="low-actions">
            {escalated ? (
              <span className="badge ok">Escalated to {decision.escalate_to || group}</span>
            ) : (
              <button className="danger" disabled={busy} onClick={escalate}>
                Escalate to L2 / human review
              </button>
            )}
          </div>

          <form
            className="clarify"
            onSubmit={(e) => {
              e.preventDefault();
              if (details.trim()) onClarify(details.trim());
            }}
          >
            <input
              value={details}
              onChange={(e) => setDetails(e.target.value)}
              placeholder="Add error code or application (e.g. VPN, error 809)"
              aria-label="Clarification details"
            />
            <button type="submit" className="primary" disabled={!details.trim() || loading}>
              Re-analyze with details
            </button>
          </form>
          {error && <p className="err">{error}</p>}
        </div>
      )}
    </div>
  );
}
