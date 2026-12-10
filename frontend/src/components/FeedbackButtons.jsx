import { useState } from "react";
import { sendFeedback } from "../api/client.js";

const OPTIONS = [
  { verdict: "useful", label: "👍 Useful" },
  { verdict: "incorrect", label: "👎 Incorrect" },
  { verdict: "unresolved", label: "❔ Unresolved" },
];

// FR-06: analyst marks a match or a recommendation
export default function FeedbackButtons({ analysisId, itemType, itemId, reviewer }) {
  const [saved, setSaved] = useState(null);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  async function give(verdict) {
    setBusy(true);
    setError(null);
    try {
      await sendFeedback({ analysis_id: analysisId, item_type: itemType, item_id: itemId, verdict, comment, reviewer });
      setSaved(verdict);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="feedback">
      {OPTIONS.map((o) => (
        <button
          key={o.verdict}
          className={`chip-btn ${saved === o.verdict ? "selected" : ""}`}
          disabled={busy}
          onClick={() => give(o.verdict)}
        >
          {o.label}
        </button>
      ))}
      <input
        className="comment"
        placeholder="Comment (optional)"
        value={comment}
        onChange={(e) => setComment(e.target.value)}
      />
      {saved && <span className="saved">Saved</span>}
      {error && <span className="err">{error}</span>}
    </div>
  );
}
