import { useState } from "react";
import { Card, ConfidenceBar, Empty } from "./Common.jsx";
import FeedbackButtons from "./FeedbackButtons.jsx";
import { fmtDate } from "../utils/format.js";

// FR-02: ranked similar historical tickets, each tagged Duplicate or Similar.
// FR-06: feedback buttons on every match, always visible.
export default function SimilarTickets({ items = [], analysisId, reviewer, masked }) {
  const [open, setOpen] = useState(null);

  return (
    <Card title={`Similar tickets (${items.length})`}>
      {masked && <p className="note small">Sensitive fields are masked for your role (L1).</p>}
      {items.length === 0 && <Empty>No similar tickets found.</Empty>}
      <ol className="similar">
        {items.map((t, i) => (
          <li key={t.ticket_id} className={t.is_duplicate ? "dup" : ""}>
            <button className="similar-head" onClick={() => setOpen(open === i ? null : i)} aria-expanded={open === i}>
              <span className="rank">{i + 1}</span>
              <span className="sim-main">
                <span className="sim-title">
                  <code>{t.ticket_id}</code> {t.subject}
                </span>
                <span className="muted small">
                  {[t.category, t.application, t.priority, t.status].filter(Boolean).join(" · ")}
                </span>
              </span>
              {t.is_duplicate ? (
                <span className="badge warn">Duplicate</span>
              ) : (
                <span className="badge">Similar</span>
              )}
              <span className="sim-score">
                <span className="muted small">Similarity</span>
                <ConfidenceBar value={t.score} />
              </span>
              <span className="chevron" aria-hidden="true">{open === i ? "▴" : "▾"}</span>
            </button>
            {open === i && (
              <div className="sim-body">
                <p className="small muted">Created {fmtDate(t.created_at)}</p>
                {t.resolution ? (
                  <p><b>Resolution:</b> {t.resolution}</p>
                ) : (
                  <p className="muted">Not resolved yet.</p>
                )}
              </div>
            )}
            <div className="sim-feedback">
              <FeedbackButtons analysisId={analysisId} itemType="match" itemId={t.ticket_id} reviewer={reviewer} />
            </div>
          </li>
        ))}
      </ol>
    </Card>
  );
}
