import { useEffect } from "react";

// FR-04: the source, the exact excerpt, and why it supports the step
export default function EvidenceModal({ item, onClose }) {
  useEffect(() => {
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!item) return null;
  const isKb = item.source_type === "kb" || item.source_id?.startsWith("KB");

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
        <div className="card-head">
          <h3>
            <span className="badge">{isKb ? "Knowledge article" : "Past ticket"}</span> {item.source_id}
          </h3>
          <button className="ghost" onClick={onClose} aria-label="Close">✕</button>
        </div>
        {item.excerpt ? (
          <blockquote>{item.excerpt}</blockquote>
        ) : (
          <p className="muted">No excerpt returned for this source.</p>
        )}
        {item.why && (
          <p><b>Why it supports the recommendation:</b> {item.why}</p>
        )}
      </div>
    </div>
  );
}
