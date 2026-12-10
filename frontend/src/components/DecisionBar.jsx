import { useState } from "react";
import { Card } from "./Common.jsx";

// FR-05 (human decides / escalates) + FR-09 (decision and resolved timestamps).
// The decision itself lives in AnalyzePage, so the banner and this bar always agree.
export default function DecisionBar({ result, decision, resolved, onDecide, onResolve }) {
  const [mode, setMode] = useState(null); // "edit" | "escalate" | "resolve"
  const [text, setText] = useState("");
  const [group, setGroup] = useState(result.escalation?.suggested_group || "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const firstPath = result.recommendation?.paths?.[0];
  const recText = firstPath ? firstPath.steps.map((s, i) => `${i + 1}. ${s.text}`).join("\n") : "";
  const hasFix = !!firstPath && result.confidence?.band !== "low";

  async function act(fn) {
    setBusy(true);
    setError(null);
    try {
      await fn();
      setMode(null);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card title="Analyst decision" right={decision && <span className="badge ok">Decision: {decision.value}</span>}>
      <div className="decision-buttons">
        <button className="primary" disabled={busy || !hasFix} onClick={() => act(() => onDecide("accepted"))}>Accept</button>
        <button disabled={busy || !hasFix} onClick={() => { setMode("edit"); setText(recText); }}>Edit</button>
        <button disabled={busy} onClick={() => act(() => onDecide("rejected"))}>Reject</button>
        <button className="danger" disabled={busy} onClick={() => { setMode("escalate"); setText(""); }}>Escalate</button>
        <span className="spacer" />
        <button className="ok-btn" disabled={busy || !!resolved} onClick={() => { setMode("resolve"); setText(recText); }}>
          {resolved ? "Resolved ✔" : "Mark resolved"}
        </button>
      </div>

      {mode === "edit" && (
        <div className="sub-form">
          <textarea rows={5} value={text} onChange={(e) => setText(e.target.value)} />
          <button className="primary" disabled={busy} onClick={() => act(() => onDecide("edited", { edited_text: text }))}>
            Save edited fix
          </button>
        </div>
      )}

      {mode === "escalate" && (
        <div className="sub-form">
          <label>
            Escalate to group
            <input value={group} onChange={(e) => setGroup(e.target.value)} placeholder="e.g. Network-L2" />
          </label>
          <label>
            Reason
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Why a human needs to look" />
          </label>
          <button
            className="danger"
            disabled={busy || !group}
            onClick={() => act(() => onDecide("escalated", { escalate_to: group, reason: text }))}
          >
            Confirm escalation
          </button>
        </div>
      )}

      {mode === "resolve" && (
        <div className="sub-form">
          <label>
            Final resolution used
            <textarea rows={4} value={text} onChange={(e) => setText(e.target.value)} />
          </label>
          <button className="ok-btn" disabled={busy} onClick={() => act(() => onResolve(text))}>Confirm resolved</button>
        </div>
      )}

      {error && <p className="err">{error}</p>}
      <p className="muted small">The assistant only recommends. Nothing is closed or changed in live systems automatically.</p>
    </Card>
  );
}
