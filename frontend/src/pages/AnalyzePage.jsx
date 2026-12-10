import { useEffect, useState } from "react";
import { analyzeTicket, getFilters, resolveTicket, sendDecision } from "../api/client.js";
import TicketForm from "../components/TicketForm.jsx";
import ClassificationCard from "../components/ClassificationCard.jsx";
import ConfidenceBanner from "../components/ConfidenceBanner.jsx";
import SimilarTickets from "../components/SimilarTickets.jsx";
import Recommendation from "../components/Recommendation.jsx";
import EvidenceModal from "../components/EvidenceModal.jsx";
import DecisionBar from "../components/DecisionBar.jsx";
import TicketTimeline from "../components/TicketTimeline.jsx";
import { Card, ErrorBox, Spinner } from "../components/Common.jsx";

// Screen 1: FR-01 to FR-06 and FR-09 on one page
export default function AnalyzePage({ user }) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [evidence, setEvidence] = useState(null);
  const [apps, setApps] = useState([]);
  const [lastForm, setLastForm] = useState(null);
  const [shownAt, setShownAt] = useState(null); // when the recommendation appeared on screen
  const [decision, setDecision] = useState(null); // { value, at, escalate_to? }
  const [resolved, setResolved] = useState(null); // { resolved_at, minutes }

  useEffect(() => {
    getFilters().then((f) => setApps(f.application || [])).catch(() => {});
  }, []);

  async function run(form) {
    setLoading(true);
    setError(null);
    setResult(null);
    setLastForm(form);
    try {
      const r = await analyzeTicket({ ...form, user_role: user.role, analyst_id: user.id });
      setResult(r);
      setShownAt(new Date().toISOString());
      setDecision(null);
      setResolved(null);
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  }

  // Throws on failure so the calling component can show the error
  async function decide(value, extra = {}) {
    const res = await sendDecision(result.ticket_id, {
      analysis_id: result.analysis_id,
      decision: value,
      reviewer: user.id,
      recommendation_shown_at: shownAt,
      ...extra,
    });
    setDecision({ value, at: res?.decided_at || new Date().toISOString(), ...extra });
  }

  async function resolve(note) {
    const res = await resolveTicket(result.ticket_id, {
      analysis_id: result.analysis_id,
      resolution_note: note,
      reviewer: user.id,
      recommendation_shown_at: shownAt,
    });
    setResolved({ resolved_at: res?.resolved_at || new Date().toISOString(), minutes: res?.time_to_resolve_minutes ?? null });
  }

  function clarify(details) {
    if (!lastForm) return;
    run({ ...lastForm, description: `${lastForm.description}\nAdditional details: ${details}` });
  }

  return (
    <div className="analyze-layout">
      <div className="left">
        <Card title="New ticket">
          <TicketForm onSubmit={run} loading={loading} applications={apps} />
        </Card>
      </div>

      <div className="right">
        <ErrorBox error={error} />
        {loading && <Spinner text="Classifying, searching history and checking evidence…" />}
        {!loading && !result && !error && (
          <div className="placeholder">
            <h2>Analyze a ticket</h2>
            <p className="muted">
              Enter a ticket or pick a sample. You will see its category and priority, similar past tickets,
              a recommended fix with sources, and how sure the assistant is.
            </p>
          </div>
        )}

        {result && !loading && (
          // key resets feedback and form state for every new analysis
          <div key={result.analysis_id} className="stack">
            <div className="ids muted small">
              Ticket <code>{result.ticket_id}</code> · Analysis <code>{result.analysis_id}</code> · Analyst <code>{user.id}</code>
            </div>
            <ConfidenceBanner
              confidence={result.confidence}
              escalation={result.escalation}
              decision={decision}
              onEscalate={(group) => decide("escalated", { escalate_to: group, reason: "Low confidence" })}
              onClarify={clarify}
              loading={loading}
            />
            <ClassificationCard classification={result.classification} />
            <Recommendation
              recommendation={result.recommendation}
              band={result.confidence?.band}
              analysisId={result.analysis_id}
              reviewer={user.id}
              onOpenEvidence={setEvidence}
            />
            <SimilarTickets
              items={result.similar_tickets}
              analysisId={result.analysis_id}
              reviewer={user.id}
              masked={user.role === "L1"}
            />
            <DecisionBar result={result} decision={decision} resolved={resolved} onDecide={decide} onResolve={resolve} />
            <TicketTimeline result={result} shownAt={shownAt} decision={decision} resolved={resolved} />
          </div>
        )}
      </div>

      <EvidenceModal item={evidence} onClose={() => setEvidence(null)} />
    </div>
  );
}
