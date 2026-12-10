import { Card } from "./Common.jsx";
import { fmtDate, num } from "../utils/format.js";

// FR-09: the timestamps MTTR is computed from
export default function TicketTimeline({ result, shownAt, decision, resolved }) {
  const rows = [
    ["Ticket created", result.timestamps?.created_at],
    [result.confidence?.band === "low" ? "Result shown (no fix, low confidence)" : "Recommendation shown", shownAt],
    ["Analyst decision", decision ? `${fmtDate(decision.at)} (${decision.value})` : null, true],
    ["Resolved", resolved?.resolved_at],
  ];

  return (
    <Card title="Ticket timeline (MTTR)">
      <ol className="timeline">
        {rows.map(([label, value, preformatted]) => (
          <li key={label} className={value ? "done" : ""}>
            <span className="tl-dot" />
            <span className="tl-label">{label}</span>
            <span className="tl-value">{value ? (preformatted ? value : fmtDate(value)) : "–"}</span>
          </li>
        ))}
      </ol>
      {resolved && (
        <p className="small">
          <b>Time to resolve:</b>{" "}
          {resolved.minutes !== null && resolved.minutes !== undefined ? `${num(resolved.minutes, 1)} min` : "–"}
        </p>
      )}
    </Card>
  );
}
