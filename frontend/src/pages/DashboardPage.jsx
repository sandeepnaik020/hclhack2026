import { Fragment, useEffect, useState } from "react";
import { exportAudit, getAudit, getEval, getMttr } from "../api/client.js";
import { Card, Empty, ErrorBox, Spinner } from "../components/Common.jsx";
import { fmtDate, hours, num, pct } from "../utils/format.js";

const TARGETS = [
  ["category", "Category"],
  ["subcategory", "Subcategory"],
  ["priority", "Priority"],
];

// Screen 3: FR-08 (audit, Admin only) + FR-09 (MTTR) + evaluation results
export default function DashboardPage({ user }) {
  const isAdmin = user.role === "Admin";
  const [mttr, setMttr] = useState(null);
  const [evalData, setEvalData] = useState(null);
  const [audit, setAudit] = useState(isAdmin ? null : []);
  const [error, setError] = useState(null);
  const [exportError, setExportError] = useState(null);
  const [target, setTarget] = useState("category");
  const [openRow, setOpenRow] = useState(null);

  useEffect(() => {
    Promise.all([getMttr(), getEval(), isAdmin ? getAudit() : Promise.resolve({ rows: [] })])
      .then(([m, e, a]) => {
        setMttr(m);
        setEvalData(e);
        setAudit(a.rows || a);
      })
      .catch(setError);
  }, [isAdmin]);

  async function doExport(format) {
    setExportError(null);
    try {
      await exportAudit(format);
    } catch (e) {
      setExportError(e.message);
    }
  }

  if (error) return <ErrorBox error={error} />;
  if (!mttr || !evalData || !audit) return <Spinner text="Loading dashboard…" />;

  // New contract: classification.targets.{category,subcategory,priority}; fall back to old category fields
  const cls = evalData.classification || {};
  const targets = cls.targets || {
    category: { accuracy: cls.accuracy, macro_f1: cls.macro_f1, labels: cls.labels || [], confusion: cls.confusion || [], per_class: [] },
  };
  const available = TARGETS.filter(([k]) => targets[k]);
  const current = targets[target] || targets.category;

  return (
    <div className="stack">
      <div className="kpis">
        <Kpi label="MTTR manual" value={hours(mttr.manual_hours)} sub={`${mttr.n_manual ?? "–"} tickets`} />
        <Kpi label="MTTR with assistant" value={hours(mttr.assisted_hours)} sub={`${mttr.n_assisted ?? "–"} tickets`} />
        <Kpi label="MTTR reduction" value={`${num(mttr.reduction_pct, 1)}%`} good />
        <Kpi label="Category macro-F1" value={num(targets.category?.macro_f1)} />
        <Kpi label="Similar tickets Recall@5" value={pct(evalData.retrieval?.recall_at_5)} />
        <Kpi
          label="Vague tickets sent to human"
          value={`${evalData.fallback?.flagged_low ?? "–"} / ${evalData.fallback?.vague_cases ?? "–"}`}
        />
      </div>
      {mttr.simulated && (
        <p className="muted small">MTTR baseline uses simulated timestamps (labelled as synthetic in the report).</p>
      )}

      <div className="grid2">
        <Card title="MTTR by priority (hours)">
          <HBars
            rows={(mttr.by_priority || []).map((r) => ({ label: r.priority, a: r.manual_hours, b: r.assisted_hours }))}
            aLabel="Manual"
            bLabel="With assistant"
          />
        </Card>

        <Card title="Retrieval: which search works best">
          <table>
            <thead>
              <tr><th>Method</th><th>Recall@5</th><th>MRR</th></tr>
            </thead>
            <tbody>
              {(evalData.retrieval?.ablation || []).map((r) => (
                <tr key={r.method}>
                  <td>{r.method}</td><td>{pct(r.recall_at_5)}</td><td>{num(r.mrr)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Recall@5: how often a true match is in the top 5. MRR: how high the first true match is.</p>
        </Card>
      </div>

      <Card
        title="Classification quality"
        right={
          <div className="seg" role="tablist">
            {available.map(([k, label]) => (
              <button key={k} role="tab" aria-selected={target === k} className={target === k ? "active" : ""} onClick={() => setTarget(k)}>
                {label}
              </button>
            ))}
          </div>
        }
      >
        <div className="row-gap metrics-line">
          <span>Macro-F1: <b>{num(current.macro_f1)}</b></span>
          <span>Accuracy: <b>{pct(current.accuracy)}</b></span>
        </div>
        <div className="grid2">
          <div>
            <h4>Confusion matrix</h4>
            <Confusion labels={current.labels || []} matrix={current.confusion || []} />
            <p className="muted small">Rows = true label, columns = predicted. Off-diagonal cells are mistakes.</p>
          </div>
          <div>
            <h4>Per-class scores</h4>
            {(current.per_class || []).length === 0 ? (
              <Empty>No per-class scores returned.</Empty>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Label</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
                  </thead>
                  <tbody>
                    {current.per_class.map((c) => (
                      <tr key={c.label}>
                        <td>{c.label}</td><td>{num(c.precision)}</td><td>{num(c.recall)}</td><td>{num(c.f1)}</td><td>{c.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </Card>

      {isAdmin ? (
        <Card
          title={`Audit log (${audit.length})`}
          right={
            <div className="row-gap">
              <button onClick={() => doExport("csv")}>Export CSV</button>
              <button onClick={() => doExport("json")}>Export JSON</button>
            </div>
          }
        >
          {exportError && <p className="err">{exportError}</p>}
          {audit.length === 0 ? (
            <Empty>No analyses yet. Analyze a few tickets and they will appear here.</Empty>
          ) : (
            <div className="table-wrap">
              <table className="audit">
                <thead>
                  <tr>
                    <th>Time</th><th>Analyst</th><th>Ticket</th><th>Category / Subcategory</th><th>Priority</th>
                    <th>Confidence</th><th>Decision</th><th>Resolved</th>
                  </tr>
                </thead>
                <tbody>
                  {audit.map((r) => (
                    <Fragment key={r.analysis_id}>
                      <tr className="clickable" onClick={() => setOpenRow(openRow === r.analysis_id ? null : r.analysis_id)}>
                        <td className="nowrap">{fmtDate(r.created_at)}</td>
                        <td><code>{r.analyst_id}</code> <span className="muted small">{r.role}</span></td>
                        <td><code>{r.ticket_id}</code></td>
                        <td>{r.classification?.category?.label} / {r.classification?.subcategory?.label}</td>
                        <td>{r.classification?.priority?.label}</td>
                        <td><span className={`badge ${r.confidence?.band}`}>{pct(r.confidence?.score)} {r.confidence?.band}</span></td>
                        <td>{r.decision ? `${r.decision.value} by ${r.decision.by}` : "pending"}</td>
                        <td className="nowrap">{r.resolved_at ? fmtDate(r.resolved_at) : "–"}</td>
                      </tr>
                      {openRow === r.analysis_id && (
                        <tr className="audit-detail-row">
                          <td colSpan={8}><AuditDetail row={r} /></td>
                        </tr>
                      )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="muted small">Click a row to see the full record.</p>
        </Card>
      ) : (
        <Card title="Audit log">
          <p className="note">Audit log and exports are available to Admin only.</p>
        </Card>
      )}
    </div>
  );
}

function AuditDetail({ row }) {
  const c = row.classification || {};
  const label = (x) => (x ? `${x.label} (${pct(x.confidence)})` : "–");
  return (
    <div className="audit-detail">
      <section>
        <h4>Input</h4>
        <p><b>{row.input?.title}</b></p>
        <p className="pre">{row.input?.description}</p>
        <p className="muted small">Application: {row.input?.application || "–"} · Environment: {row.input?.environment || "–"}</p>
      </section>
      <section>
        <h4>Classification</h4>
        <p className="small">
          Category: {label(c.category)}<br />
          Subcategory: {label(c.subcategory)}<br />
          Priority: {label(c.priority)}<br />
          Type: {label(c.type)}<br />
          Confidence: {pct(row.confidence?.score)} ({row.confidence?.band})
        </p>
      </section>
      <section>
        <h4>Evidence</h4>
        {(row.evidence || []).length === 0 ? (
          <p className="muted small">No evidence (low confidence).</p>
        ) : (
          <ul className="small">
            {row.evidence.map((e) => (
              <li key={e.source_id}><code>{e.source_id}</code> {e.excerpt} <span className="muted">({e.why})</span></li>
            ))}
          </ul>
        )}
      </section>
      <section>
        <h4>Recommendation</h4>
        {row.recommendation?.paths?.length ? (
          row.recommendation.paths.map((p, i) => (
            <div key={i} className="small">
              <b>{p.title}</b>
              <ol>{p.steps.map((s, j) => <li key={j}>{s.text} <span className="muted">[{(s.citations || []).join(", ")}]</span></li>)}</ol>
            </div>
          ))
        ) : (
          <p className="muted small">No recommendation shown.</p>
        )}
      </section>
      <section>
        <h4>Decision</h4>
        {row.decision ? (
          <p className="small">
            {row.decision.value} by <code>{row.decision.by}</code> at {fmtDate(row.decision.at)}
            {row.decision.escalate_to && <><br />Escalated to: {row.decision.escalate_to}</>}
            {row.decision.reason && <><br />Reason: {row.decision.reason}</>}
            {row.decision.edited_text && <><br />Edited fix: <span className="pre">{row.decision.edited_text}</span></>}
          </p>
        ) : (
          <p className="muted small">No decision yet.</p>
        )}
      </section>
      <section>
        <h4>Timestamps</h4>
        <p className="small">
          Created: {fmtDate(row.created_at)}<br />
          Recommendation shown: {fmtDate(row.recommendation_shown_at)}<br />
          Resolved: {fmtDate(row.resolved_at)}
          {row.resolution_note && <><br />Resolution note: <span className="pre">{row.resolution_note}</span></>}
        </p>
      </section>
    </div>
  );
}

function Kpi({ label, value, sub, good }) {
  return (
    <div className={`kpi ${good ? "good" : ""}`}>
      <span className="muted small">{label}</span>
      <strong>{value}</strong>
      {sub && <span className="muted small">{sub}</span>}
    </div>
  );
}

// Simple paired horizontal bars, no chart library needed
function HBars({ rows, aLabel, bLabel }) {
  const max = Math.max(1, ...rows.flatMap((r) => [r.a || 0, r.b || 0]));
  return (
    <div className="hbars">
      <div className="legend small">
        <span><i className="sw a" /> {aLabel}</span>
        <span><i className="sw b" /> {bLabel}</span>
      </div>
      {rows.map((r) => (
        <div key={r.label} className="hbar-row">
          <span className="hbar-label">{r.label}</span>
          <div className="hbar-pair">
            <div className="hbar a" style={{ width: `${(r.a / max) * 100}%` }}><span>{num(r.a, 1)}</span></div>
            <div className="hbar b" style={{ width: `${(r.b / max) * 100}%` }}><span>{num(r.b, 1)}</span></div>
          </div>
        </div>
      ))}
    </div>
  );
}

function Confusion({ labels, matrix }) {
  if (!matrix.length) return <Empty>No evaluation data.</Empty>;
  const max = Math.max(1, ...matrix.flat());
  return (
    <div className="table-wrap">
      <table className="confusion">
        <thead>
          <tr>
            <th>True \ Predicted</th>
            {labels.map((l) => <th key={l}>{l}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i] || i}>
              <th>{labels[i]}</th>
              {row.map((v, j) => (
                <td
                  key={j}
                  className={i === j ? "diag" : ""}
                  style={{
                    background: `rgba(${i === j ? "37,99,235" : "220,38,38"}, ${(v / max) * 0.75})`,
                    color: v / max > 0.55 ? "#fff" : undefined,
                  }}
                >
                  {v}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
