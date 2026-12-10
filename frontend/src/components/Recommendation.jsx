import { Card, Empty } from "./Common.jsx";
import FeedbackButtons from "./FeedbackButtons.jsx";

// FR-03: fix options. FR-04: every option lists its sources with excerpt and reason.
// FR-06: feedback on every option.
export default function Recommendation({ recommendation, band, analysisId, reviewer, onOpenEvidence }) {
  const paths = recommendation?.paths || [];
  const evidence = recommendation?.evidence || [];
  const findEvidence = (id) => evidence.find((e) => e.source_id === id);

  if (band === "low" || paths.length === 0) {
    return (
      <Card title="Recommended resolution">
        <Empty>
          No recommendation shown: the evidence is too weak. Use the human review actions in the banner above.
        </Empty>
      </Card>
    );
  }

  return (
    <Card title="Recommended resolution">
      {paths.map((p, pi) => {
        // unique sources cited by this option, in the order they are cited
        const cited = [...new Set(p.steps.flatMap((s) => s.citations || []))];
        return (
          <div key={p.path_id || pi} className="path">
            <h4>
              Option {pi + 1}: {p.title}
            </h4>
            <ol className="steps">
              {p.steps.map((s, si) => (
                <li key={si} className={s.verified === false ? "unverified" : ""}>
                  <span>{s.text}</span>
                  {s.verified === false && <span className="badge warn">Unverified</span>}
                  <span className="cites">
                    {(s.citations || []).map((id) => (
                      <button key={id} className="cite" onClick={() => onOpenEvidence(findEvidence(id) || { source_id: id })}>
                        {id}
                      </button>
                    ))}
                  </span>
                </li>
              ))}
            </ol>

            <div className="path-evidence">
              <div className="ev-title">Evidence for this option</div>
              {cited.length === 0 && <p className="muted small">No sources cited.</p>}
              <ul>
                {cited.map((id) => {
                  const e = findEvidence(id);
                  const isKb = e?.source_type === "kb" || id.startsWith("KB");
                  return (
                    <li key={id} className="ev-item">
                      <div className="ev-head">
                        <button className="cite" onClick={() => onOpenEvidence(e || { source_id: id })}>{id}</button>
                        <span className="badge">{isKb ? "Knowledge article" : "Past ticket"}</span>
                      </div>
                      {e ? (
                        <>
                          <q className="ev-excerpt">{e.excerpt}</q>
                          <span className="small"><b>Why:</b> {e.why}</span>
                        </>
                      ) : (
                        <span className="err">Source not found in the evidence list.</span>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>

            <FeedbackButtons analysisId={analysisId} itemType="fix" itemId={p.path_id || `path-${pi + 1}`} reviewer={reviewer} />
          </div>
        );
      })}
    </Card>
  );
}
