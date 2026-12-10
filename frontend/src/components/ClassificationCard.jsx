import { Card, ConfidenceBar } from "./Common.jsx";

const FIELDS = [
  ["category", "Category"],
  ["subcategory", "Subcategory"],
  ["priority", "Priority"],
  ["type", "Intent / type"],
];

// FR-01: predicted labels with confidence, plus the reasons behind them
export default function ClassificationCard({ classification }) {
  if (!classification) return null;
  const words = classification.category?.top_words || [];
  const rule = classification.priority?.rule_fired;

  return (
    <Card title="Classification">
      <div className="class-grid">
        {FIELDS.map(([key, label]) => {
          const item = classification[key];
          if (!item) return null;
          return (
            <div key={key} className="class-item">
              <span className="muted small">{label}</span>
              <strong className={key === "priority" ? `prio ${item.label?.toLowerCase()}` : ""}>{item.label}</strong>
              <ConfidenceBar value={item.confidence} />
            </div>
          );
        })}
      </div>
      {(words.length > 0 || rule) && (
        <p className="why small">
          {words.length > 0 && (
            <>
              Key words: {words.map((w) => <code key={w}>{w}</code>)}
            </>
          )}
          {rule && <span className="rule">Priority raised by rule: {rule}</span>}
        </p>
      )}
    </Card>
  );
}
