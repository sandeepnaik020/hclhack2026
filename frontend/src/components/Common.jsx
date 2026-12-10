import { pct, bandOf } from "../utils/format.js";

// Small horizontal bar that shows a 0-1 confidence value
export function ConfidenceBar({ value }) {
  const band = bandOf(value);
  return (
    <span className="cbar" title={`Confidence ${pct(value)}`}>
      <span className={`cbar-fill ${band}`} style={{ width: pct(value) }} />
      <span className="cbar-text">{pct(value)}</span>
    </span>
  );
}

export function Card({ title, right, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <div className="card-head">
          <h3>{title}</h3>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return <div className="alert low">⚠ {String(error.message || error)}</div>;
}

export function Spinner({ text = "Working…" }) {
  return (
    <div className="spinner">
      <span className="dot" /> {text}
    </div>
  );
}

export function Empty({ children }) {
  return <p className="muted empty">{children}</p>;
}
