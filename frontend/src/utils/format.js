export const pct = (x) => (x == null || isNaN(x) ? "–" : `${Math.round(x * 100)}%`);

export const num = (x, digits = 2) => (x == null || isNaN(x) ? "–" : Number(x).toFixed(digits));

export const hours = (h) => (h == null ? "–" : h < 1 ? `${Math.round(h * 60)} min` : `${num(h, 1)} h`);

export const fmtDate = (iso) => {
  if (!iso) return "–";
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
};

// Colour class for a confidence band or a 0-1 score
export const bandOf = (score) => (score >= 0.75 ? "high" : score >= 0.5 ? "medium" : "low");
