import { useEffect, useState } from "react";
import { getFilters, searchTickets } from "../api/client.js";
import { Card, Empty, ErrorBox, Spinner } from "../components/Common.jsx";
import { fmtDate } from "../utils/format.js";

const FILTERS = [
  ["application", "Application"],
  ["category", "Category"],
  ["status", "Status"],
  ["assignment_group", "Assignment group"],
  ["environment", "Environment"],
];

const EMPTY = { q: "", application: "", category: "", status: "", assignment_group: "", environment: "", date_from: "", date_to: "" };

// Screen 2: FR-02 + FR-07, search history with filters
export default function SearchPage({ user }) {
  const [options, setOptions] = useState({});
  const [params, setParams] = useState(EMPTY);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    getFilters().then(setOptions).catch(setError);
  }, []);

  async function run(p = params) {
    setLoading(true);
    setError(null);
    try {
      setData(await searchTickets({ ...p, user_role: user.role }));
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  }

  // Show all tickets on first load (the page is re-created when the signed-in user changes)
  useEffect(() => {
    run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const set = (k) => (e) => setParams({ ...params, [k]: e.target.value });

  return (
    <div className="stack">
      <Card title="Search history">
        <form
          className="search-form"
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <input className="search-q" value={params.q} onChange={set("q")} placeholder="Search words, error codes, ticket text…" />
          {FILTERS.map(([key, label]) => (
            <select key={key} value={params[key]} onChange={set(key)} aria-label={label}>
              <option value="">Any {label.toLowerCase()}</option>
              {(options[key] || []).map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          ))}
          <label className="date">
            From <input type="date" value={params.date_from} onChange={set("date_from")} />
          </label>
          <label className="date">
            To <input type="date" value={params.date_to} onChange={set("date_to")} />
          </label>
          <button className="primary" type="submit">Search</button>
          <button type="button" className="ghost" onClick={() => { setParams(EMPTY); run(EMPTY); }}>Reset</button>
        </form>
      </Card>

      <ErrorBox error={error} />
      {loading && <Spinner text="Searching…" />}

      {data && !loading && (
        <Card title={`Results (${data.total ?? data.results.length})`}>
          {data.results.length === 0 ? (
            <Empty>No tickets match these filters.</Empty>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Ticket</th><th>Subject</th><th>Category</th><th>Priority</th>
                    <th>Application</th><th>Env</th><th>Group</th><th>Status</th><th>Created</th>
                  </tr>
                </thead>
                <tbody>
                  {data.results.map((t) => (
                    <tr key={t.ticket_id} onClick={() => setSelected(t)} className={selected?.ticket_id === t.ticket_id ? "sel" : ""}>
                      <td><code>{t.ticket_id}</code></td>
                      <td>{t.subject}</td>
                      <td>{t.category}{t.subcategory ? ` / ${t.subcategory}` : ""}</td>
                      <td><span className={`prio ${t.priority?.toLowerCase()}`}>{t.priority}</span></td>
                      <td>{t.application}</td>
                      <td>{t.environment}</td>
                      <td>{t.assignment_group}</td>
                      <td>{t.status}</td>
                      <td className="nowrap">{fmtDate(t.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      )}

      {selected && (
        <Card title={`${selected.ticket_id}: ${selected.subject}`} right={<button className="ghost" onClick={() => setSelected(null)} aria-label="Close">✕</button>}>
          {user.role === "L1" && <p className="note small">Sensitive fields are masked for your role (L1).</p>}
          <p className="muted small">
            {[selected.category && `${selected.category}${selected.subcategory ? ` / ${selected.subcategory}` : ""}`,
              selected.priority, selected.application, selected.environment, selected.assignment_group, selected.status,
              fmtDate(selected.created_at)].filter(Boolean).join(" · ")}
          </p>
          <p><b>Description:</b> {selected.body}</p>
          <p><b>Resolution notes:</b> {selected.resolution || <span className="muted">Not resolved yet.</span>}</p>
        </Card>
      )}
    </div>
  );
}
