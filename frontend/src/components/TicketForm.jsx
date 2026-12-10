import { useState } from "react";

// Ready-made tickets for the demo: easy, urgent, and vague (to show the fallback)
const SAMPLES = [
  { label: "Easy: VPN error 809", title: "VPN keeps disconnecting", description: "Since this morning GlobalProtect drops every 10 minutes. Error 809.", application: "VPN", environment: "prod" },
  { label: "Urgent: whole team VPN", title: "VPN down for whole team", description: "Whole team cannot stay connected to VPN since 10am, production down for remote staff.", application: "VPN", environment: "prod" },
  { label: "Access: locked account", title: "Locked out after password change", description: "Changed my password yesterday, now my account is locked again every hour.", application: "Active Directory", environment: "prod" },
  { label: "Vague: not working", title: "Not working", description: "It is not working", application: "", environment: "" },
];

const EMPTY = { title: "", description: "", application: "", environment: "" };

export default function TicketForm({ onSubmit, loading, applications = [] }) {
  const [form, setForm] = useState(EMPTY);
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });
  const canSubmit = form.description.trim() && !loading; // title is optional

  return (
    <form
      className="ticket-form"
      onSubmit={(e) => {
        e.preventDefault();
        // backend needs a title: if empty, use the first 8 words of the description
        const title = form.title.trim() || form.description.trim().split(/\s+/).slice(0, 8).join(" ");
        if (canSubmit) onSubmit({ ...form, title });
      }}
    >
      <label>
        Try a sample
        <select
          value=""
          onChange={(e) => {
            const s = SAMPLES[Number(e.target.value)];
            if (s) setForm({ title: s.title, description: s.description, application: s.application, environment: s.environment });
          }}
        >
          <option value="">Pick a sample ticket…</option>
          {SAMPLES.map((s, i) => (
            <option key={s.label} value={i}>{s.label}</option>
          ))}
        </select>
      </label>

      <label>
        Title (optional)
        <input value={form.title} onChange={set("title")} placeholder="Short summary, e.g. VPN keeps disconnecting" />
      </label>

      <label>
        Description *
        <textarea
          rows={6}
          value={form.description}
          onChange={set("description")}
          placeholder="What happened, error messages or codes, since when, who is affected"
        />
      </label>

      <div className="row2">
        <label>
          Application
          <input list="apps" value={form.application} onChange={set("application")} placeholder="Optional" />
          <datalist id="apps">
            {applications.map((a) => <option key={a} value={a} />)}
          </datalist>
        </label>
        <label>
          Environment
          <select value={form.environment} onChange={set("environment")}>
            <option value="">Unknown</option>
            <option value="prod">Production</option>
            <option value="uat">UAT</option>
            <option value="dev">Dev</option>
          </select>
        </label>
      </div>

      <div className="actions">
        <button type="submit" className="primary" disabled={!canSubmit}>
          {loading ? "Analyzing…" : "Analyze ticket"}
        </button>
        <button type="button" className="ghost" onClick={() => setForm(EMPTY)} disabled={loading}>
          Clear
        </button>
      </div>
    </form>
  );
}
