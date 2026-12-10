// FAKE backend for UI development and demo backup.
// Every number here is made up. The UI shows a "Mock data" badge while this is used.
// It follows the same role rules the real backend must follow:
//   L1    -> restricted tickets hidden, emails/phones/IPs masked, no audit log, no exports
//   L2    -> restricted tickets visible, full text, no audit log, no exports
//   Admin -> everything, including audit log and exports
import { maskSensitive } from "../utils/mask.js";

const wait = (ms = 500) => new Promise((r) => setTimeout(r, ms));
const now = () => new Date().toISOString();
const isL1 = (user) => !user || user.role === "L1";
const isAdmin = (user) => user && user.role === "Admin";
const view = (text, user) => (isL1(user) ? maskSensitive(text) : text || "");

const HISTORY = [
  { ticket_id: "INC100245", subject: "VPN drops every few minutes", body: "GlobalProtect disconnects every 5-10 min, error 809.", category: "Network", subcategory: "VPN", priority: "Medium", application: "VPN", environment: "prod", assignment_group: "Network-L2", status: "Resolved", created_at: "2026-10-02T09:14:00", resolution: "Updated VPN client to latest approved version and reset network adapter. Issue resolved.", restricted: false },
  { ticket_id: "INC100311", subject: "Cannot connect to VPN from home", body: "VPN error 809 on home Wi-Fi, office network works.", category: "Network", subcategory: "VPN", priority: "Medium", application: "VPN", environment: "prod", assignment_group: "Network-L2", status: "Resolved", created_at: "2026-10-11T18:40:00", resolution: "Switched VPN protocol to SSL in client settings because the home router 192.168.1.1 blocked IPSec.", restricted: false },
  { ticket_id: "INC100402", subject: "VPN slow after Windows update", body: "After update VPN connects but is very slow.", category: "Network", subcategory: "VPN", priority: "Low", application: "VPN", environment: "prod", assignment_group: "Network-L1", status: "Resolved", created_at: "2026-10-20T11:05:00", resolution: "Reinstalled VPN client and network driver after Windows update.", restricted: false },
  { ticket_id: "INC100518", subject: "Account locked after password change", body: "User locked out of laptop and email after changing password. Call back on +91 98450 12345 or mail priya.n@contoso.com.", category: "Access & Identity", subcategory: "Account locked", priority: "High", application: "Active Directory", environment: "prod", assignment_group: "IAM-L1", status: "Resolved", created_at: "2026-10-05T08:30:00", resolution: "Unlocked account in AD, removed old cached credentials from Credential Manager on phone and laptop.", restricted: false },
  { ticket_id: "INC100533", subject: "MFA prompt not received", body: "Authenticator app not getting push for login.", category: "Access & Identity", subcategory: "MFA", priority: "Medium", application: "Active Directory", environment: "prod", assignment_group: "IAM-L1", status: "Resolved", created_at: "2026-10-14T10:12:00", resolution: "Re-registered MFA device and synced phone time.", restricted: false },
  { ticket_id: "INC100610", subject: "Outlook keeps asking for password", body: "Outlook password prompt loops, webmail works fine.", category: "Email & Collaboration", subcategory: "Outlook", priority: "Medium", application: "Outlook", environment: "prod", assignment_group: "Messaging-L1", status: "Resolved", created_at: "2026-10-08T13:22:00", resolution: "Cleared cached Outlook credentials and recreated mail profile.", restricted: false },
  { ticket_id: "INC100644", subject: "Teams calls dropping", body: "Teams meetings disconnect after a few minutes.", category: "Email & Collaboration", subcategory: "Teams", priority: "Low", application: "Teams", environment: "prod", assignment_group: "Messaging-L1", status: "Resolved", created_at: "2026-10-18T15:47:00", resolution: "Cleared Teams cache and updated client.", restricted: false },
  { ticket_id: "INC100702", subject: "Printer offline on floor 3", body: "Shared printer shows offline for all users on floor 3.", category: "Hardware", subcategory: "Printer", priority: "Medium", application: "Printer", environment: "prod", assignment_group: "Desktop-L1", status: "Resolved", created_at: "2026-10-09T09:01:00", resolution: "Restarted print spooler on print server 10.24.3.17 and re-added printer queue.", restricted: false },
  { ticket_id: "INC100815", subject: "SAP login fails ORA-12541", body: "SAP shows ORA-12541 TNS no listener for all users.", category: "Application", subcategory: "ERP", priority: "High", application: "SAP", environment: "prod", assignment_group: "SAP-Basis", status: "Resolved", created_at: "2026-10-21T07:55:00", resolution: "Restarted Oracle listener on DB host and checked listener.ora.", restricted: true },
  { ticket_id: "INC100901", subject: "VPN disconnects for whole team", body: "Several users report VPN drops since 10am.", category: "Network", subcategory: "VPN", priority: "High", application: "VPN", environment: "prod", assignment_group: "Network-L2", status: "Open", created_at: "2026-12-10T10:20:00", resolution: "", restricted: false },
];

const KB = [
  { source_id: "KB004", title: "Reset network adapter (Windows)", excerpt: "Open Settings > Network > Network reset, restart, then reconnect VPN." },
  { source_id: "KB011", title: "Unlock AD account and clear cached credentials", excerpt: "Unlock in AD, then remove saved passwords from Credential Manager and mobile mail apps." },
  { source_id: "KB017", title: "Recreate Outlook profile", excerpt: "Control Panel > Mail > Show Profiles > Add, set as default, restart Outlook." },
];

const RULES = [
  { words: ["vpn", "809", "globalprotect"], category: "Network", subcategory: "VPN", group: "Network-L2", kb: "KB004", fixTitle: "Update VPN client and reset network adapter" },
  { words: ["password", "locked", "login", "mfa", "account"], category: "Access & Identity", subcategory: "Account locked", group: "IAM-L1", kb: "KB011", fixTitle: "Unlock account and clear cached credentials" },
  { words: ["outlook", "email", "mail", "teams"], category: "Email & Collaboration", subcategory: "Outlook", group: "Messaging-L1", kb: "KB017", fixTitle: "Clear cached credentials and recreate Outlook profile" },
  { words: ["printer", "print"], category: "Hardware", subcategory: "Printer", group: "Desktop-L1", kb: null, fixTitle: "Restart print spooler and re-add printer" },
];

const audit = [];
let counter = 2000;

const visibleHistory = (user) => HISTORY.filter((h) => !h.restricted || !isL1(user));

function similarRow(h, user, score, isDuplicate) {
  return {
    ticket_id: h.ticket_id,
    subject: view(h.subject, user),
    category: h.category,
    priority: h.priority,
    application: h.application,
    status: h.status,
    created_at: h.created_at,
    resolution: view(h.resolution, user),
    score,
    is_duplicate: isDuplicate,
  };
}

export async function analyzeTicket(t, user) {
  const created_at = now();
  await wait(700);
  const text = `${t.title} ${t.description}`.toLowerCase();
  const rule = RULES.find((r) => r.words.some((w) => text.includes(w)));
  const tooShort = (t.description || "").trim().length < 25;
  const urgent = ["outage", "all users", "production down", "whole team"].find((w) => text.includes(w));
  const ticket_id = `INC${102000 + counter}`;
  const analysis_id = `AN-${String(++counter).padStart(6, "0")}`;
  const timestamps = { created_at, recommendation_at: now() };
  const pool = visibleHistory(user);

  // Weak case -> Low confidence, no fix (FR-05)
  if (!rule || tooShort) {
    const result = {
      ticket_id, analysis_id, timestamps,
      classification: {
        category: { label: rule ? rule.category : "Application", confidence: 0.34, top_words: text.split(/\s+/).filter(Boolean).slice(0, 3) },
        subcategory: { label: rule ? rule.subcategory : "Other", confidence: 0.22 },
        priority: { label: "Medium", confidence: 0.41, rule_fired: null },
        type: { label: "Incident", confidence: 0.55 },
      },
      similar_tickets: pool.slice(5, 7).map((h, i) => similarRow(h, user, +(0.31 - i * 0.04).toFixed(2), false)),
      recommendation: { paths: [], evidence: [] },
      confidence: { score: 0.32, band: "low", signals: { C: 0.34, S: 0.31, A: 0.2, G: 0 }, reason: tooShort ? "Description is too short to match reliably" : "No similar resolved tickets found" },
      escalation: { suggested_group: rule ? rule.group : "ServiceDesk-L2", clarifying_question: "Which application is affected, and do you see an error message or code?" },
    };
    logAudit(t, result, user);
    return result;
  }

  const matches = pool.filter((h) => h.category === rule.category);
  const similar = matches.slice(0, 5).map((h, i) => similarRow(h, user, +(0.84 - i * 0.07).toFixed(2), h.status === "Open"));
  const resolved = matches.filter((h) => h.status === "Resolved").slice(0, 2);
  const kb = KB.find((k) => k.source_id === rule.kb);
  const evidence = [
    ...resolved.map((h) => ({ source_id: h.ticket_id, source_type: "ticket", excerpt: view(h.resolution, user), why: `Resolved ticket with the same ${rule.subcategory} symptom on ${h.application}` })),
    ...(kb ? [{ source_id: kb.source_id, source_type: "kb", excerpt: kb.excerpt, why: `Approved knowledge article: ${kb.title}` }] : []),
  ];
  const steps = evidence.map((e) => ({ text: e.excerpt.split(". ")[0].replace(/\.$/, ""), citations: [e.source_id], verified: true }));
  const band = urgent ? "medium" : "high";

  const result = {
    ticket_id, analysis_id, timestamps,
    classification: {
      category: { label: rule.category, confidence: 0.86, top_words: rule.words.filter((w) => text.includes(w)).slice(0, 3) },
      subcategory: { label: rule.subcategory, confidence: 0.78 },
      priority: { label: urgent ? "High" : "Medium", confidence: urgent ? 0.9 : 0.61, rule_fired: urgent ? `keyword "${urgent}"` : null },
      type: { label: "Incident", confidence: 0.83 },
    },
    similar_tickets: similar,
    recommendation: { paths: [{ path_id: "path-1", title: rule.fixTitle, steps }], evidence },
    confidence: {
      score: band === "high" ? 0.81 : 0.66,
      band,
      signals: { C: 0.86, S: 0.84, A: band === "high" ? 0.8 : 0.6, G: 1.0 },
      reason: band === "high" ? "Strong match; 4 of 5 similar tickets agree" : "Possible wider incident; open duplicate found, please verify",
    },
    escalation: { suggested_group: rule.group, clarifying_question: null },
  };
  logAudit(t, result, user);
  return result;
}

function logAudit(input, r, user) {
  const c = r.classification;
  audit.unshift({
    analysis_id: r.analysis_id,
    ticket_id: r.ticket_id,
    created_at: r.timestamps.created_at,
    analyst_id: user?.id || "unknown",
    role: user?.role || "unknown",
    input: { title: input.title, description: input.description, application: input.application || "", environment: input.environment || "" },
    classification: { category: c.category, subcategory: c.subcategory, priority: c.priority, type: c.type },
    evidence: r.recommendation.evidence.map(({ source_id, source_type, excerpt, why }) => ({ source_id, source_type, excerpt, why })),
    recommendation: r.recommendation.paths.length
      ? { paths: r.recommendation.paths.map((p) => ({ title: p.title, steps: p.steps.map((s) => ({ text: s.text, citations: s.citations })) })) }
      : null,
    confidence: { score: r.confidence.score, band: r.confidence.band },
    recommendation_at: r.timestamps.recommendation_at,
    recommendation_shown_at: null,
    decision: null,
    resolved_at: null,
    resolution_note: null,
  });
}

export async function recordDecision(ticketId, body, user) {
  await wait(200);
  const decided_at = now();
  const row = audit.find((r) => r.analysis_id === body.analysis_id);
  if (row) {
    row.decision = {
      value: body.decision,
      by: user?.id || body.reviewer,
      at: decided_at,
      escalate_to: body.escalate_to || null,
      edited_text: body.edited_text || null,
      reason: body.reason || null,
    };
    row.recommendation_shown_at = row.recommendation_shown_at || body.recommendation_shown_at || null;
  }
  return { status: "ok", decided_at };
}

export async function resolveTicket(ticketId, body, user) {
  await wait(200);
  const resolved_at = now();
  const row = audit.find((r) => r.analysis_id === body.analysis_id);
  let minutes = null;
  if (row) {
    row.resolved_at = resolved_at;
    row.resolution_note = body.resolution_note || "";
    row.recommendation_shown_at = row.recommendation_shown_at || body.recommendation_shown_at || null;
    minutes = +((Date.parse(resolved_at) - Date.parse(row.created_at)) / 60000).toFixed(1);
  }
  return { status: "ok", resolved_at, time_to_resolve_minutes: minutes };
}

export async function searchTickets(p = {}, user) {
  await wait(300);
  const q = (p.q || "").toLowerCase();
  const results = visibleHistory(user)
    .filter((h) =>
      (!q || `${h.subject} ${h.body} ${h.resolution}`.toLowerCase().includes(q)) &&
      ["application", "category", "status", "assignment_group", "environment"].every((k) => !p[k] || h[k] === p[k]) &&
      (!p.date_from || h.created_at >= p.date_from) &&
      (!p.date_to || h.created_at <= `${p.date_to}T23:59:59`)
    )
    .map(({ restricted, ...h }) => ({
      ...h,
      subject: view(h.subject, user),
      body: view(h.body, user),
      resolution: view(h.resolution, user),
      score: q ? 0.7 : null,
    }));
  return { results, total: results.length };
}

export async function getFilters() {
  await wait(100);
  const uniq = (k) => [...new Set(HISTORY.map((h) => h[k]))].sort();
  return {
    application: uniq("application"),
    category: uniq("category"),
    status: uniq("status"),
    assignment_group: uniq("assignment_group"),
    environment: uniq("environment"),
  };
}

export async function ok(body) {
  await wait(200);
  return { status: "ok", received: body };
}

const ADMIN_ONLY = "403: Audit log is available to Admin only";

export async function getAudit(user) {
  await wait(200);
  if (!isAdmin(user)) throw new Error(ADMIN_ONLY);
  return { rows: structuredClone(audit) };
}

export function exportAudit(format, user) {
  if (!isAdmin(user)) throw new Error(ADMIN_ONLY);
  if (format === "json") return new Blob([JSON.stringify(audit, null, 2)], { type: "application/json" });
  const cols = ["analysis_id", "ticket_id", "created_at", "analyst_id", "role", "input", "classification", "evidence", "recommendation", "confidence", "recommendation_at", "recommendation_shown_at", "decision", "resolved_at", "resolution_note"];
  const cell = (v) => {
    const s = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
    return `"${s.replace(/"/g, '""')}"`;
  };
  const lines = [cols.join(","), ...audit.map((r) => cols.map((c) => cell(r[c])).join(","))];
  return new Blob([lines.join("\n")], { type: "text/csv" });
}

export async function getMttr() {
  await wait(300);
  return {
    simulated: true,
    manual_hours: 9.6,
    assisted_hours: 6.1,
    reduction_pct: 36.5,
    n_manual: 20,
    n_assisted: 20,
    by_priority: [
      { priority: "High", manual_hours: 4.2, assisted_hours: 2.9 },
      { priority: "Medium", manual_hours: 8.8, assisted_hours: 5.6 },
      { priority: "Low", manual_hours: 15.8, assisted_hours: 9.8 },
    ],
  };
}

// Scores computed from a confusion matrix (rows = true, columns = predicted)
function target(labels, confusion) {
  const total = confusion.flat().reduce((a, b) => a + b, 0);
  const per_class = labels.map((label, i) => {
    const tp = confusion[i][i];
    const support = confusion[i].reduce((a, b) => a + b, 0);
    const predicted = confusion.reduce((a, row) => a + row[i], 0);
    const precision = predicted ? tp / predicted : 0;
    const recall = support ? tp / support : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    return { label, precision: +precision.toFixed(3), recall: +recall.toFixed(3), f1: +f1.toFixed(3), support };
  });
  const accuracy = labels.reduce((a, _, i) => a + confusion[i][i], 0) / total;
  const macro_f1 = per_class.reduce((a, c) => a + c.f1, 0) / per_class.length;
  return { accuracy: +accuracy.toFixed(3), macro_f1: +macro_f1.toFixed(3), labels, confusion, per_class };
}

export async function getEval() {
  await wait(300);
  const category = target(
    ["Network", "Access & Identity", "Email & Collab.", "Hardware", "Application"],
    [[62, 4, 3, 1, 5], [3, 70, 6, 0, 4], [2, 7, 55, 1, 6], [1, 0, 2, 38, 4], [6, 5, 8, 3, 64]]
  );
  const subcategory = target(
    ["VPN", "Wi-Fi", "Account locked", "MFA", "Outlook", "Teams"],
    [[38, 3, 0, 1, 0, 1], [5, 30, 0, 0, 1, 2], [0, 0, 35, 6, 2, 0], [1, 0, 7, 28, 1, 0], [0, 1, 2, 1, 33, 5], [1, 2, 0, 0, 6, 27]]
  );
  const priority = target(["High", "Medium", "Low"], [[48, 17, 3], [14, 96, 22], [4, 25, 71]]);
  return {
    classification: {
      // old fields (category only) kept for backward compatibility
      accuracy: category.accuracy,
      macro_f1: category.macro_f1,
      labels: category.labels,
      confusion: category.confusion,
      targets: { category, subcategory, priority },
    },
    retrieval: {
      recall_at_5: 0.81,
      mrr: 0.63,
      ablation: [
        { method: "BM25 only", recall_at_5: 0.64, mrr: 0.47 },
        { method: "Vector only", recall_at_5: 0.73, mrr: 0.55 },
        { method: "Hybrid (RRF)", recall_at_5: 0.81, mrr: 0.63 },
      ],
    },
    fallback: { vague_cases: 10, flagged_low: 9 },
  };
}
