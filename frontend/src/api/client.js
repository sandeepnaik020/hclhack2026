// One place for every backend call.
// If VITE_USE_MOCK is "true" (the default), fake data from mock.js is used instead,
// so the UI works before the backend is ready.
import * as mock from "./mock.js";

export const USE_MOCK = (import.meta.env.VITE_USE_MOCK ?? "true") === "true";
const BASE = "/api";

// The signed-in demo user. Sent to the backend on every call as headers,
// so the backend can apply role rules (masking, restricted tickets, audit access).
let currentUser = { id: "analyst01", role: "L1" };
export function setCurrentUser(user) {
  if (user) currentUser = { id: user.id, role: user.role };
}

async function request(path, { method = "GET", body, params } = {}) {
  const url = new URL(BASE + path, window.location.origin);
  if (params) {
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, v);
    });
  }
  const headers = { "X-Analyst-Id": currentUser.id, "X-User-Role": currentUser.role };
  if (body) headers["Content-Type"] = "application/json";
  const res = await fetch(url, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = data.detail ? JSON.stringify(data.detail) : detail;
    } catch {
      /* response was not JSON */
    }
    throw new Error(`${method} ${path} failed (${res.status}): ${detail}`);
  }
  return res;
}

const json = async (...args) => (await request(...args)).json();
const me = () => ({ ...currentUser });

// FR-01 to FR-05, FR-08: run the full pipeline on a new ticket
export const analyzeTicket = (ticket) =>
  USE_MOCK ? mock.analyzeTicket(ticket, me()) : json("/analyze", { method: "POST", body: ticket });

// FR-02, FR-07: search history with filters
export const searchTickets = (params) =>
  USE_MOCK ? mock.searchTickets(params, me()) : json("/search", { params });

// FR-07: values for the filter dropdowns
export const getFilters = () => (USE_MOCK ? mock.getFilters(me()) : json("/filters"));

// FR-06: analyst feedback on a match or a fix
export const sendFeedback = (body) =>
  USE_MOCK ? mock.ok(body) : json("/feedback", { method: "POST", body });

// FR-05, FR-09: accept / edit / reject / escalate. Response: { status, decided_at }
export const sendDecision = (ticketId, body) =>
  USE_MOCK
    ? mock.recordDecision(ticketId, body, me())
    : json(`/tickets/${encodeURIComponent(ticketId)}/decision`, { method: "POST", body });

// FR-09: ticket solved. Response: { status, resolved_at, time_to_resolve_minutes }
export const resolveTicket = (ticketId, body) =>
  USE_MOCK
    ? mock.resolveTicket(ticketId, body, me())
    : json(`/tickets/${encodeURIComponent(ticketId)}/resolve`, { method: "POST", body });

// FR-08: audit log rows (Admin only)
export const getAudit = (params) =>
  USE_MOCK ? mock.getAudit(me()) : json("/audit", { params });

// FR-08: download audit log as a file (csv or json), Admin only
export async function exportAudit(format = "csv") {
  const blob = USE_MOCK
    ? mock.exportAudit(format, me())
    : await (await request("/audit/export", { params: { format } })).blob();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `audit_log.${format}`;
  link.click();
  URL.revokeObjectURL(link.href);
}

// FR-09: MTTR with assistant vs manual baseline
export const getMttr = () => (USE_MOCK ? mock.getMttr() : json("/metrics/mttr"));

// Evaluation report numbers
export const getEval = () => (USE_MOCK ? mock.getEval() : json("/metrics/eval"));
