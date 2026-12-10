import { useState } from "react";
import AnalyzePage from "./pages/AnalyzePage.jsx";
import SearchPage from "./pages/SearchPage.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import { USE_MOCK, setCurrentUser } from "./api/client.js";

const PAGES = [
  { id: "analyze", label: "Analyze ticket" },
  { id: "search", label: "Search history" },
  { id: "dashboard", label: "Dashboard" },
];

// Fixed demo users. The analyst ID is not editable, so the audit trail can be trusted.
// L1: masked sensitive fields, no restricted tickets, no audit log or exports.
// L2: full ticket detail incl. restricted tickets. Admin: everything plus audit log and exports.
const DEMO_USERS = [
  { id: "analyst01", role: "L1" },
  { id: "analyst02", role: "L2" },
  { id: "admin01", role: "Admin" },
];

export default function App() {
  const [page, setPage] = useState("analyze");
  const [user, setUser] = useState(DEMO_USERS[0]);

  // Keep the API client in step with the signed-in user (sent as headers on every call).
  // Done during render so child pages never call the API with an old user.
  setCurrentUser(user);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">IT</span>
          <div>
            <strong>IT Ticket Assistant</strong>
            <small>Analyze · Find similar · Recommend with evidence</small>
          </div>
          {USE_MOCK && <span className="badge warn" title="Set VITE_USE_MOCK=false to use the real backend">Mock data</span>}
        </div>

        <nav className="tabs">
          {PAGES.map((p) => (
            <button key={p.id} className={page === p.id ? "tab active" : "tab"} onClick={() => setPage(p.id)}>
              {p.label}
            </button>
          ))}
        </nav>

        <div className="user">
          <label className="signed-in">
            Signed in as
            <select
              aria-label="Signed in as"
              value={user.id}
              onChange={(e) => setUser(DEMO_USERS.find((u) => u.id === e.target.value))}
            >
              {DEMO_USERS.map((u) => (
                <option key={u.id} value={u.id}>{u.id} ({u.role})</option>
              ))}
            </select>
          </label>
          <span className={`badge role-${user.role.toLowerCase()}`} title="Role (read-only)">{user.role}</span>
        </div>
      </header>

      <main className="content">
        {/* key={user.id}: switching user clears what the previous role was allowed to see */}
        <div hidden={page !== "analyze"}><AnalyzePage key={`a-${user.id}`} user={user} /></div>
        <div hidden={page !== "search"}><SearchPage key={`s-${user.id}`} user={user} /></div>
        {page === "dashboard" && <DashboardPage key={`d-${user.id}`} user={user} />}
      </main>
    </div>
  );
}
