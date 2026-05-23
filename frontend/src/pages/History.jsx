import React, { useState, useEffect } from "react";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:5000/api";

export default function History() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState(null);

  const load = () => {
    setLoading(true);
    setError(null);
    fetch(`${API_BASE}/history`)
      .then(async (r) => {
        const contentType = r.headers.get("content-type") || "";
        if (!r.ok) {
          throw new Error(`API request failed (${r.status})`);
        }
        if (!contentType.includes("application/json")) {
          throw new Error("API returned non-JSON response. Check backend server.");
        }
        return r.json();
      })
      .then((d) => { setHistory(d.history || []); setLoading(false); })
      .catch((e) => { setError(e.message); setLoading(false); });
  };

  useEffect(() => { load(); }, []);

  const clearHistory = async () => {
    if (!window.confirm("Clear all prediction history?")) return;
    try {
      const r = await fetch(`${API_BASE}/history`, { method: "DELETE" });
      if (!r.ok) throw new Error(`Failed to clear history (${r.status})`);
      setHistory([]);
      setError(null);
    } catch (e) {
      setError(e.message || "Failed to clear history");
    }
  };

  return (
    <div className="page-container">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1>Prediction History</h1>
          <p className="subtitle">Last 200 predictions made through the API</p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem" }}>
          <button className="btn-secondary" onClick={load}>Refresh</button>
          <button className="btn-danger" onClick={clearHistory} disabled={history.length === 0}>
            Clear All
          </button>
        </div>
      </div>

      {error   && <div className="error-msg"><strong>Error:</strong> {error}</div>}
      {loading && <p style={{ color: "#888" }}>Loading…</p>}

      {!loading && history.length === 0 && (
        <div className="no-alerts">No prediction history yet. Upload a file on the Home page.</div>
      )}

      {history.length > 0 && (
        <div className="dashboard" style={{ marginTop: "1rem" }}>
          <div className="table-wrapper">
            <table className="alerts-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Timestamp</th>
                  <th>File</th>
                  <th>Model</th>
                  <th>Total</th>
                  <th>Normal</th>
                  <th>Attacks</th>
                  <th>Attack %</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h, i) => {
                  const pct = h.total > 0 ? ((h.attacks / h.total) * 100).toFixed(1) : "0.0";
                  return (
                    <tr key={h.id || i}>
                      <td>{i + 1}</td>
                      <td style={{ whiteSpace: "nowrap", fontSize: "0.85rem" }}>{h.timestamp}</td>
                      <td style={{ maxWidth: 180, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {h.filename}
                      </td>
                      <td>
                        <span className="badge badge-info">{h.model?.toUpperCase()}</span>
                      </td>
                      <td>{h.total}</td>
                      <td style={{ color: "#27ae60" }}><strong>{h.normal}</strong></td>
                      <td style={{ color: "#e74c3c" }}><strong>{h.attacks}</strong></td>
                      <td>
                        <span className={`badge ${parseFloat(pct) > 30 ? "badge-danger" : "badge-info"}`}>
                          {pct}%
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
