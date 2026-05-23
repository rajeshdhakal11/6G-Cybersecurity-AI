import React, { useState, useRef, useEffect } from "react";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:5000/api";
const DATA_OPTIONS = [
  { label: "Sample test (10 rows)", value: "data/sample_test.csv" },
  { label: "KDDTest+ (full dataset)", value: "data/raw/KDDTest+.csv" },
];

export default function LiveStream() {
  const [model, setModel]       = useState("rf");
  const [dataPath, setDataPath] = useState(DATA_OPTIONS[0].value);
  const [interval, setInterval] = useState(0.3);
  const [maxRows, setMaxRows]   = useState(100);
  const [events, setEvents]     = useState([]);
  const [running, setRunning]   = useState(false);
  const [stats, setStats]       = useState({ total: 0, attacks: 0 });
  const esRef     = useRef(null);
  const tableRef  = useRef(null);

  const startStream = () => {
    if (esRef.current) esRef.current.close();
    setEvents([]);
    setStats({ total: 0, attacks: 0 });
    setRunning(true);

    const url = `${API_BASE}/stream?model=${model}&data=${encodeURIComponent(dataPath)}&interval=${interval}&max_rows=${maxRows}`;
    const es  = new EventSource(url);
    esRef.current = es;

    es.onmessage = (e) => {
      const d = JSON.parse(e.data);
      if (d.status === "done") {
        setRunning(false);
        es.close();
        return;
      }
      setEvents((prev) => [d, ...prev.slice(0, 499)]);
      setStats((prev) => ({
        total:   prev.total   + 1,
        attacks: prev.attacks + (d.prediction === 1 ? 1 : 0),
      }));
    };

    es.onerror = () => {
      setRunning(false);
      es.close();
    };
  };

  const stopStream = () => {
    if (esRef.current) esRef.current.close();
    setRunning(false);
  };

  // Auto-scroll to top of new rows
  useEffect(() => {
    if (tableRef.current) tableRef.current.scrollTop = 0;
  }, [events.length]);

  return (
    <div className="page-container">
      <h1>Live Detection Stream</h1>
      <p className="subtitle">Row-by-row real-time intrusion detection via Server-Sent Events</p>

      <div className="stream-controls">
        <label>
          Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {["rf", "svm", "lstm", "cnn"].map((m) => (
              <option key={m} value={m}>{m.toUpperCase()}</option>
            ))}
          </select>
        </label>

        <label>
          Data source
          <select value={dataPath} onChange={(e) => setDataPath(e.target.value)}>
            {DATA_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>{o.label}</option>
            ))}
          </select>
        </label>

        <label>
          Interval (s)
          <input
            type="number" min="0.05" max="5" step="0.05"
            value={interval}
            onChange={(e) => setInterval(parseFloat(e.target.value))}
            style={{ width: 70 }}
          />
        </label>

        <label>
          Max rows
          <input
            type="number" min="10" max="500" step="10"
            value={maxRows}
            onChange={(e) => setMaxRows(parseInt(e.target.value))}
            style={{ width: 80 }}
          />
        </label>

        {running ? (
          <button className="btn-danger" onClick={stopStream}>Stop</button>
        ) : (
          <button className="btn-primary" onClick={startStream}>Start Stream</button>
        )}
      </div>

      {/* Live stats */}
      <div className="stats-grid" style={{ margin: "1rem 0" }}>
        <div className="stat-card" style={{ borderTop: "4px solid #4a90d9" }}>
          <p className="stat-value" style={{ color: "#4a90d9" }}>{stats.total}</p>
          <p className="stat-label">Rows Processed</p>
        </div>
        <div className="stat-card" style={{ borderTop: "4px solid #27ae60" }}>
          <p className="stat-value" style={{ color: "#27ae60" }}>{stats.total - stats.attacks}</p>
          <p className="stat-label">Normal</p>
        </div>
        <div className="stat-card" style={{ borderTop: "4px solid #e74c3c" }}>
          <p className="stat-value" style={{ color: "#e74c3c" }}>{stats.attacks}</p>
          <p className="stat-label">Attacks</p>
        </div>
        <div className="stat-card" style={{ borderTop: "4px solid #e67e22" }}>
          <p className="stat-value" style={{ color: "#e67e22" }}>
            {stats.total > 0 ? ((stats.attacks / stats.total) * 100).toFixed(1) + "%" : "—"}
          </p>
          <p className="stat-label">Attack Rate</p>
        </div>
      </div>

      {/* Live feed table */}
      <div className="dashboard">
        <h3 style={{ marginTop: 0 }}>
          Live Feed {running && <span className="pulse-dot" />}
        </h3>
        <div className="table-wrapper" style={{ maxHeight: 420, overflowY: "auto" }} ref={tableRef}>
          <table className="alerts-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Label</th>
                <th>Confidence</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {events.length === 0 && !running && (
                <tr><td colSpan={4} style={{ textAlign: "center", color: "#888" }}>
                  Configure options above and press Start Stream
                </td></tr>
              )}
              {events.map((ev, i) => (
                <tr key={i} className={ev.prediction === 1 ? "row-attack" : ""}>
                  <td>{ev.row}</td>
                  <td>
                    <span className={`badge ${ev.prediction === 1 ? "badge-danger" : "badge-success"}`}>
                      {ev.label?.toUpperCase()}
                    </span>
                  </td>
                  <td>{(ev.confidence * 100).toFixed(1)}%</td>
                  <td>{ev.prediction === 1 ? "⚠ THREAT" : "✓ Safe"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
