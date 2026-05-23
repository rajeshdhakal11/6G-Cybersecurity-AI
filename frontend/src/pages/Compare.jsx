import React, { useState, useEffect } from "react";
import Upload from "../components/Upload";
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  ResponsiveContainer, Tooltip, Legend,
} from "recharts";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:5000/api";
const MODELS   = ["rf", "svm", "lstm", "cnn", "autoencoder"];
const COLORS   = ["#4a90d9", "#27ae60", "#e74c3c", "#e67e22", "#8e44ad"];

export default function Compare() {
  const [file, setFile]           = useState(null);
  const [available, setAvailable] = useState([]);
  const [selected, setSelected]   = useState(["rf"]);
  const [results, setResults]     = useState({});
  const [loading, setLoading]     = useState(false);
  const [error, setError]         = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/models`)
      .then((r) => r.json())
      .then((d) => setAvailable(d.available_models || MODELS))
      .catch(() => setAvailable(MODELS));
  }, []);

  const toggleModel = (m) => {
    setSelected((prev) =>
      prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]
    );
  };

  const handleFile = (f) => setFile(f);

  const runComparison = async () => {
    if (!file || selected.length === 0) return;
    setLoading(true);
    setError(null);
    setResults({});
    const out = {};
    for (const m of selected) {
      const fd = new FormData();
      fd.append("file", file);
      try {
        const resp = await fetch(`${API_BASE}/predict?model=${m}`, { method: "POST", body: fd });
        const contentType = resp.headers.get("content-type") || "";
        const payload = contentType.includes("application/json") ? await resp.json() : null;
        if (!resp.ok) {
          throw new Error(payload?.error || `Request failed (${resp.status})`);
        }
        if (!payload) {
          throw new Error("API returned non-JSON response");
        }
        out[m] = payload;
      } catch (e) {
        out[m] = { error: e.message };
      }
    }
    setResults(out);
    setLoading(false);
  };

  // Build radar chart data
  const radarData = ["Attack Rate", "Normal Rate"].map((label) => {
    const entry = { metric: label };
    selected.forEach((m) => {
      if (results[m] && !results[m].error) {
        const t = results[m].total || 1;
        entry[m] = label === "Attack Rate"
          ? parseFloat(((results[m].attacks / t) * 100).toFixed(1))
          : parseFloat(((results[m].normal  / t) * 100).toFixed(1));
      }
    });
    return entry;
  });

  return (
    <div className="page-container">
      <h1>Model Comparison</h1>
      <p className="subtitle">Run the same file through multiple models side-by-side</p>

      <div className="compare-controls">
        <div>
          <label><strong>Select models to compare:</strong></label>
          <div className="model-checkbox-row">
            {available.map((m, i) => (
              <label key={m} className="checkbox-label">
                <input
                  type="checkbox"
                  checked={selected.includes(m)}
                  onChange={() => toggleModel(m)}
                />
                <span style={{ color: COLORS[i % COLORS.length] }}>{m.toUpperCase()}</span>
              </label>
            ))}
          </div>
        </div>
        <Upload onUpload={handleFile} loading={loading} />
        <button
          className="btn-primary"
          onClick={runComparison}
          disabled={!file || selected.length === 0 || loading}
          style={{ marginTop: "0.5rem" }}
        >
          {loading ? "Running…" : "Compare Models"}
        </button>
      </div>

      {error && <div className="error-msg"><strong>Error:</strong> {error}</div>}

      {Object.keys(results).length > 0 && (
        <>
          {/* Summary cards */}
          <div className="compare-grid">
            {selected.map((m, i) => {
              const r = results[m];
              if (!r) return null;
              if (r.error) return (
                <div key={m} className="compare-card" style={{ borderTop: `4px solid ${COLORS[i]}` }}>
                  <h3>{m.toUpperCase()}</h3>
                  <p className="error-msg">{r.error}</p>
                </div>
              );
              const pct = r.total > 0 ? ((r.attacks / r.total) * 100).toFixed(1) : 0;
              return (
                <div key={m} className="compare-card" style={{ borderTop: `4px solid ${COLORS[i]}` }}>
                  <h3 style={{ color: COLORS[i] }}>{m.toUpperCase()}</h3>
                  <p className="stat-value" style={{ color: COLORS[i] }}>{pct}%</p>
                  <p className="stat-label">Attack Rate</p>
                  <hr />
                  <p style={{ margin: "0.3rem 0" }}>Total: <strong>{r.total}</strong></p>
                  <p style={{ margin: "0.3rem 0", color: "#27ae60" }}>Normal: <strong>{r.normal}</strong></p>
                  <p style={{ margin: "0.3rem 0", color: "#e74c3c" }}>Attacks: <strong>{r.attacks}</strong></p>
                </div>
              );
            })}
          </div>

          {/* Radar chart */}
          <div className="dashboard" style={{ marginTop: "1rem" }}>
            <h3>Model Agreement Radar</h3>
            <ResponsiveContainer width="100%" height={300}>
              <RadarChart data={radarData}>
                <PolarGrid />
                <PolarAngleAxis dataKey="metric" />
                <PolarRadiusAxis angle={30} domain={[0, 100]} />
                {selected.map((m, i) => (
                  <Radar key={m} name={m.toUpperCase()} dataKey={m}
                    stroke={COLORS[i]} fill={COLORS[i]} fillOpacity={0.15} />
                ))}
                <Tooltip />
                <Legend />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </>
      )}
    </div>
  );
}
