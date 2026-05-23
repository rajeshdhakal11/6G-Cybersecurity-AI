import React, { useState } from "react";
import Upload from "../components/Upload";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:5000/api";

function ConfusionMatrix({ cm }) {
  if (!cm || cm.length < 2) return null;
  const [[tn, fp], [fn, tp]] = cm;
  return (
    <div className="cm-wrapper">
      <h4>Confusion Matrix</h4>
      <table className="cm-table">
        <thead>
          <tr><th></th><th>Predicted Normal</th><th>Predicted Attack</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Actual Normal</strong></td>
            <td className="cm-tn">{tn} <small>TN</small></td>
            <td className="cm-fp">{fp} <small>FP</small></td>
          </tr>
          <tr>
            <td><strong>Actual Attack</strong></td>
            <td className="cm-fn">{fn} <small>FN</small></td>
            <td className="cm-tp">{tp} <small>TP</small></td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function MetricBar({ label, value, color }) {
  const pct = Math.round(value * 100);
  return (
    <div style={{ marginBottom: "0.7rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
        <span>{label}</span>
        <strong style={{ color }}>{pct}%</strong>
      </div>
      <div className="progress-bar-track">
        <div style={{ height: "100%", width: `${pct}%`, background: color, borderRadius: 99 }} />
      </div>
    </div>
  );
}

export default function Evaluate() {
  const [model, setModel]     = useState("rf");
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  const handleUpload = async (file) => {
    setLoading(true);
    setError(null);
    setMetrics(null);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await fetch(`${API_BASE}/evaluate?model=${model}`, {
        method: "POST",
        body: fd,
      });
      const contentType = resp.headers.get("content-type") || "";
      const payload = contentType.includes("application/json") ? await resp.json() : null;
      if (!resp.ok) {
        throw new Error(payload?.error || `Evaluation failed (${resp.status})`);
      }
      if (!payload) {
        throw new Error("API returned non-JSON response");
      }
      setMetrics(payload);
    } catch (e) {
      setError(e.message === "Failed to fetch"
        ? "Cannot reach the API server. Make sure the backend is running."
        : e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-container">
      <h1>Model Evaluation</h1>
      <p className="subtitle">
        Upload a labelled CSV to measure accuracy, precision, recall and F1.
        The file must have a <code>label</code> column with <em>normal</em> / <em>attack</em> values.
      </p>

      <div className="model-selector" style={{ marginBottom: "0.8rem" }}>
        <label htmlFor="eval-model">Model: </label>
        <select id="eval-model" value={model} onChange={(e) => setModel(e.target.value)}>
          {["rf", "svm", "lstm", "cnn", "autoencoder"].map((m) => (
            <option key={m} value={m}>{m.toUpperCase()}</option>
          ))}
        </select>
      </div>

      <Upload onUpload={handleUpload} loading={loading} />

      {error && <div className="error-msg"><strong>Error:</strong> {error}</div>}

      {metrics && (
        <div className="dashboard" style={{ marginTop: "1rem" }}>
          <h2 style={{ marginTop: 0 }}>
            Results for <span style={{ color: "#4a90d9" }}>{metrics.model?.toUpperCase()}</span>
            <small style={{ fontWeight: 400, color: "#666", marginLeft: 8 }}>
              ({metrics.total} records)
            </small>
          </h2>

          <div className="stats-grid" style={{ marginBottom: "1.2rem" }}>
            <StatCard title="Accuracy"  value={`${(metrics.accuracy  * 100).toFixed(1)}%`} color="#4a90d9" />
            <StatCard title="Precision" value={`${(metrics.precision * 100).toFixed(1)}%`} color="#27ae60" />
            <StatCard title="Recall"    value={`${(metrics.recall    * 100).toFixed(1)}%`} color="#e67e22" />
            <StatCard title="F1 Score"  value={`${(metrics.f1        * 100).toFixed(1)}%`} color="#8e44ad" />
          </div>

          <MetricBar label="Accuracy"  value={metrics.accuracy}  color="#4a90d9" />
          <MetricBar label="Precision" value={metrics.precision} color="#27ae60" />
          <MetricBar label="Recall"    value={metrics.recall}    color="#e67e22" />
          <MetricBar label="F1 Score"  value={metrics.f1}        color="#8e44ad" />

          <ConfusionMatrix cm={metrics.confusion_matrix} />

          <div style={{ marginTop: "0.8rem", color: "#666", fontSize: "0.9rem" }}>
            Actual attacks: <strong>{metrics.attacks_actual}</strong> &nbsp;|&nbsp;
            Predicted attacks: <strong>{metrics.attacks_predicted}</strong>
          </div>
        </div>
      )}
    </div>
  );
}

function StatCard({ title, value, color }) {
  return (
    <div className="stat-card" style={{ borderTop: `4px solid ${color}` }}>
      <p className="stat-value" style={{ color }}>{value}</p>
      <p className="stat-label">{title}</p>
    </div>
  );
}
