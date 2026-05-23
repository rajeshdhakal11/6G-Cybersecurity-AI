import React, { useState, useEffect } from "react";
import Upload from "../components/Upload";
import Alerts from "../components/Alerts";
import Dashboard from "../components/Dashboard";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:5000/api";

export default function Home() {
  const [results, setResults]       = useState(null);
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState(null);
  const [models, setModels]         = useState([]);
  const [health, setHealth]         = useState(null);
  const [selectedModel, setSelectedModel] = useState("rf");
  const [threshold, setThreshold]   = useState(0.5);
  const [lastFile, setLastFile]     = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/models`)
      .then((r) => r.json())
      .then((data) => setModels(data.available_models || []))
      .catch(() => setModels(["rf"]));

    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: "down", history_backend: "unknown" }));
  }, []);

  const handleUpload = async (file) => {
    setLastFile(file);
    setLoading(true);
    setError(null);
    setResults(null);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const resp = await fetch(`${API_BASE}/predict?model=${selectedModel}`, {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.error || "Prediction failed");
      }
      const data = await resp.json();
      setResults(data);
    } catch (err) {
      setError(err.message === "Failed to fetch"
        ? "Cannot reach the API server. Make sure the backend is running on port 5000."
        : err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleExport = async () => {
    if (!lastFile) return;
    const formData = new FormData();
    formData.append("file", lastFile);
    try {
      const resp = await fetch(`${API_BASE}/export?model=${selectedModel}`, {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) throw new Error("Export failed");
      const blob = await resp.blob();
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement("a");
      a.href     = url;
      a.download = `results_${selectedModel}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="home-container">
      <h1>Network Intrusion Detection</h1>
      <p className="subtitle">Upload network traffic CSV for AI-powered threat analysis</p>
      {health && (
        <div className="backend-status-row">
          <span className={`badge ${health.status === "ok" ? "badge-success" : "badge-danger"}`}>
            API: {health.status === "ok" ? "online" : "offline"}
          </span>
          <span className="badge badge-info">
            History: {(health.history_backend || "unknown").toUpperCase()}
          </span>
          {health.database_name && (
            <span className="badge badge-medium">
              DB: {health.database_name}
            </span>
          )}
        </div>
      )}

      <div className="model-selector">
        <label htmlFor="model-select">Model: </label>
        <select
          id="model-select"
          value={selectedModel}
          onChange={(e) => setSelectedModel(e.target.value)}
        >
          {(models.length > 0 ? models : ["rf", "svm", "lstm", "cnn", "autoencoder"]).map((m) => (
            <option key={m} value={m}>{m.toUpperCase()}</option>
          ))}
        </select>
      </div>

      <Upload onUpload={handleUpload} loading={loading} />

      {error && (
        <div className="error-msg">
          <strong>Error:</strong> {error}
        </div>
      )}

      {results && (
        <Dashboard
          results={results}
          threshold={threshold}
          onThresholdChange={setThreshold}
          onExport={handleExport}
        />
      )}
      {results && <Alerts records={results.records} threshold={threshold} />}
    </div>
  );
}
