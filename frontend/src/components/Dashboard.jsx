import React from "react";
import {
  PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
} from "recharts";

const COLORS = ["#27ae60", "#e74c3c"];

export default function Dashboard({ results, threshold = 0.5, onThresholdChange, onExport }) {
  if (!results) return null;

  // Apply threshold override locally for display
  const records = results.records || [];
  const attacks = records.filter((r) => r.confidence >= threshold && r.prediction === 1).length;
  const normal  = results.total - attacks;
  const attackPct = results.total > 0 ? ((attacks / results.total) * 100).toFixed(1) : 0;

  const pieData = [
    { name: "Normal",  value: normal  },
    { name: "Attacks", value: attacks },
  ];

  // Confidence distribution buckets
  const buckets = [
    { range: "0-20%",  count: 0 },
    { range: "20-40%", count: 0 },
    { range: "40-60%", count: 0 },
    { range: "60-80%", count: 0 },
    { range: "80-100%",count: 0 },
  ];
  records.forEach((r) => {
    const c = r.confidence * 100;
    if      (c < 20) buckets[0].count++;
    else if (c < 40) buckets[1].count++;
    else if (c < 60) buckets[2].count++;
    else if (c < 80) buckets[3].count++;
    else             buckets[4].count++;
  });

  return (
    <div className="dashboard">
      <div className="dashboard-header">
        <h2>Analysis Summary</h2>
        <button className="btn-export" onClick={onExport} title="Download results as CSV">
          ⬇ Export CSV
        </button>
      </div>

      <div className="stats-grid">
        <StatCard title="Total Records"    value={results.total} color="#4a90d9" />
        <StatCard title="Normal Traffic"   value={normal}        color="#27ae60" />
        <StatCard title="Attacks Detected" value={attacks}       color="#e74c3c" />
        <StatCard title="Attack Rate"      value={`${attackPct}%`} color="#e67e22" />
      </div>

      {/* Confidence threshold slider */}
      <div className="threshold-row">
        <label>
          Confidence threshold:&nbsp;
          <strong>{Math.round(threshold * 100)}%</strong>
        </label>
        <input
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={threshold}
          onChange={(e) => onThresholdChange && onThresholdChange(parseFloat(e.target.value))}
          className="threshold-slider"
        />
        <span className="threshold-hint">Only rows ≥ this confidence count as attacks</span>
      </div>

      {/* Charts row */}
      <div className="charts-row">
        <div className="chart-panel">
          <h3>Traffic Breakdown</h3>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={pieData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={80} label>
                {pieData.map((_, i) => <Cell key={i} fill={COLORS[i]} />)}
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="chart-panel">
          <h3>Confidence Distribution</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={buckets} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="range" tick={{ fontSize: 11 }} />
              <YAxis allowDecimals={false} />
              <Tooltip />
              <Bar dataKey="count" fill="#4a90d9" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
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
