import React, { useMemo } from "react";

export default function Alerts({ records, threshold = 0.5 }) {
  const attackRecords = useMemo(
    () => (records || []).filter((r) => r.prediction === 1 && r.confidence >= threshold),
    [records, threshold]
  );

  if (!records || records.length === 0) return null;

  return (
    <div className="alerts-container">
      <h2>
        Threat Alerts{" "}
        {attackRecords.length > 0 && (
          <span className="badge badge-danger">{attackRecords.length}</span>
        )}
      </h2>

      {attackRecords.length === 0 ? (
        <p className="no-alerts">✅ No threats detected in this dataset.</p>
      ) : (
        <div className="table-wrapper">
          <table className="alerts-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Label</th>
                <th>Confidence</th>
                <th>Severity</th>
              </tr>
            </thead>
            <tbody>
              {attackRecords.slice(0, 100).map((rec, idx) => (
                <tr key={idx} className="alert-row">
                  <td>{idx + 1}</td>
                  <td>
                    <span className="badge badge-danger">{rec.label.toUpperCase()}</span>
                  </td>
                  <td>{(rec.confidence * 100).toFixed(1)}%</td>
                  <td>
                    <SeverityBadge confidence={rec.confidence} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {attackRecords.length > 100 && (
            <p className="table-note">Showing first 100 of {attackRecords.length} alerts.</p>
          )}
        </div>
      )}
    </div>
  );
}

function SeverityBadge({ confidence }) {
  let level = "LOW";
  let cls   = "badge-info";
  if (confidence >= 0.85) { level = "CRITICAL"; cls = "badge-danger"; }
  else if (confidence >= 0.65) { level = "HIGH";     cls = "badge-warning"; }
  else if (confidence >= 0.45) { level = "MEDIUM";   cls = "badge-medium"; }
  return <span className={`badge ${cls}`}>{level}</span>;
}
