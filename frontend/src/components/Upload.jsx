import React, { useCallback, useState } from "react";

export default function Upload({ onUpload, loading }) {
  const [dragOver, setDragOver] = useState(false);
  const [fileName, setFileName] = useState(null);

  const handleFile = useCallback(
    (file) => {
      if (!file) return;
      if (!file.name.endsWith(".csv")) {
        alert("Please upload a CSV file.");
        return;
      }
      setFileName(file.name);
      onUpload(file);
    },
    [onUpload]
  );

  const onDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    handleFile(file);
  };

  const onFileChange = (e) => {
    handleFile(e.target.files[0]);
  };

  return (
    <div
      className={`upload-zone ${dragOver ? "drag-over" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
    >
      <input
        id="csv-upload"
        type="file"
        accept=".csv"
        onChange={onFileChange}
        style={{ display: "none" }}
      />
      <label htmlFor="csv-upload" className="upload-label">
        {loading ? (
          <span>⏳ Analyzing...</span>
        ) : fileName ? (
          <span>📄 {fileName} — <u>click to change</u></span>
        ) : (
          <span>📂 Drag & drop a CSV file here, or <u>click to browse</u></span>
        )}
      </label>
    </div>
  );
}
