import React from "react";
import { BrowserRouter as Router, Routes, Route, NavLink } from "react-router-dom";
import Home       from "./pages/Home";
import LiveStream from "./pages/LiveStream";
import Compare    from "./pages/Compare";
import Evaluate   from "./pages/Evaluate";
import History    from "./pages/History";
import "./App.css";

export default function App() {
  return (
    <Router>
      <nav className="navbar">
        <span className="navbar-brand">🛡️ 6G Cybersecurity AI</span>
        <div className="nav-links">
          <NavLink to="/"         end>Detect</NavLink>
          <NavLink to="/stream"      >Live Stream</NavLink>
          <NavLink to="/compare"     >Compare</NavLink>
          <NavLink to="/evaluate"    >Evaluate</NavLink>
          <NavLink to="/history"     >History</NavLink>
        </div>
      </nav>
      <main className="main-content">
        <Routes>
          <Route path="/"         element={<Home />}       />
          <Route path="/stream"   element={<LiveStream />} />
          <Route path="/compare"  element={<Compare />}    />
          <Route path="/evaluate" element={<Evaluate />}   />
          <Route path="/history"  element={<History />}    />
        </Routes>
      </main>
    </Router>
  );
}
