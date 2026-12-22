import { useState } from "react";
import Login from "./login.jsx";
import Workspace from "./edgemed/Workspace.jsx";
import "./App.css";

export default function App() {
  const [displayName, setDisplayName] = useState(null);
  if (displayName === null) return <Login onLogin={setDisplayName} />;
  return <Workspace displayName={displayName} onSignOut={() => setDisplayName(null)} />;
}
