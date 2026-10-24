
import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import Login from "./login.jsx";

function EdgeMedApp() {
  const [isLoggedIn, setIsLoggedIn] = useState(false);

  if (!isLoggedIn) {
    return <Login onLogin={() => setIsLoggedIn(true)} />;
  }

  return <App />;
}

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <EdgeMedApp />
  </StrictMode>
);
