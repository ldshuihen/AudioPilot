import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import OverlayHud from "./components/OverlayHud";
import "./index.css";

const isOverlayWindow =
  new URLSearchParams(window.location.search).get("window") === "overlay";

if (isOverlayWindow) {
  document.documentElement.classList.add("overlay-mode");
}

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    {isOverlayWindow ? <OverlayHud /> : <App />}
  </React.StrictMode>
);
