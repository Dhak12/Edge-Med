
import { useEffect, useState } from "react";
import Login from "./login.jsx";
import {
  Activity,
  Upload,
  Image as ImageIcon,
  Microscope,
  ScanSearch,
  Brain,
  ShieldCheck,
  FileImage,
  CheckCircle2,
  AlertCircle,
  ArrowRight,
  HeartPulse,
} from "lucide-react";
import "./index.css";

const API_BASE = "http://127.0.0.1:8000";

const modalities = [
  {
    name: "Mammography",
    detail: "Breast X-ray imaging",
    icon: FileImage,
  },
  {
    name: "MRI",
    detail: "Magnetic resonance imaging",
    icon: ScanSearch,
  },
  {
    name: "Ultrasound",
    detail: "Ultrasound scan",
    icon: Activity,
  },
  {
    name: "Histopathology",
    detail: "Tissue microscopy",
    icon: Microscope,
  },
];

function MainApp({ onLogout }) {
  const [modality, setModality] = useState("Mammography");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [apiConnected, setApiConnected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [modelStatuses, setModelStatuses] = useState([]);

  // Check backend connectivity and retrieve model status.
  useEffect(() => {
    let cancelled = false;

    async function checkBackend() {
      try {
        const response = await fetch(`${API_BASE}/models/status`);

        if (!response.ok) {
          throw new Error(`Backend returned ${response.status}`);
        }

        const data = await response.json();

        if (!cancelled) {
          setModelStatuses(
            Array.isArray(data.models)
              ? data.models
              : data.models && typeof data.models === "object"
                ? Object.entries(data.models).map(([name, value]) => ({
                    name,
                    ...(typeof value === "object" && value !== null
                      ? value
                      : { status: value }),
                  }))
                : []
          );

          setApiConnected(true);
        }
      } catch (error) {
        if (!cancelled) {
          setApiConnected(false);
          console.error("Backend connection failed:", error);
        }
      }
    }

    checkBackend();

    return () => {
      cancelled = true;
    };
  }, []);

  function handleFile(event) {
    const selected = event.target.files?.[0];

    if (!selected) return;

    if (!selected.type.startsWith("image/")) {
      setMessage("Please select a valid image file.");
      event.target.value = "";
      return;
    }

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setMessage("");
    setResult(null);
  }

  function handleRemoveFile() {
    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview("");
    setResult(null);
    setMessage("");

    const input = document.getElementById("medical-image-input");
    if (input) input.value = "";
  }

  async function handleAnalyze() {
    if (!file) {
      setMessage("Please upload an image before continuing.");
      return;
    }

    setLoading(true);
    setResult(null);
    setMessage("Sending image to the EdgeMed backend...");

    try {
      const formData = new FormData();

      // These field names must match the existing FastAPI endpoint.
      formData.append("modality", modality.toLowerCase());
      formData.append("file", file);

      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : `Prediction failed with HTTP ${response.status}.`
        );
      }

      setResult(data);
      setApiConnected(true);
      setMessage("Prediction received successfully from the backend.");
    } catch (error) {
      setResult(null);

      setMessage(
        error.message ||
          "Unable to connect to the backend. Check that the server is running."
      );

      console.error("Prediction request failed:", error);
    } finally {
      setLoading(false);

      document
        .getElementById("results")
        ?.scrollIntoView({ behavior: "smooth" });
    }
  }

  const selectedModelStatus = modelStatuses.find((model) => {
    const modelName = String(
      model.modality ?? model.name ?? model.display_name ?? ""
    ).toLowerCase();

    return (
      modelName === modality.toLowerCase() ||
      modelName.includes(modality.toLowerCase())
    );
  });

  const modelReady =
    selectedModelStatus?.ready ??
    selectedModelStatus?.available ??
    selectedModelStatus?.loaded;

  const confidence =
    result?.confidence != null &&
    Number.isFinite(Number(result.confidence))
      ? Number(result.confidence)
      : null;

  const confidenceDisplay =
    confidence === null
      ? "—"
      : confidence >= 0 && confidence <= 1
        ? `${(confidence * 100).toFixed(1)}%`
        : String(confidence);

  return (
    <div className="app">
      <header className="navbar">
        <a className="brand" href="#home">
          <span className="brand-icon">
            <HeartPulse size={25} />
          </span>

          <span>
            Edge<span className="brand-accent">Med</span>
            <small>AI-POWERED BREAST IMAGING</small>
          </span>
        </a>

        <nav>
          <a href="#analyze">Analyze</a>
          <a href="#results">Results</a>
          <a href="#about">About</a>
        </nav>

        <div className="nav-right">
          <span className="status">
            <span />
            {apiConnected ? "Backend connected" : "Backend offline"}
          </span>

          <button className="logout-btn" onClick={onLogout}>
            Logout
          </button>
        </div>
      </header>

      <main id="home">
        
<section className="hero hero-redesign">
  <div className="hero-copy">
    <div className="eyebrow">
      <span /> MULTIMODAL AI · EDGE INFERENCE
    </div>

    <h1>
      Breast imaging.
      <br />
      <span>Smarter insights.</span>
    </h1>

    <p>
      An AI-assisted research interface for breast image analysis,
      designed to explore multimodal imaging with privacy-conscious,
      edge-based inference.
    </p>

    <a className="primary-link" href="#analyze">
      Explore image analysis <ArrowRight size={18} />
    </a>

    <div className="trust-row">
      <span>
        <ShieldCheck size={17} /> Privacy-conscious design
      </span>
      <span>
        <Brain size={17} /> AI research prototype
      </span>
    </div>
  </div>

  <div className="hero-art hero-art-redesign">
    <div className="hero-glow" />

    <div className="hero-scan-card">
      <div className="hero-scan-heading">
        <span>MAMMOGRAPHY</span>
        <span className="hero-ai-tag">AI</span>
      </div>

      <div className="hero-scan-image">
        <div className="scan-crosshair">
          <span />
        </div>
        <div className="scan-corner corner-tl" />
        <div className="scan-corner corner-tr" />
        <div className="scan-corner corner-bl" />
        <div className="scan-corner corner-br" />
      </div>
    </div>

    <div className="hero-analysis-card">
      <div className="analysis-heading">
        <span>AI ANALYSIS</span>
        <Activity size={17} />
      </div>

      <div className="analysis-orb">
        <span />
      </div>

      <strong className="analysis-label">Imaging workflow</strong>

      <div className="analysis-steps">
        <span><i /> Image preprocessing</span>
        <span><i /> Feature extraction</span>
        <span><i /> Model inference</span>
        <span><i /> Results generation</span>
      </div>
    </div>

    <div className="hero-thumbnail-stack">
      <div className="hero-thumbnail"><ScanSearch size={26} /></div>
      <div className="hero-thumbnail"><Activity size={26} /></div>
      <div className="hero-thumbnail"><Brain size={26} /></div>
    </div>

    <div className="floating-label hero-workflow-label">
      <CheckCircle2 size={17} /> Multimodal workflow
    </div>
  </div>
</section>


        <section className="section" id="analyze">
          <div className="section-heading">
            <div>
              <div className="eyebrow">01 / IMAGE INPUT</div>
              <h2>Start your analysis</h2>
              <p>Upload a sample image and choose its imaging modality.</p>
            </div>

            <span className="step-pill">STEP 1 OF 2</span>
          </div>

          <div className="workspace">
            <div className="upload-panel">
              <div className="panel-title">
                <Upload size={19} /> Upload an image
              </div>

              <label className="dropzone">
                {preview ? (
                  <img
                    src={preview}
                    alt="Uploaded medical image preview"
                  />
                ) : (
                  <>
                    <span className="upload-icon">
                      <ImageIcon size={29} />
                    </span>

                    <strong>Drop your image here</strong>
                    <span>or click to browse files</span>
                    <small>PNG, JPG, JPEG · Image files only</small>
                  </>
                )}

                <input
                  id="medical-image-input"
                  type="file"
                  accept="image/*"
                  onChange={handleFile}
                />
              </label>

              {file && (
                <div className="file-info">
                  <CheckCircle2 size={16} />
                  <span>{file.name}</span>

                  <button type="button" onClick={handleRemoveFile}>
                    Remove
                  </button>
                </div>
              )}

              <div className="privacy-note">
                <ShieldCheck size={17} />
                <span>
                  Prototype only. Avoid uploading identifiable patient data.
                </span>
              </div>
            </div>

            <div className="modality-panel">
              <div className="panel-title">
                <ScanSearch size={19} /> Choose modality
              </div>

              <p className="panel-subtitle">
                Select the type of image you are uploading.
              </p>

              <div className="modality-grid">
                {modalities.map(({ name, detail, icon: Icon }) => (
                  <button
                    type="button"
                    key={name}
                    className={`modality-card ${
                      modality === name ? "selected" : ""
                    }`}
                    onClick={() => {
                      setModality(name);
                      setResult(null);
                      setMessage("");
                    }}
                  >
                    <span className="modality-icon">
                      <Icon size={22} />
                    </span>

                    <span className="modality-name">{name}</span>
                    <span className="modality-detail">{detail}</span>

                    <span className="selection-mark">
                      {modality === name ? "✓" : "+"}
                    </span>
                  </button>
                ))}
              </div>

              <div className="selected-info">
                <span className="live-dot" />
                Selected: <strong>{modality}</strong>
              </div>

              <button
                type="button"
                className="analyze-button"
                onClick={handleAnalyze}
                disabled={loading}
              >
                {loading ? "Analyzing..." : "Analyze image"}
                {!loading && <ArrowRight size={18} />}
              </button>

              {message && (
                <p className="feedback" role="status" aria-live="polite">
                  {message}
                </p>
              )}
            </div>
          </div>
        </section>

        
<section className="results-section" id="results">
  <div className="section-heading">
    <div>
      <div className="eyebrow">02 / MODEL OUTPUT</div>
      <h2>Analysis Results</h2>
      <p>Image prediction and model evaluation.</p>
    </div>

    <span className="step-pill muted-pill">
      {loading
        ? "ANALYZING"
        : result
          ? "RESULT RECEIVED"
          : apiConnected
            ? "AWAITING MODEL"
            : "API OFFLINE"}
    </span>
  </div>

  <div className="result-banner">
    <div className="result-icon">
      {result ? (
        <CheckCircle2 size={22} />
      ) : (
        <Brain size={22} />
      )}
    </div>

    <div>
      <strong>
        {loading
          ? "Analyzing image..."
          : result
            ? "Image prediction received"
            : "Image Prediction"}
      </strong>
      <p>
        {result
          ? `Predicted class: ${result.predicted_class ?? "Not reported"}. This research output is not a medical diagnosis.`
          : "Awaiting model connection. The predicted class for the uploaded image will appear here once the backend is available."}
      </p>
    </div>
  </div>

  <div className="metrics-grid">
    <div className="metric-card">
      <span>MODEL ACCURACY</span>
      <strong>—</strong>
      <small>Actual model accuracy will appear here.</small>
    </div>

    <div className="metric-card">
      <span>TEST IMAGES</span>
      <strong>—</strong>
      <small>Number of images evaluated by the model.</small>
    </div>
  </div>

  <div className="chart-panel">
    <div className="chart-title">
      <div>
        <h3>Confusion Matrix</h3>
        <p>Compare the actual and predicted classes across the model evaluation dataset.</p>
      </div>
    </div>

    <div className="results-matrix-placeholder">
      <div className="placeholder-bars" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
      <strong>Confusion matrix will appear here</strong>
      <small>Waiting for actual evaluation results.</small>
    </div>
  </div>

  <p className="chart-note">
    EdgeMed is a research prototype and is not a substitute for professional
    medical assessment. Prediction requires an available, trained backend model.
  </p>
</section>


        <section className="about-strip" id="about">
          <ShieldCheck size={24} />

          <div>
            <strong>Built for responsible AI research</strong>

            <p>
              EdgeMed explores multimodal breast imaging and edge-based
              inference. This research prototype is not a substitute for
              professional medical assessment.
            </p>
          </div>
        </section>
      </main>

      <footer>
        <a className="brand footer-brand" href="#home">
          Edge<span className="brand-accent">Med</span>
        </a>

        <span>Multimodal Breast Imaging Research Prototype</span>
      </footer>
    </div>
  );
}

export default function App() {
  const [isLoggedIn, setIsLoggedIn] = useState(false);

  if (!isLoggedIn) {
    return <Login onLogin={() => setIsLoggedIn(true)} />;
  }

  return <MainApp onLogout={() => setIsLoggedIn(false)} />;
}
