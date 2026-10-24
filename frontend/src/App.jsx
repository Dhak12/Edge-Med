
import { useState } from "react";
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

const modalities = [
  { name: "Mammography", detail: "Breast X-ray imaging", icon: FileImage },
  { name: "MRI", detail: "Magnetic resonance imaging", icon: ScanSearch },
  { name: "Ultrasound", detail: "Ultrasound scan", icon: Activity },
  { name: "Histopathology", detail: "Tissue microscopy", icon: Microscope },
];

export default function App() {
  const [modality, setModality] = useState("Mammography");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);

  function handleFile(event) {
    const selected = event.target.files?.[0];
    if (!selected) return;

    if (!selected.type.startsWith("image/")) {
      setMessage("Please select a valid image file.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setMessage("");
    setResult(null);
  }

  async function handleAnalyze() {
    if (!file) {
      setMessage("Please upload an image first.");
      return;
    }

    setMessage("Analyzing image...");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("modality", modality.toLowerCase());
      formData.append("file", file);

      const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Prediction failed. Please try again."
        );
      }

      setResult(data);
      setMessage("Analysis completed successfully.");
    } catch (error) {
      console.error("EdgeMed prediction error:", error);
      setMessage(
        error.message ||
          "Could not connect to the backend. Check that FastAPI is running."
      );
    }
  }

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
          <a href="#breast-health">Awareness</a>
          <a href="#about">About</a>
        </nav>

        <span className="status">
          <span /> Research prototype
        </span>
      </header>

      <main id="home">        
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="live-dot" />
              MULTIMODAL AI · EDGE INFERENCE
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
              Explore image analysis <span>→</span>
            </a>

            <div className="trust-row">
              <span>♧ Privacy-conscious design</span>
              <span>♧ AI research prototype</span>
            </div>
          </div>

          <div className="hero-art" aria-label="Illustration of AI breast imaging analysis">
            <div className="art-circle circle-one" />
            <div className="art-circle circle-two" />

            <div className="scan-card">
              <div className="scan-top">
                <span>MAMMOGRAPHY</span>
                <span>AI</span>
              </div>

              <div className="scan-visual">
                <div className="scan-ring">
                  <div className="scan-core" />
                </div>
                <span className="scan-dot dot-one" />
                <span className="scan-dot dot-two" />
              </div>

              <div className="scan-bottom">
                <span>IMAGE INPUT</span>
                <span>SCAN PREVIEW</span>
              </div>
            </div>

            <div className="floating-label">
              <span className="live-dot" />
              Multimodal workflow
            </div>
          </div>
        </section>

        <section className="section" id="analyze">
          <div className="section-heading">
            <div>
              <div className="eyebrow">01 / IMAGE INPUT</div>
              <h2>Start your analysis</h2>
              <p>
                Upload a sample image and choose its imaging modality.
              </p>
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
                  type="file"
                  accept="image/*"
                  onChange={handleFile}
                />
              </label>

              {file && (
                <div className="file-info">
                  <CheckCircle2 size={16} />
                  <span>{file.name}</span>
                  <button
                    onClick={() => {
                      if (preview) URL.revokeObjectURL(preview);
                      setFile(null);
                      setPreview("");
                      setResult(null);
                      setMessage("");
                    }}
                  >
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
                    key={name}
                    className={`modality-card ${
                      modality === name ? "selected" : ""
                    }`}
                    onClick={() => setModality(name)}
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
                className="analyze-button"
                onClick={handleAnalyze}
              >
                Analyze image <ArrowRight size={18} />
              </button>

              {message && (
                <p className="feedback" role="status">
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
              <h2>Analysis overview</h2>
              <p>
                {result
                  ? `Prediction generated by the ${result.modality} model.`
                  : "Upload an image and analyze it to see the model output."}
              </p>
            </div>

            <span className="step-pill muted-pill">
              {result ? "ANALYSIS COMPLETE" : "AWAITING MODEL"}
            </span>
          </div>

          <div className="result-banner">
            <div className="result-icon">
              <Brain size={25} />
            </div>

            <div>
              <strong>
                {result
                  ? `Prediction: ${result.predicted_class}`
                  : "Prediction not available yet"}
              </strong>
              <p>
                {result
                  ? "This is an AI model output for research purposes, not a medical diagnosis."
                  : "A prediction will appear here after a successful backend response."}
              </p>
            </div>

            {result ? (
              <CheckCircle2 size={22} />
            ) : (
              <AlertCircle size={22} />
            )}
          </div>

          <div className="metrics-grid">
            <div className="metric-card">
              <span>IMAGE PREDICTION</span>
              <strong>{result ? result.predicted_class : "—"}</strong>
              <small>
                {result
                  ? `Selected modality: ${
                      result.display_name || result.modality
                    }`
                  : "Awaiting model response"}
              </small>
            </div>

            <div className="metric-card">
              <span>CONFIDENCE SCORE</span>
              <strong>
                {result &&
                Number.isFinite(Number(result.confidence))
                  ? `${(Number(result.confidence) * 100).toFixed(2)}%`
                  : "—"}
              </strong>
              <small>
                Model softmax score; not a validated medical probability
              </small>
            </div>
          </div>

          {result?.heatmap && (
            <div className="chart-panel">
              <div className="chart-title">
                <div>
                  <h3>Model attention (Grad-CAM)</h3>
                  <p>Regions highlighted by the model explanation</p>
                </div>
              </div>

              <img
                src={`data:image/png;base64,${result.heatmap}`}
                alt="Grad-CAM heatmap"
                style={{ width: "100%", borderRadius: 12 }}
              />
            </div>
          )}
        </section>
        
        <section className="section breast-health-section" id="breast-health">
          <div className="section-heading">
            <div>
              <div className="eyebrow">03 / BREAST HEALTH</div>
              <h2>Awareness, detection & prevention</h2>
              <p>
                Understanding breast health can encourage timely medical
                attention and informed healthcare decisions.
              </p>
            </div>
            <span className="step-pill">HEALTH AWARENESS</span>
          </div>

          <div className="workspace">
            <div className="upload-panel">
              <div className="panel-title">
                <ScanSearch size={19} /> Early detection
              </div>
              <p>
                Early detection can improve the chances of successful treatment.
                Be aware of changes in breast size or shape, a new lump, skin
                changes, nipple changes, or unusual discharge. Screening
                recommendations depend on age, personal risk, and medical history.
                Consult a qualified healthcare professional about appropriate
                screening and any new or persistent changes.
              </p>
            </div>

            <div className="modality-panel">
              <div className="panel-title">
                <ShieldCheck size={19} /> Risk reduction & precautions
              </div>
              <p>
                Not all breast cancers can be prevented, but healthy habits may
                help reduce risk. Stay physically active, maintain balanced
                eating habits, avoid tobacco, limit alcohol exposure, and discuss
                personal or family history with a healthcare professional.
                Attend recommended screenings and seek medical advice rather
                than relying on self-examination or AI predictions alone.
              </p>
            </div>
          </div>

          <p className="chart-note">
            Important: EdgeMed is a research prototype, not a diagnostic tool.
            It cannot confirm or rule out breast cancer. Screening and diagnosis
            should be guided by qualified healthcare professionals.
          </p>
        </section>
        
        <section className="section" id="ai-workflow">
          <div className="section-heading">
            <div>
              <div className="eyebrow">04 / AI WORKFLOW</div>
              <h2>From image to insights</h2>
              <p>
                Explore how EdgeMed processes an image and generates
                a model prediction.
              </p>
            </div>
            <span className="step-pill">MODEL PIPELINE</span>
          </div>

          <div className="workflow-grid">
            <div className="workflow-card">
              <span className="workflow-number">01</span>
              <div className="workflow-icon">
                <Upload size={25} />
              </div>
              <h3>Image upload</h3>
              <p>
                The user uploads a supported breast imaging sample
                through the EdgeMed interface.
              </p>
            </div>

            <div className="workflow-card">
              <span className="workflow-number">02</span>
              <div className="workflow-icon">
                <ScanSearch size={25} />
              </div>
              <h3>Modality selection</h3>
              <p>
                The user selects mammography, MRI, ultrasound,
                or histopathology to choose the corresponding model.
              </p>
            </div>

            <div className="workflow-card">
              <span className="workflow-number">03</span>
              <div className="workflow-icon">
                <Activity size={25} />
              </div>
              <h3>Image preprocessing</h3>
              <p>
                The backend prepares the image for inference.
                Resizing, normalization, and other preprocessing
                depend on the selected model.
              </p>
            </div>

            <div className="workflow-card">
              <span className="workflow-number">04</span>
              <div className="workflow-icon">
                <Brain size={25} />
              </div>
              <h3>Model inference</h3>
              <p>
                The selected trained deep-learning model analyzes
                the processed image and predicts a class.
              </p>
            </div>

            <div className="workflow-card">
              <span className="workflow-number">05</span>
              <div className="workflow-icon">
                <CheckCircle2 size={25} />
              </div>
              <h3>Prediction output</h3>
              <p>
                The interface displays the predicted class and
                model confidence score for research purposes.
              </p>
            </div>
          </div>

          <div className="workflow-note">
            <ShieldCheck size={20} />
            <p>
              EdgeMed is a research prototype. Its predictions are
              not a medical diagnosis and require appropriate
              clinical assessment.
            </p>
          </div>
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
