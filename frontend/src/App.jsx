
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
  }

  function handleAnalyze() {
    if (!file) {
      setMessage("Please upload an image before continuing.");
      return;
    }
    setMessage(
      "Image uploaded successfully. Connect the model API to generate a real prediction."
    );
    document.getElementById("results")?.scrollIntoView({ behavior: "smooth" });
  }

  return (
    <div className="app">
      <header className="navbar">
        <a className="brand" href="#home">
          <span className="brand-icon"><HeartPulse size={25} /></span>
          <span>Edge<span className="brand-accent">Med</span>
            <small>AI-POWERED BREAST IMAGING</small>
          </span>
        </a>
        <nav>
          <a href="#analyze">Analyze</a>
          <a href="#results">Results</a>
          <a href="#about">About</a>
        </nav>
        <span className="status"><span /> Research prototype</span>
      </header>

      <main id="home">
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow"><span /> MULTIMODAL AI · EDGE INFERENCE</div>
            <h1>Breast imaging.<br /><span>Smarter insights.</span></h1>
            <p>
              An AI-assisted research interface for breast image analysis,
              designed to explore multimodal imaging with privacy-conscious,
              edge-based inference.
            </p>
            <a className="primary-link" href="#analyze">
              Explore image analysis <ArrowRight size={18} />
            </a>
            <div className="trust-row">
              <span><ShieldCheck size={17} /> Privacy-conscious design</span>
              <span><Brain size={17} /> AI research prototype</span>
            </div>
          </div>
          <div className="hero-art">
            <div className="art-circle circle-one" />
            <div className="art-circle circle-two" />
            <div className="scan-card">
              <div className="scan-top"><span>IMAGING LAB</span><Activity size={18} /></div>
              <div className="scan-visual">
                <div className="scan-ring"><div className="scan-core" /></div>
                <span className="scan-dot dot-one" />
                <span className="scan-dot dot-two" />
              </div>
              <div className="scan-bottom"><span>EDGE ANALYSIS</span><span className="live-dot" /> READY</div>
            </div>
            <div className="floating-label"><CheckCircle2 size={17} /> Multimodal workflow</div>
          </div>
        </section>

        <section className="section" id="analyze">
          <div className="section-heading">
            <div><div className="eyebrow">01 / IMAGE INPUT</div>
              <h2>Start your analysis</h2>
              <p>Upload a sample image and choose its imaging modality.</p>
            </div>
            <span className="step-pill">STEP 1 OF 2</span>
          </div>

          <div className="workspace">
            <div className="upload-panel">
              <div className="panel-title"><Upload size={19} /> Upload an image</div>
              <label className="dropzone">
                {preview ? (
                  <img src={preview} alt="Uploaded medical image preview" />
                ) : (
                  <>
                    <span className="upload-icon"><ImageIcon size={29} /></span>
                    <strong>Drop your image here</strong>
                    <span>or click to browse files</span>
                    <small>PNG, JPG, JPEG · Image files only</small>
                  </>
                )}
                <input type="file" accept="image/*" onChange={handleFile} />
              </label>
              {file && <div className="file-info"><CheckCircle2 size={16} />
                <span>{file.name}</span>
                <button onClick={() => {
                  URL.revokeObjectURL(preview);
                  setFile(null); setPreview(""); setMessage("");
                }}>Remove</button>
              </div>}
              <div className="privacy-note"><ShieldCheck size={17} />
                <span>Prototype only. Avoid uploading identifiable patient data.</span>
              </div>
            </div>

            <div className="modality-panel">
              <div className="panel-title"><ScanSearch size={19} /> Choose modality</div>
              <p className="panel-subtitle">Select the type of image you are uploading.</p>
              <div className="modality-grid">
                {modalities.map(({ name, detail, icon: Icon }) => (
                  <button key={name}
                    className={`modality-card ${modality === name ? "selected" : ""}`}
                    onClick={() => setModality(name)}>
                    <span className="modality-icon"><Icon size={22} /></span>
                    <span className="modality-name">{name}</span>
                    <span className="modality-detail">{detail}</span>
                    <span className="selection-mark">{modality === name ? "✓" : "+"}</span>
                  </button>
                ))}
              </div>
              <div className="selected-info"><span className="live-dot" />
                Selected: <strong>{modality}</strong>
              </div>
              <button className="analyze-button" onClick={handleAnalyze}>
                Analyze image <ArrowRight size={18} />
              </button>
              {message && <p className="feedback" role="status">{message}</p>}
            </div>
          </div>
        </section>

        <section className="results-section" id="results">
          <div className="section-heading">
            <div><div className="eyebrow">02 / MODEL OUTPUT</div>
              <h2>Analysis overview</h2>
              <p>Results will appear here once the trained model API is connected.</p>
            </div>
            <span className="step-pill muted-pill">AWAITING MODEL</span>
          </div>

          <div className="result-banner">
            <div className="result-icon"><Brain size={25} /></div>
            <div><strong>Prediction not available yet</strong>
              <p>This interface does not diagnose disease. A real prediction requires the backend model.</p>
            </div>
            <AlertCircle size={22} />
          </div>

          <div className="metrics-grid">
            <div className="metric-card"><span>IMAGE PREDICTION</span>
              <strong>—</strong><small>Awaiting model response</small></div>
            <div className="metric-card"><span>MODEL ACCURACY</span>
              <strong>—</strong><small>Requires validated evaluation</small></div>
            <div className="metric-card"><span>TEST IMAGES</span>
              <strong>—</strong><small>Evaluation dataset not connected</small></div>
          </div>
           {result?.heatmap && (
            <div className="chart-panel">
              <div className="chart-title">
                <div>
                  <h3>Model attention (Grad-CAM)</h3>
                  <p>Regions that influenced the prediction most</p>
                </div>
              </div>
              <img
                src={`data:image/png;base64,${result.heatmap}`}
                alt="Grad-CAM heatmap"
                style={{ width: "100%", borderRadius: 12 }}
              />
            </div>
          )}

          <div className="chart-panel">
            <div className="chart-title"><div><h3>Confusion matrix</h3>
              <p>Model evaluation visualization</p></div><span>NOT CONNECTED</span></div>
            <div className="matrix">
              <div className="matrix-label" />
              <div className="matrix-label">Predicted benign</div>
              <div className="matrix-label">Predicted malignant</div>
              <div className="matrix-label">Actual benign</div>
              <div className="matrix-cell">—</div><div className="matrix-cell">—</div>
              <div className="matrix-label">Actual malignant</div>
              <div className="matrix-cell">—</div><div className="matrix-cell">—</div>
            </div>
            <p className="chart-note">No evaluation values are shown until genuine model results are available.</p>
          </div>
        </section>

        <section className="about-strip" id="about">
          <ShieldCheck size={24} />
          <div><strong>Built for responsible AI research</strong>
            <p>EdgeMed explores multimodal breast imaging and edge-based inference.
              This research prototype is not a substitute for professional medical assessment.</p>
          </div>
        </section>
      </main>

      <footer><a className="brand footer-brand" href="#home">Edge<span className="brand-accent">Med</span></a>
        <span>Multimodal Breast Imaging Research Prototype</span>
      </footer>
    </div>
  );
}
