import { useState } from "react";
import { predictImage, validateFile } from "./api";
import ImageUploader from "./components/ImageUploader";
import PredictionResult from "./components/PredictionResult";

// status: "idle" | "loading" | "success" | "error"
export default function App() {
  const [file, setFile] = useState(null);
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    const problem = validateFile(file);
    if (problem) {
      setStatus("error");
      setError(problem);
      setResult(null);
      return;
    }
    setStatus("loading");
    setError("");
    setResult(null);
    try {
      const data = await predictImage(file);
      setResult(data);
      setStatus("success");
    } catch (err) {
      setError(err.message);
      setStatus("error");
    }
  }

  function handleFileChange(next) {
    setFile(next);
    setStatus("idle");
    setResult(null);
    setError("");
  }

  return (
    <main className="app">
      <h1>CIFAR-10 Image Classifier</h1>
      <p className="subtitle">
        Upload a photo. The model predicts one of 10 classes: airplane, automobile, bird, cat, deer,
        dog, frog, horse, ship, truck.
      </p>

      <form onSubmit={handleSubmit}>
        <ImageUploader file={file} onFileChange={handleFileChange} disabled={status === "loading"} />
        <button type="submit" disabled={!file || status === "loading"}>
          {status === "loading" ? "Classifying..." : "Classify"}
        </button>
      </form>

      {status === "loading" && <p role="status">Waiting for the model...</p>}
      {status === "error" && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {status === "success" && result && <PredictionResult result={result} topK={3} />}
    </main>
  );
}
