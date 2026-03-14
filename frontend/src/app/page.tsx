"use client";

import { useCallback, useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export interface PredictionResult {
  prediction: string;
  confidence: number;
  probabilities: Record<string, number>;
  frames_base64: string[];
  explanation: string;
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const handleSubmit = useCallback(async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please select a video file.");
      return;
    }
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const form = new FormData();
      form.append("video", file);
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Prediction failed");
      }
      const data: PredictionResult = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }, [file]);

  return (
    <div className="max-w-4xl mx-auto px-4 py-10">
      <header className="text-center mb-10">
        <h1 className="text-3xl font-bold text-sky-400">PetActVision</h1>
        <p className="text-slate-400 mt-2">Upload a pet video to detect activity</p>
      </header>

      <div className="bg-slate-800/80 rounded-xl border border-slate-700 p-6 shadow-xl">
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-slate-300 mb-2">
              Video file
            </label>
            <input
              type="file"
              accept="video/*"
              className="block w-full text-slate-300 file:mr-4 file:py-2 file:px-4 file:rounded file:border-0 file:bg-sky-600 file:text-slate-100 file:font-medium hover:file:bg-sky-500"
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setError(null);
                setResult(null);
              }}
            />
          </div>
          <button
            type="submit"
            disabled={loading || !file}
            className="w-full py-3 px-4 bg-sky-600 hover:bg-sky-500 disabled:bg-slate-600 disabled:cursor-not-allowed text-white font-medium rounded-lg transition"
          >
            {loading ? "Analyzing…" : "Detect activity"}
          </button>
        </form>

        {error && (
          <div className="mt-4 p-4 bg-red-900/40 border border-red-700 rounded-lg text-red-200">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-8 space-y-6">
            <div className="p-4 bg-slate-700/50 rounded-lg border border-slate-600">
              <h2 className="text-lg font-semibold text-sky-300 mb-2">Prediction</h2>
              <p className="text-2xl font-bold text-white capitalize">{result.prediction}</p>
              <p className="text-slate-400 mt-1">
                Confidence: <span className="text-sky-400 font-mono">{(result.confidence * 100).toFixed(1)}%</span>
              </p>
            </div>

            <div className="p-4 bg-slate-700/50 rounded-lg border border-slate-600">
              <h2 className="text-lg font-semibold text-sky-300 mb-3">Explanation</h2>
              <p className="text-slate-300">{result.explanation}</p>
            </div>

            <div className="p-4 bg-slate-700/50 rounded-lg border border-slate-600">
              <h2 className="text-lg font-semibold text-sky-300 mb-3">Probability by activity</h2>
              <div className="space-y-2">
                {Object.entries(result.probabilities)
                  .sort(([, a], [, b]) => b - a)
                  .map(([label, prob]) => (
                    <div key={label} className="flex items-center gap-3">
                      <span className="w-24 text-slate-400 capitalize text-sm">{label}</span>
                      <div className="flex-1 h-5 bg-slate-600 rounded overflow-hidden">
                        <div
                          className="h-full bg-sky-500 rounded transition-all"
                          style={{ width: `${Math.round(prob * 100)}%` }}
                        />
                      </div>
                      <span className="text-sky-400 font-mono text-sm w-12 text-right">
                        {(prob * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
              </div>
            </div>

            {result.frames_base64.length > 0 && (
              <div className="p-4 bg-slate-700/50 rounded-lg border border-slate-600">
                <h2 className="text-lg font-semibold text-sky-300 mb-3">Extracted frames</h2>
                <div className="flex flex-wrap gap-2">
                  {result.frames_base64.slice(0, 12).map((b64, i) => (
                    <img
                      key={i}
                      src={`data:image/jpeg;base64,${b64}`}
                      alt={`Frame ${i + 1}`}
                      className="w-20 h-20 object-cover rounded border border-slate-600"
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <footer className="mt-10 text-center text-slate-500 text-sm">
        PetActVision — CNN + LSTM video activity classification
      </footer>
    </div>
  );
}
