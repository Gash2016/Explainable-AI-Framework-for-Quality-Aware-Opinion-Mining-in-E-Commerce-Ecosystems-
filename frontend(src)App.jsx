jsx
import React, { useState } from "react";

const SAMPLE_REVIEWS = [
  {
    rating: 5,
    text: "The build quality is surprisingly sturdy and shipping was super fast. However, the customer service took two days to reply when I asked about the warranty."
  },
  {
    rating: 5,
    text: "Terrible broken product, completely defective and a total waste of money. Do not buy!"
  }
];

export default function App() {
  const [text, setText] = useState(SAMPLE_REVIEWS[0].text);
  const [rating, setRating] = useState(SAMPLE_REVIEWS[0].rating);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const analyzeReview = async () => {
    setLoading(true);
    try {
      const res = await fetch("http://localhost:8000/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, rating: Number(rating) })
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      alert("Error connecting to backend API.");
    } finally {
      setLoading(false);
    }
  };

  // Maps normalized SHAP weights (-1 to +1) to green/red highlight opacity
  const getTokenStyle = (weight, sentiment) => {
    const absW = Math.min(Math.abs(weight), 1);
    if (absW < 0.08) return {};
    const isPositiveSupport = (weight > 0 && sentiment === "POSITIVE") || (weight < 0 && sentiment === "NEGATIVE");
    const color = isPositiveSupport ? `rgba(34, 197, 94, ${absW * 0.55})` : `rgba(239, 68, 68, ${absW * 0.55})`;
    return { backgroundColor: color, padding: "2px 4px", borderRadius: "4px", margin: "0 1px" };
  };

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: "32px 20px", fontFamily: "system-ui, sans-serif", color: "#1e293b" }}>
      <h1 style={{ fontSize: "1.75rem", marginBottom: 4 }}>Explainable AI Opinion Mining</h1>
      <p style={{ color: "#64748b", marginBottom: 24 }}>Quality-Aware Review Filtering, Aspect Extraction & SHAP Token Attributions</p>

      {/* Input Panel */}
      <div style={{ background: "#f8fafc", padding: 20, borderRadius: 10, border: "1px solid #e2e8f0", marginBottom: 24 }}>
        <div style={{ display: "flex", gap: 12, marginBottom: 12, alignItems: "center" }}>
          <label style={{ fontWeight: 600 }}>Star Rating:</label>
          <select value={rating} onChange={(e) => setRating(e.target.value)} style={{ padding: "6px 10px", borderRadius: 6, border: "1px solid #cbd5e1" }}>
            {[5, 4, 3, 2, 1].map((r) => (
              <option key={r} value={r}>{r} Star{r > 1 ? "s" : ""}</option>
            ))}
          </select>
          <button onClick={() => { setText(SAMPLE_REVIEWS[0].text); setRating(5); }} style={{ marginLeft: "auto", cursor: "pointer", padding: "5px 10px" }}>Load Balanced Sample</button>
          <button onClick={() => { setText(SAMPLE_REVIEWS[1].text); setRating(5); }} style={{ cursor: "pointer", padding: "5px 10px" }}>Load Inconsistent Sample</button>
        </div>

        <textarea
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste an e-commerce customer review..."
          style={{ width: "100%", padding: 12, borderRadius: 6, border: "1px solid #cbd5e1", fontSize: "0.95rem", boxSizing: "border-box" }}
        />

        <button
          onClick={analyzeReview}
          disabled={loading}
          style={{ marginTop: 12, background: "#0f172a", color: "#fff", border: "none", padding: "10px 20px", borderRadius: 6, cursor: "pointer", fontWeight: 600 }}
        >
          {loading ? "Computing SHAP Explanations..." : "Analyze Review"}
        </button>
      </div>

      {/* Results Dashboard */}
      {result && !result.error && (
        <div style={{ display: "grid", gap: 20 }}>
          {/* Top Metrics */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            <div style={{ padding: 16, borderRadius: 10, border: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: "0.85rem", color: "#64748b" }}>Predicted Sentiment</div>
              <div style={{ fontSize: "1.5rem", fontWeight: 700, color: result.sentiment === "POSITIVE" ? "#16a34a" : "#dc2626" }}>
                {result.sentiment} ({result.confidence}%)
              </div>
            </div>

            <div style={{ padding: 16, borderRadius: 10, border: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: "0.85rem", color: "#64748b" }}>Review Quality Score</div>
              <div style={{ fontSize: "1.5rem", fontWeight: 700, color: result.quality_assessment.quality_score >= 75 ? "#16a34a" : "#d97706" }}>
                {result.quality_assessment.quality_score}/100 — {result.quality_assessment.quality_tier}
              </div>
              <ul style={{ margin: "8px 0 0 18px", fontSize: "0.85rem", color: "#475569" }}>
                {result.quality_assessment.flags.map((f, i) => <li key={i}>{f}</li>)}
              </ul>
            </div>
          </div>

          {/* SHAP Token Attribution View */}
          <div style={{ padding: 20, borderRadius: 10, border: "1px solid #e2e8f0" }}>
            <h3 style={{ marginTop: 0 }}>XAI Explanation (SHAP Token Attributions)</h3>
            <p style={{ fontSize: "0.85rem", color: "#64748b", marginBottom: 12 }}>
              <span style={{ background: "rgba(34,197,94,0.4)", padding: "2px 6px", borderRadius: 4 }}>Green</span> pushes prediction toward <b>{result.sentiment}</b>;{" "}
              <span style={{ background: "rgba(239,68,68,0.4)", padding: "2px 6px", borderRadius: 4 }}>Red</span> pushes against it.
            </p>
            <div style={{ lineHeight: 2.1, fontSize: "1.05rem" }}>
              {result.xai_attributions.map((item, idx) => (
                <span key={idx} style={getTokenStyle(item.weight, result.sentiment)} title={`SHAP: ${item.raw_shap}`}>
                  {item.token}
                </span>
              ))}
            </div>
          </div>

          {/* Extracted Aspects */}
          <div style={{ padding: 20, borderRadius: 10, border: "1px solid #e2e8f0" }}>
            <h3 style={{ marginTop: 0 }}>Aspect-Based Opinion Mining</h3>
            {result.aspects.length === 0 ? (
              <p style={{ color: "#64748b" }}>No specific product aspects detected.</p>
            ) : (
              <div style={{ display: "grid", gap: 10 }}>
                {result.aspects.map((asp, i) => (
                  <div key={i} style={{ padding: 12, background: "#f8fafc", borderRadius: 8, borderLeft: `4px solid ${asp.sentiment === "POSITIVE" ? "#16a34a" : "#dc2626"}` }}>
                    <strong>{asp.aspect}</strong> — <span style={{ color: asp.sentiment === "POSITIVE" ? "#16a34a" : "#dc2626", fontWeight: 600 }}>{asp.sentiment} ({asp.confidence}%)</span>
                    <div style={{ fontSize: "0.85rem", color: "#475569", marginTop: 4 }}>"{asp.evidence}"</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
