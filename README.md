# Explainable AI (XAI) Framework for Quality-Aware Opinion Mining in E-Commerce Ecosystems

A full-stack application for screening e-commerce review quality, extracting product aspects and localized sentiment, and generating **SHAP** token-level explanations for model predictions.

## Key Features
- **Quality-Aware Review Filtering:** Flags short/low-information reviews, repetitive character spam, excessive capitalization, and star-rating vs. sentiment mismatches.
- **Aspect-Based Opinion Mining:** Identifies product aspects (e.g., *Quality & Build*, *Shipping & Delivery*, *Price & Value*, *Customer Service*, *Usability & Fit*) and evaluates sentence-level sentiment.
- **Explainable AI (SHAP Attributions):** Computes token-level SHAP attributions using `distilbert-base-uncased-finetuned-sst-2-english` and visualizes positive/negative influence in the frontend.
- **Full-Stack Docker Deployment:** FastAPI backend, React + Vite frontend, and `docker-compose.yml` orchestration.

## Project Structure
```text
xai-opinion-mining/
├── docker-compose.yml
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py
└── frontend/
    ├── Dockerfile
    ├── package.json
    └── src/
        ├── App.jsx
        └── main.jsx
docker compose up --build
Frontend Dashboard: http://localhost:5173
​Backend API Docs (Swagger): http://localhost:8000/docs
​Health Check: http://localhost:8000/health

​API Endpoint
​POST /api/analyze

{
  "text": "The build quality is sturdy and shipping was fast, though customer support was slow.",
  "rating": 4
}

2. Open a terminal inside `xai-opinion-mining/` and commit + push the file:

```bash
git add README.md
git commit -m "Add README.md with architecture and deployment instructions"
git push
