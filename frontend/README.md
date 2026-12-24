# AMPscan Frontend (Next.js 14)

Production web interface for **AMPscan** built with Next.js 14 App Router, Tailwind CSS, Lucide icons, and Framer Motion.

## Features

- **Primary Inference UI (`/predict`)**:
  - Calibrated Random Forest $P(\text{AMP})$ score dial and secondary CNN temperature-calibrated probability.
  - **In-Memory Nearest-Neighbor Card**: Sub-millisecond lookup against 14,904 homology-train sequences, displaying closest accession ID, identity percentage, and exact training match warnings.
  - **High-Throughput Batch Scoring**: Paste up to 500 multi-FASTA records in a single click with instant vectorized scoring.
  - **Whole-Protein Sliding-Window Scanner**: Seamlessly scans proteins $>100$ aa (e.g. 170-aa hCAP-18 precursor) with customizable window lengths and peak $P(\text{AMP})$ domain detection.
  - **Interactive Explainability**: CNN Integrated Gradients per-residue attribution track with live *in silico* point mutation workbench.
- **Scientific Evidence Dashboard (`/metrics`)**:
  - 4 tabs: Models (Homology test, multi-tool SOTA ROC curve), Homology vs. Random split leakage, Probability Calibration (Platt & Temperature reliability), and External (2b) length-matched DBAASP OOD validation.
  - Discovery triage operating points ($P \ge 0.90$ delivering 97.4% precision).

## Development Setup

```bash
# 1. Install dependencies
cd frontend
npm install

# 2. Configure local environment (points to FastAPI backend on port 8000)
cp .env.example .env.local

# 3. Run development server (port 3000)
npm run dev

# 4. Production build
npm run build
npm start
```

## Environment Variables

- `NEXT_PUBLIC_API_URL`: base URL the browser calls. Default `/api`, which
  `next.config.mjs` rewrites to `API_ORIGIN`. Set it to the deployed API's URL
  (e.g. `https://<user>-<space>.hf.space`) to call that API directly; the API must then
  list this site's origin in `AMPSCAN_CORS_ORIGINS`.
- `API_ORIGIN`: where the `/api` rewrite forwards. Default `http://127.0.0.1:8000`. Set it
  to the deployed API to proxy through this host instead, which keeps calls same-origin so
  CORS never applies.

Both are build-time values, so changing either needs a redeploy rather than a restart.
Deployment steps for the API and this frontend: [`deploy/space/DEPLOY.md`](../deploy/space/DEPLOY.md).
