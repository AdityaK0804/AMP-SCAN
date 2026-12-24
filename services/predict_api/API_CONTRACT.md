# AMPscan v3.1 HTTP API Contract

Base URL (local dev): `http://127.0.0.1:8000`  
Launch command: `uvicorn services.predict_api.main:app --host 0.0.0.0 --port 8000`  
CORS: Controlled via `AMPSCAN_CORS_ORIGINS` (comma-separated, defaults to `http://localhost:3000,http://127.0.0.1:3000`).

---

## 1. `GET /health`
Returns live runtime readiness, acceleration status, and available AI capabilities.
```json
{
  "status": "ok",
  "version": "3.1.0",
  "ready": true,
  "c_fast_features_enabled": true,
  "deep_loaded": false,
  "multitask_available": true,
  "deep_stack_installed": true,
  "teacher_artifacts_present": true,
  "supported_modes": ["fast", "cascade", "deep"],
  "esm_backbone": "facebook/esm2_t12_35M_UR50D"
}
```

`supported_modes` lists what this deployment can actually serve. Stage 2 (`cascade`,
`deep`) needs the `[dl]` extra (`deep_stack_installed`) and the teacher artifacts
(`teacher_artifacts_present`); where either is missing the list is `["fast"]` and the
other modes return **503**. A fast-mode-only container image is the usual reason.

---

## 2. `GET /metrics`
Returns verified benchmark JSON directly from `reports/v31_benchmark/metrics_v31.json`, `reports/v3_benchmark/metrics_v3.json`, and `data/splits_v3/split_stats_v3.json` (never stale hardcoded constants).

---

## 3. `POST /predict`
Single peptide scoring with selectable speed/precision tier, optional Bayes prior-shift, Split Conformal uncertainty, Multi-Task Potency (`MIC`) + Safety (`Hemolysis`/`Cytotoxicity`), and optional TreeSHAP drivers.

**Request:**
```json
{
  "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
  "mode": "cascade",
  "target_prior": null,
  "include_multitask": true,
  "include_shap": true
}
```

**Response (valid):**
```json
{
  "valid": true,
  "error": null,
  "id": "query_1",
  "seq": "GIGKFLHSAKKFGKAFVGEIMNS",
  "length": 23,
  "mode": "cascade",
  "routed_to_deep": false,
  "p_amp": 0.9612,
  "label": "AMP",
  "conformal_call": "AMP",
  "conformal_alpha": 0.1,
  "target_prior": null,
  "physicochemical": {
    "length": 23.0,
    "net_charge_ph7": 3.04,
    "charge_density": 0.1322,
    "isoelectric_point": 10.0,
    "gravy": 0.083,
    "hydrophobic_moment_global": 0.521,
    "hydrophobic_moment_max_w11": 0.641,
    "boman_index": -0.23,
    "aromatic_fraction": 0.1304,
    "cys_count": 0.0
  },
  "potency_mic": {
    "min_log10_mic": 0.85,
    "min_mic_uM": 7.08,
    "log10_mic_e_coli": 1.05,
    "mic_e_coli_uM": 11.22,
    "log10_mic_s_aureus": 1.32,
    "mic_s_aureus_uM": 20.89,
    "log10_mic_p_aeruginosa": 1.48,
    "mic_p_aeruginosa_uM": 30.20
  },
  "safety": {
    "p_hemolytic": 0.214,
    "hemolysis_risk": "low",
    "p_cytotoxic": 0.341,
    "cytotoxicity_risk": "low",
    "p_toxic_combined": 0.268,
    "overall_safety_risk": "low"
  },
  "top_shap_drivers": [
    { "feature": "muh_alpha_w11_max", "shap_value": 0.412, "feature_value": 0.641, "direction": "toward_AMP" }
  ]
}
```
> **Note on `conformal_call`:** One of `"AMP"`, `"non-AMP"`, or `"Uncertain"` (at miscoverage rate `conformal_alpha = 0.10`, meaning ~90% distribution-free coverage guarantee).

---

## 4. `POST /predict-batch`
Vectorized batch scoring for up to **2,000 peptides** per request.

**Request:**
```json
{
  "items": [
    { "id": "magainin2", "seq": "GIGKFLHSAKKFGKAFVGEIMNS" },
    { "id": "control", "seq": "EDDDDEEEQQQQNNSSTTTT" }
  ],
  "mode": "fast",
  "target_prior": null,
  "include_multitask": false
}
```

**Response:**
```json
{
  "mode": "fast",
  "n_total": 2,
  "n_valid": 2,
  "n_invalid": 0,
  "routed_fraction": 0.0,
  "results": [
    { "id": "magainin2", "valid": true, "error": null, "seq": "...", "length": 23, "p_amp": 0.9612, "label": "AMP", "conformal_call": "AMP", "routed_to_deep": false }
  ]
}
```

---

## 5. `POST /scan`
Sliding-window protein precursor scanner (up to **5,000 aa**, max **4,000 windows**) with automatic contiguous peak-domain merging.

**Request:**
```json
{
  "sequence": ">hCAP18\nMKTQRDGHSLGRWSLVLLLLGLVMPLAIIAQVLSYKEAVLRAIDGINQRSSDANLYRLLDLDPRPTMDGDPDTPKPVSFTVKETVCPRTTQQSPEDCDFKKDGLVKRCMGTVTLNQARGSFDISCDKDNKRFALLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
  "window": 25,
  "step": 1,
  "mode": "fast",
  "peak_threshold": 0.50,
  "target_prior": null
}
```

**Response:**
```json
{
  "valid": true,
  "error": null,
  "protein_id": "hCAP18",
  "protein_length": 170,
  "window": 25,
  "step": 1,
  "mode": "fast",
  "protein_level_call": false,
  "peak_threshold": 0.5,
  "n_windows": 146,
  "n_peaks": 1,
  "top_window": { "start": 135, "end": 159, "seq": "...", "p_amp": 0.96 },
  "peaks": [
    {
      "domain_start": 133,
      "domain_end": 170,
      "domain_length": 38,
      "n_windows": 14,
      "max_p_amp": 0.96,
      "mean_p_amp": 0.89,
      "peak_window_start": 135,
      "peak_window_end": 159,
      "peak_window_seq": "..."
    }
  ],
  "windows": [
    { "start": 1, "end": 25, "seq": "...", "p_amp": 0.04 }
  ]
}
```

---

## 6. `POST /optimize`
Exhaustive in-silico single-residue mutagenesis (`19 × L` mutants scored in milliseconds) + multi-objective candidate design.

**Request:**
```json
{
  "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
  "objective": "balanced",
  "top_k": 10,
  "target_prior": null
}
```
- `objective`: `"balanced"` | `"maximize_amp"` | `"reduce_toxicity"`

**Response:**
```json
{
  "valid": true,
  "error": null,
  "id": "query_1",
  "wild_type": { "seq": "...", "length": 23, "p_amp": 0.96, "physicochemical": {}, "safety": {}, "potency_mic": {} },
  "objective": "balanced",
  "n_mutants_screened": 437,
  "residue_sensitivity": [
    { "pos1": 1, "aa": "G", "importance": 0.012, "alanine_scan_delta": 0.008, "min_mutant_p": 0.91, "max_mutant_p": 0.98, "best_substitution": "G1K", "best_sub_delta": 0.02 }
  ],
  "suggestions": [
    {
      "mutation": "E19K",
      "pos1": 19,
      "orig": "E",
      "alt": "K",
      "seq": "...",
      "p_amp": 0.985,
      "delta_p_amp": 0.025,
      "delta_charge_ph7": 2.0,
      "delta_gravy": -0.02,
      "delta_muh_11": 0.04,
      "objective_score": 0.91,
      "safety": {},
      "potency_mic": {},
      "delta_p_hemolytic": -0.03,
      "delta_log10_mic_e_coli": -0.12
    }
  ]
}
```

---

## 7. `POST /explain`
Primary-model-aligned residue mutational sensitivity heatmap + TreeSHAP biophysical feature attributions.

**Request:**
```json
{
  "sequence": "GIGKFLHSAKKFGKAFVGEIMNS",
  "top_shap_k": 10,
  "target_prior": null
}
```
