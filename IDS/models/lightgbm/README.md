# LightGBM & Baseline Tree Studies (`models/lightgbm/`)

This directory contains the comparative baseline models developed by the Aegis team exploring **LightGBM**, **Random Forest**, and feature normalization techniques on network intrusion detection.

## Experiments & Findings Overview (from `ablation_results.md`)
1. **Base LightGBM Models (`10-base-model.py`)**:
   - Compared 60-feature baseline against a 28-feature variant (excluding ports and missing indicators).
   - Finding: Removing ports and missing indicators did not resolve cross-dataset distribution shifts (unseen test F1 remained ~0.613 - 0.628).
2. **Model Comparison (`12-compare-models.py`)**:
   - Evaluated LightGBM, XGBoost, and Random Forest on 28 features.
   - Finding: Model choice alone does not resolve cross-dataset performance drops; feature representation is the primary bottleneck.
3. **Per-Dataset Normalization (`11-domain-norm.py`)**:
   - Tested per-source z-score normalization.
   - Finding: Rejected because it degraded unseen F1 from 0.63 to 0.40 due to loss of absolute traffic intensity signals.
4. **Threshold Tuning (`13-threshold.py`)**:
   - Evaluated validation-chosen operating thresholds.

## Defense Role
Serves as an empirical baseline proving that out-of-the-box LightGBM / Random Forest models suffer from generalization collapse on unseen captures (~55% recall), motivating the development of the Stage B Behavioral-21 champion.
