"""Aegis Models Test Suite.

Contains unified unit and regression tests for all models:
- test_xgboost.py: Standalone C++ margin XGBoost engine and guardrail tests
- test_architectures.py: MLP & BenignAutoencoder PyTorch network definitions
- test_mlp_and_autoencoder.py: Deep learning training loops and scoring
- test_universal_features.py: 21-feature behavioral schema and true missingness masking
- test_data.py: Streaming parquet ingestion, provenance checking, weight budgets
- test_data_repair.py: Controlled data repair workflows and census gates
- test_host_tracker.py: Multi-flow sliding window tracking
- test_contract_v3.py, test_policy_v3.py, test_selection.py, etc.: Model selection & contract suites
"""
