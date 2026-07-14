# Reproducibility Manifest (Phase 0)

This manifest captures the Phase 0 environment snapshot for the revised confirmatory experiments.

## 1. Repository State

*   **Git Commit**: `f12abe3b02c05849184b4e99882412264637380d`
*   **Dirty Tree Status**: True (Uncommitted changes related to Phase 1 Repair Gate implementation)

## 2. Environment Information

*   **Python Version**: 3.12.13
*   **Environment Location**: `/home/bosho/.conda/envs/fedgnn`
*   **Purpose**: This defines a **new confirmatory environment**, differing materially from the legacy `requirements.txt` environment (which used older versions of NumPy, Pandas, etc.).

## 3. Package Versions

The exact frozen package versions are saved in `pip_freeze.txt`.

## 4. Test Suite Execution

*   **Command**: `/home/bosho/.conda/envs/fedgnn/bin/python -m pytest -q`
*   **Status**: Passed.
*   **Transcript Location**: `test_transcript.txt`

## 5. Environment Creation Instructions

To reproduce this environment, a user should:
1. Create a conda environment.
2. Install the exact package versions captured in `pip_freeze.txt`.
