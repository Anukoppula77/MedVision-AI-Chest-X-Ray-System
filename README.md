# MedVision AI: Intelligent Chest X-Ray Analysis & Clinical Reporting System

MedVision AI unifies chest radiograph analysis, Grad-CAM explainability, longitudinal disease progression tracking, and Generative AI structured clinical reporting into a single Flask web platform.

## Key Capabilities

- **Medical Image Processing (`medvision/imaging.py`)**: Grayscale normalization, percentile intensity windowing, contrast enhancement, and quantitative thoracic quality/asymmetry metrics.
- **Deep Learning CNN & Grad-CAM (`medvision/cnn_model.py`)**: PyTorch DenseNet-121 classifier across 8 thoracic pathologies (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Effusion`, `Infiltration`, `Pneumonia`, `Pneumothorax`) with Grad-CAM spatial heatmap overlays and anatomical zone localization. Supports pluggable clinical weights via `MEDVISION_MODEL_WEIGHTS` and runs cleanly offline in demo mode.
- **Generative AI Clinical Reporting (`medvision/report_generator.py`)**: Produces structured radiology reports (`Indication`, `Technique`, `Comparison`, `Findings`, `Impression`, `Severity Assessment`, `Recommendations`) using OpenAI (`OPENAI_API_KEY`) with automatic fallback to a deterministic local clinical engine.
- **Longitudinal Progression Tracking (`medvision/progression.py`)**: Links serial patient studies in SQLite (`medvision/database.py`) to compute interval pathology deltas, severity trajectories (`Improved`, `Stable`, `Worsened`, `Baseline`), and time-series progression charts.
- **Radiology Workstation UI (`templates/index.html`, `static/`)**: Interactive patient registry, X-ray uploader, Original / CV-Enhanced / Grad-CAM / Opacity-Blend viewer, probability bars, SVG progression timeline, and EHR narrative copy/export/verification.

## Quick Start

1. Optional: copy `.env.example` to `.env` and add `OPENAI_API_KEY` or `MEDVISION_MODEL_WEIGHTS`.
2. Run the application:
   ```powershell
   python app.py
   ```
3. Open `http://127.0.0.1:5000` in your browser.
4. Run automated tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```

> **Clinical Notice**: MedVision AI is a clinical decision-support prototype and requires review and verification by a qualified clinician before clinical use.
