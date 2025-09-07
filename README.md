# Neurotox Watchdog 🧠⚠️
Early-warning system for **drug-induced neurotoxicity** using a hybrid approach:
1) a cheminformatics ML model (ECFP4 + physchem → Random Forest), and
2) electrophysiology **stress index** from organoid/MEA spike recordings,
3) **fusion logic** to flag risk.

## Quickstart
```bash
# 1) Install (Python 3.10+ recommended)
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Train the ML model (uses data/compounds_example.csv as a tiny demo)
python -m src.train_ml --csv data/compounds_example.csv --out models/model_rf.pkl

# 3) Compute organoid stress index on a spike train CSV
python -m src.spike_features --spikes sample_data/spike_trains/sample_spike_events.csv --out outputs/stress_index.json

# 4) Fuse a prediction
python -m src.fusion --smiles "CC(=O)Oc1ccccc1C(=O)O" --model models/model_rf.pkl --spikes sample_data/spike_trains/sample_spike_events.csv

# 5) Launch the demo app
streamlit run src/app.py
```

## Project Structure
```
neurotox_watchdog/
├── data/
│   └── compounds_example.csv            # tiny demo dataset (replace with your curated set)
├── models/                              # trained models live here (created after training)
├── notebooks/
│   └── spike_feature_sanity.ipynb       # (placeholder)
├── outputs/                             # derived outputs (created on first run)
├── sample_data/
│   └── spike_trains/
│       └── sample_spike_events.csv      # synthetic example for the raster plots
├── src/
│   ├── app.py                           # Streamlit demo
│   ├── descriptors.py                   # RDKit-based fingerprints & features
│   ├── spike_features.py                # electrophysiology feature extraction & stress index
│   ├── train_ml.py                      # RF training & evaluation
│   ├── fusion.py                        # ML + organoid fusion logic and CLI
│   └── utils.py                         # small helpers
├── requirements.txt
└── README.md
```

## Notes
- Replace `data/compounds_example.csv` with your curated list (SMILES, label, name, dose info if available).
- Replace `sample_spike_events.csv` with exported spike events from the MEA:
  - CSV columns expected: `time_ms,electrode_id` (long format; one row per spike).
- The app and scripts will create `models/` and `outputs/` as needed.
- For hackathon demos, you can keep precomputed outputs in the repo and focus on the pitch & live UI.
