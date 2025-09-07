from __future__ import annotations
import io, os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from joblib import load
from .descriptors import smiles_to_features, smiles_to_mol
from .spike_features import load_spikes_csv, stress_index
from .utils import human_label

st.set_page_config(page_title="Neurotox Watchdog", layout="wide")

@st.cache_resource
def load_model(path: str):
    return load(path)

def raster_plot(df: pd.DataFrame, title: str):
    fig, ax = plt.subplots()
    for i, (eid, sub) in enumerate(df.groupby("electrode_id")):
        ax.scatter(sub["time_ms"].values, np.ones_like(sub["time_ms"].values)*i, s=3)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Electrode")
    ax.set_title(title)
    st.pyplot(fig)

def main():
    st.title("🧠 Neurotox Watchdog")
    st.caption("Hybrid ML + organoid stress index for early neurotoxicity flags")

    # Sidebar
    st.sidebar.header("Inputs")
    smiles = st.sidebar.text_input("SMILES", "CC(=O)Oc1ccccc1C(=O)O")  # Aspirin
    model_path = st.sidebar.text_input("Model path", "models/model_rf.pkl")
    spikes_path = st.sidebar.text_input("Spike CSV", "sample_data/spike_trains/sample_spike_events.csv")
    th_ml = st.sidebar.slider("ML threshold", 0.0, 1.0, 0.6, 0.01)
    th_org = st.sidebar.slider("Organoid threshold", 0.0, 1.0, 0.6, 0.01)

    col1, col2 = st.columns([1,1])

    with col1:
        st.subheader("1) ML Risk")
        try:
            pack = load_model(model_path)
            model = pack["model"]; bits = pack.get("bits", 2048)
            x, pc = smiles_to_features(smiles, n_bits=bits)
            p_ml = float(model.predict_proba([x])[0,1])
            st.metric("Risk score (ML)", f"{p_ml:.3f}")
            st.json(pc)
        except Exception as e:
            st.error(f"ML error: {e}")
            p_ml = 0.0

    with col2:
        st.subheader("2) Organoid Stress")
        try:
            df = load_spikes_csv(spikes_path)
            # Toy split for demo
            mid = df["time_ms"].min() + (df["time_ms"].max()-df["time_ms"].min())/2.0
            base = df[df["time_ms"] < mid]
            stim = df[df["time_ms"] >= mid]
            res = stress_index(base, stim)
            st.metric("Stress index", f"{res['stress']:.3f}")
            st.write("Δrate, ΔCV, ΔLZ:", res["dr"], res["dcv"], res["dlz"])
            with st.expander("Raster: Baseline"):
                raster_plot(base, "Baseline")
            with st.expander("Raster: Stim"):
                raster_plot(stim, "Stim")
        except Exception as e:
            st.error(f"Spike error: {e}")
            res = {"stress": 0.0}

    st.subheader("3) Decision")
    label = human_label(p_ml, res.get("stress", 0.0), th_ml=th_ml, th_org=th_org)
    st.success(label)

    st.caption("Disclaimer: Demo only; replace toy data with curated compounds and real MEA exports.")

if __name__ == "__main__":
    main()
