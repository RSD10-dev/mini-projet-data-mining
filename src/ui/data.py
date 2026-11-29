"""Chargement local, sélection des modèles et données d'interface."""

import pandas as pd
import streamlit as st
from scripts.train import group_split
from src.models import load_model, model_path
from src.preprocessing import DATA, NUM, ROOT, load_panel

RESULTS = ROOT / "results"


@st.cache_data
def _panel(stamp):
    return load_panel()


def panel():
    return _panel(DATA.stat().st_mtime_ns)


@st.cache_data
def _table(path, stamp, index):
    return pd.read_csv(path, index_col=0 if index else None)


def table(name, index=False):
    path = RESULTS / f"{name}.csv"
    return _table(path, path.stat().st_mtime_ns, index) if path.exists() else pd.DataFrame()


@st.cache_resource
def _model(name, stamp):
    return load_model(name)


def model(name):
    return _model(name, model_path(name).stat().st_mtime_ns)


@st.cache_data
def _reference(stamp):
    train, _ = group_split(_panel(stamp))
    return train[NUM].median()


def reference():
    return _reference(DATA.stat().st_mtime_ns)


def available(bench):
    return [name for name in bench.sort_values("cv_optimized",ascending=False).model
            if model_path(name).is_file()] if not bench.empty else []


def select_model(bench, *, key="model"):
    names = available(bench)
    if not names:
        st.error("Aucun pipeline local trouvé dans models/.")
        st.stop()
    return st.selectbox("Modèle", names, key=key)


def render_table(frame, **kwargs):
    if frame.empty:
        st.info("Aucune observation disponible pour cette sélection.")
    else:
        options={"width": "stretch", "hide_index": True, **kwargs}
        st.dataframe(frame, **options)
