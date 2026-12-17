"""Invalidate Streamlit's atlas cache when any exported input changes."""

from pathlib import Path
import pandas as pd
import streamlit as st

ATLAS_FILES = (
    "patient_influence.csv",
    "model_influence.csv",
    "patient_metadata.csv",
    "model_metadata.csv",
    "joint_coordinates.csv",
)


def atlas_signature(directory):
    directory = Path(directory)
    return tuple(
        (name, (directory / name).stat().st_mtime_ns, (directory / name).stat().st_size)
        for name in ATLAS_FILES
    )


@st.cache_data
def _read_atlas(directory, file_signature):
    # file_signature deliberately has no leading underscore: Streamlit must hash it.
    return tuple(
        pd.read_csv(Path(directory) / name, index_col=0) for name in ATLAS_FILES
    )


def load_published_atlas(directory):
    directory = Path(directory).resolve()
    return _read_atlas(str(directory), atlas_signature(directory))
