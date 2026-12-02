"""Shared visual theme for the Streamlit interface."""

import streamlit as st


def apply_styles():
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: #f4f7fb;
        }
        [data-testid="stSidebar"] {
            background: #101a30;
            border-right: 1px solid #26334c;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] small {
            color: #e6ecf5;
        }
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea {
            color: #17233b;
        }
        h1, h2, h3 {
            color: #14213d;
            letter-spacing: -0.02em;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e3e9f2;
            border-radius: 12px;
            padding: 14px 16px;
        }
        div.stButton > button,
        div[data-testid="stDownloadButton"] > button {
            border-radius: 9px;
            font-weight: 600;
            min-height: 42px;
        }
        div[data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid #e3e9f2;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
