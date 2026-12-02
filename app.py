"""RSW Sensor Lab Studio - entry point.   Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="RSW Sensor Lab Studio", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/weld_sim.py", title="Weld Simulator", icon=":material/bolt:"),
    st.Page("views/sensor_design.py", title="Sensor Designer", icon=":material/sensors:"),
    st.Page("views/sweeps.py", title="Parameter Sweeps", icon=":material/tune:"),
    st.Page("views/validation.py", title="Production Validation", icon=":material/fact_check:"),
    st.Page("views/theory.py", title="Theory & References", icon=":material/menu_book:"),
]
nav = st.navigation(pages)
nav.run()
