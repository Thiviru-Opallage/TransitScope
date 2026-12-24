"""TransitScope Streamlit workbench."""

import logging
import os
import re
from base64 import b64encode
from pathlib import Path

import numpy as np
import streamlit as st

from transitscope import charts
from transitscope.archive import catalog_csv, download_kepler, read_catalog
from transitscope.demo import simulated_transit
from transitscope.preprocess import detrend, fold_views
from transitscope.search import search_transit

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("TRANSITSCOPE_CACHE", ROOT / "data" / "mast"))
DEFAULT_CHECKPOINT = ROOT / "artifacts" / "checkpoint.pt"
CHECKPOINT = Path(os.environ.get("TRANSITSCOPE_MODEL", DEFAULT_CHECKPOINT))
PILOT_CHECKPOINT = ROOT / "models" / "kepler-pilot.pt"
MAST_TRANSPORT = os.environ.get("TRANSITSCOPE_MAST_TRANSPORT", "portal")
PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False, "responsive": True}
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="TransitScope · Transit Explorer", layout="wide",
                   initial_sidebar_state="collapsed")


@st.cache_data(ttl=3600, max_entries=24, show_spinner=False)
def load_target(kic: int, transport: str):
    return download_kepler(kic, CACHE, transport)


@st.cache_data(ttl=3600, max_entries=100, show_spinner=False)
def load_signals(kic: int):
    return read_catalog(catalog_csv(kic))


@st.cache_data(max_entries=8, show_spinner=False)
def run_search(curve, minimum: float, maximum: float):
    return search_transit(curve, minimum, maximum)


@st.cache_resource(max_entries=2, show_spinner=False)
def get_model(path: Path, version: int):
    from transitscope.model import load_checkpoint

    return load_checkpoint(path)


def render_score(global_view, local_view, eph, real_catalog_target: bool):
    st.markdown("#### Model assessment")
    if not real_catalog_target:
        st.caption("Model scoring is available for Kepler targets folded with a catalog ephemeris.")
        return
    path = CHECKPOINT
    if path == DEFAULT_CHECKPOINT and not path.is_file() and PILOT_CHECKPOINT.is_file():
        path = PILOT_CHECKPOINT
    if not path.is_file():
        st.caption("The deployed workbench has no trained checkpoint. Photometry and BLS are available.")
        return
    from transitscope.model import classify, integrated_gradients

    try:
        model, checkpoint = get_model(path, version=path.stat().st_mtime_ns)
        probability, threshold = classify(model, checkpoint, global_view.channels, local_view.channels)
    except (OSError, ValueError, KeyError, RuntimeError):
        LOG.exception("Model assessment failed")
        st.error("The deployed checkpoint could not be loaded.")
        return
    score = "Planet-like signal" if probability >= threshold else "False-positive-like signal"
    if path == PILOT_CHECKPOINT:
        st.caption("Kepler pilot model")
    st.metric(score, f"{probability:.1%}", help="Calibrated probability of the planet class.")
    st.caption(f"Planet-class threshold {threshold:.1%}. This is a model assessment for follow-up. "
               "Target contamination and observing conditions can affect confidence.")
    if "calibration_signals" in checkpoint:
        st.caption(f"Calibrated on {checkpoint['calibration_signals']} signals and evaluated on "
                   f"{checkpoint['held_out_signals']} held-out signals. Confidence applies to "
                   "the population represented in that study.")
    if st.toggle("Show Integrated Gradients", key="show_attribution"):
        _, credits = integrated_gradients(model, global_view.channels, local_view.channels)
        st.plotly_chart(charts.attribution(local_view.centers * eph.duration * 24, credits),
                        config=PLOT_CONFIG, theme=None, width="stretch")
        st.caption("Positive bars increase the raw planet score. Negative bars reduce it. "
                   "The reference is flat flux with the same observation gaps.")


with st.container(horizontal=True, horizontal_alignment="center"), st.container(
    key="workbench", width=1320
):
    style = (ROOT / "ui/workbench.css").read_text(encoding="utf-8")
    artwork = b64encode((ROOT / "ui/stellar-transit.webp").read_bytes()).decode("ascii")
    st.html(f"""
    <style>{style}</style>
    <header class="ts-nav">
      <span class="ts-brand"><span class="ts-mark" aria-hidden="true"></span>TransitScope</span>
      <span class="ts-nav-side">Kepler photometry</span>
    </header>
    <section class="ts-hero" aria-labelledby="explorer-title">
      <img class="ts-hero-art" src="data:image/webp;base64,{artwork}" alt=""
           width="1536" height="1024" fetchpriority="high">
      <div class="ts-hero-copy">
        <h1 id="explorer-title">Transit Explorer</h1>
        <p>Explore Kepler light curves and look for the dips that reveal a passing planet.</p>
      </div>
      <span class="ts-art-credit">Artist’s illustration</span>
    </section>
    """)

    with st.container(border=True, key="target_panel"):
        st.session_state.setdefault("active_target", None)
        st.session_state.setdefault("target_error", "")
        with st.form("target_form", border=False):
            with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
                entered = st.text_input(
                    "Kepler Input Catalog ID", placeholder="e.g. 11446443",
                    help="Enter a numeric KIC identifier, with optional KIC prefix.",
                )
                submitted = st.form_submit_button("Load observations", type="primary")
                show_example = st.session_state.active_target is not None and st.form_submit_button(
                    "Open simulated example"
                )
        if show_example:
            st.session_state.active_target = None
            st.session_state.target_error = ""
            st.session_state.pop("bls_result", None)
            st.rerun()
        elif submitted:
            match = re.fullmatch(r"(?:KIC\s*)?([0-9]{1,9})", entered.strip(), flags=re.IGNORECASE)
            if match and int(match[1]) > 0:
                st.session_state.active_target = int(match[1])
                st.session_state.target_error = ""
                st.session_state.pop("bls_result", None)
            else:
                st.session_state.target_error = "Enter a valid KIC ID, such as 11446443."
        if st.session_state.target_error:
            st.error(st.session_state.target_error)
        active = st.session_state.active_target

    main, readout = st.columns([2.8, 1], gap="medium", vertical_alignment="top")
    with main:
        signal_label = None
        if active is None:
            raw, ephemeris = simulated_transit()
            name, disposition = "Simulated transit", None
        else:
            with st.spinner(f"Loading Kepler photometry for KIC {active}…"):
                try:
                    raw = load_target(active, MAST_TRANSPORT)
                except Exception:
                    LOG.exception("MAST photometry retrieval failed for KIC %s", active)
                    st.error(f"Could not load photometry for KIC {active}. Check the ID or retry MAST.")
                    st.stop()
            ephemeris, disposition = None, None
            name = f"KIC {active}"
            try:
                signals = load_signals(active)
            except Exception:
                LOG.exception("KOI catalog retrieval failed for KIC %s", active)
                signals = []
                st.warning("The NASA catalog is temporarily unavailable. You can still run a blind search.")
            if signals:
                selection = 0
                if len(signals) > 1:
                    selection = st.selectbox("Catalog signal", range(len(signals)), key=f"koi-{active}",
                                             format_func=lambda i: f"{signals[i].name} · {signals[i].koi}"
                                             if signals[i].name != signals[i].koi else signals[i].koi)
                signal = signals[selection]
                ephemeris, disposition = signal.ephemeris, signal.disposition
                signal_label = signal.name if signal.name == signal.koi else f"{signal.name} · {signal.koi}"

        with st.container(border=True, key="observation_panel"):
            label = "Simulation · Example data" if active is None else "MAST · Kepler long cadence"
            st.markdown(f"### {name}")
            st.caption(f"{label} · {signal_label}" if signal_label else label)
            try:
                curve = detrend(raw, ephemeris)
            except ValueError as error:
                st.error(str(error))
                st.stop()
            options = ["Transit close-up", "Full orbit", "Detrended", "Original", "BLS search"]
            default = 0 if ephemeris else 2
            selected_view = st.radio("Observation view", options, index=default, horizontal=True,
                                     label_visibility="collapsed", key=f"view-{active}")
            chart_slot = st.empty()
            result = st.session_state.get("bls_result")
            folded_ephemeris = ephemeris or (result.ephemeris if result else None)
            global_view = local_view = None
            if folded_ephemeris:
                try:
                    global_view, local_view = fold_views(curve, folded_ephemeris)
                except ValueError as error:
                    if selected_view in options[:2]:
                        st.warning(str(error))
            if selected_view == "Original":
                finite = np.isfinite(raw.time) & np.isfinite(raw.flux)
                fig = charts.timeline(raw.time[finite], raw.flux[finite], raw=True)
            elif selected_view == "Detrended":
                fig = charts.timeline(curve.time, curve.flux)
            elif selected_view == "BLS search":
                with st.form("search_form", border=False):
                    limits = st.columns(2)
                    minimum = limits[0].number_input("Min. period (days)", 0.5, 200.0, 0.5)
                    maximum = limits[1].number_input("Max. period (days)", 0.5, 300.0, 50.0)
                    search = st.form_submit_button("Search for periodic dips")
                if search:
                    st.session_state.pop("bls_result", None)
                    result = None
                    with st.spinner("Evaluating trial periods…"):
                        try:
                            blind_curve = detrend(raw)
                            result = run_search(blind_curve, minimum, maximum)
                            st.session_state.bls_result = result
                        except ValueError as error:
                            st.error(str(error))
                fold_bls = st.toggle("Show light curve folded at the BLS period",
                                     key=f"bls-fold-{active}", disabled=result is None)
                with st.container(key="bls_status"):
                    if result:
                        st.caption(f"BLS peak · {result.ephemeris.period:.5f} days · "
                                   f"{result.events} covered events · depth S/N {result.depth_snr:.2f}")
                    else:
                        st.caption("Showing detrended flux. Run a search to compute the BLS periodogram.")
                if result:
                    if fold_bls:
                        try:
                            _, bls_view = fold_views(detrend(raw), result.ephemeris)
                            fig = charts.folded(bls_view, result.ephemeris, local=True)
                        except ValueError as error:
                            st.warning(str(error))
                            fig = charts.periodogram(result.periods, result.power, result.ephemeris.period)
                    else:
                        fig = charts.periodogram(result.periods, result.power, result.ephemeris.period)
                else:
                    fig = charts.timeline(curve.time, curve.flux)
            elif global_view is not None:
                is_local = selected_view == "Transit close-up"
                fig = charts.folded(local_view if is_local else global_view, folded_ephemeris,
                                    local=is_local)
            else:
                fig = charts.timeline(curve.time, curve.flux)
                st.caption("Run BLS to obtain a folding ephemeris. Showing detrended photometry.")
            chart_slot.plotly_chart(fig, config=PLOT_CONFIG, theme=None, width="stretch")
            if global_view is not None and selected_view in options[:2]:
                st.caption("Dots show median flux per phase bin. The shaded band marks the expected transit.")

    with readout:
        with st.container(border=True, key="orbit_readout"):
            st.markdown("### Orbital readout")
            st.metric("Orbital period", f"{folded_ephemeris.period:.4f} d" if folded_ephemeris else "—")
            st.metric("Transit duration",
                      f"{folded_ephemeris.duration * 24:.2f} h" if folded_ephemeris else "—")
            st.metric("Usable cadences", f"{len(curve.time):,}")
            if folded_ephemeris:
                source = "Simulation" if active is None else ("NASA KOI catalog" if ephemeris else "BLS")
                st.caption(f"Ephemeris from {source} · Mid-transit BKJD {folded_ephemeris.epoch:.5f}")
            if disposition:
                st.caption(f"NASA Exoplanet Archive disposition · {disposition.title()}")

        with st.expander("How to read the chart"):
            st.caption("Look for a repeatable drop in flux near the center of the shaded window. "
                       "Scientific confirmation requires independent evidence and expert vetting.")

    if global_view is not None:
        with st.container(border=True, key="assessment_panel"):
            render_score(global_view, local_view, folded_ephemeris,
                         real_catalog_target=active is not None and ephemeris is not None)

    with st.expander("Data sources and methodology"):
        st.markdown(
            "Kepler PDCSAP photometry is sourced from [MAST](https://mast.stsci.edu/). "
            "KOI ephemerides and dispositions come from the "
            "[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/). "
            "The workbench filters poor-quality cadences, normalizes each segment, "
            "and bins the folded data into an orbital view and a transit close-up."
        )
