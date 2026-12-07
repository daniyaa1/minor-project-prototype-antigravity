"""Streamlit Prototype Application: OODA Medical Vision Defense Framework."""

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from components.act import (
    render_act_result_details,
    render_decision_path_summary,
    render_developer_act_tester,
)
from components.adversarial_attack import render_adversarial_attack
from components.decide import render_decide_stage
from components.image_input import render_image_input
from components.observe import render_observe_stage
from components.orient import render_orient_stage
from components.prediction import render_baseline_prediction
from components.visualization import inject_research_css
from config.settings import (
    AUTHORS,
    BENCHMARK_BASELINE,
    BENCHMARK_FGSM,
    BENCHMARK_INTEGRATED_DEFENSE,
    BENCHMARK_PGD20,
    INSTITUTION,
    PRIVACY_DISCLAIMER,
    PROJECT_TITLE,
    get_paths_config,
)
from services.model_loader import ModelBundle, load_model_bundle
from services.pipeline_service import (
    AttackResult,
    OODAPipelineResult,
    run_ooda_pipeline,
)


st.set_page_config(
    page_title="OODA Medical Vision Defense Prototype",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading verified DenseNet-121 and OODA defense models...")
def get_cached_model_bundle() -> ModelBundle:
    """Loads models once per server process and caches them across reruns."""
    return load_model_bundle(get_paths_config())


def _render_header() -> None:
    st.markdown(
        f"""
        <div class="research-header">
            <div class="research-title">{PROJECT_TITLE}</div>
            <p class="research-subtitle">
                <strong>Authors:</strong> {", ".join(AUTHORS)} &nbsp;|&nbsp;
                <strong>Institution:</strong> {INSTITUTION}
            </p>
        </div>
        <div class="disclaimer-banner">
            <strong>Notice:</strong> {PRIVACY_DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_system_status(bundle: ModelBundle) -> None:
    missing = bundle.missing_for_full_ooda()
    device_label = "GPU (CUDA)" if bundle.device.type == "cuda" else "CPU (CUDA unavailable)"
    headline = (
        f"System Readiness — Device: {device_label} | All OODA Artifacts Loaded"
        if not missing
        else f"System Readiness — Device: {device_label} | {len(missing)} Artifact(s) Unavailable on Disk"
    )
    with st.expander(headline, expanded=bool(missing)):
        rows = []
        for comp in bundle.statuses.values():
            rows.append(
                {
                    "Component": comp.name,
                    "Pipeline Stage": comp.stage,
                    "Status": comp.status_label,
                    "Configured Path": comp.artifact_path or "In-process module",
                    "Notes": comp.details,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if missing:
            st.warning(
                "Some serialized OODA detector/meta-classifier artifacts were not found on disk. "
                "Available stages (DenseNet-121, FGSM/PGD attacks, MRIDAE, MC Dropout, and "
                "Developer Testing Mode for Act paths) execute genuinely; stages with missing "
                "artifacts stop and report their exact missing checkpoint."
            )


def _record_session_history(
    filename: str,
    attack_result: Optional[AttackResult],
    ooda_result: OODAPipelineResult,
) -> None:
    history: List[Dict[str, Any]] = st.session_state.setdefault("session_history", [])

    if attack_result is not None:
        attack_name = (
            f"{attack_result.attack_type} ({attack_result.num_steps} step)"
            if attack_result.attack_type == "FGSM"
            else f"{attack_result.attack_type}-{attack_result.num_steps}"
        )
        eps_str = attack_result.epsilon_label
        orig_pred = (
            f"{attack_result.clean_classification.class_label} "
            f"({attack_result.clean_classification.confidence * 100:.1f}%)"
        )
        adv_pred = (
            f"{attack_result.adv_classification.class_label} "
            f"({attack_result.adv_classification.confidence * 100:.1f}%)"
        )
    else:
        attack_name = "None (Clean)"
        eps_str = "-"
        orig_pred = (
            f"{ooda_result.input_classification.class_label} "
            f"({ooda_result.input_classification.confidence * 100:.1f}%)"
        )
        adv_pred = "-"

    s_pix = (
        f"{ooda_result.observe.dae.s_pixel:.6f}"
        if ooda_result.observe.dae.executed
        else "Unavailable"
    )
    s_feat = (
        f"{ooda_result.observe.mahalanobis.s_feature:.4f}"
        if ooda_result.observe.mahalanobis.executed
        else "Unavailable"
    )
    s_spat = (
        f"{ooda_result.observe.spatial_forest.s_spatial:.4f}"
        if ooda_result.observe.spatial_forest.executed
        else "Unavailable"
    )
    sigma2 = (
        f"{ooda_result.orient.sigma2_mc:.6f}"
        if ooda_result.orient.executed
        else "Unavailable"
    )
    xgb_dec = (
        f"Action {ooda_result.decide.predicted_action}: {ooda_result.decide.action_name}"
        if ooda_result.decide.executed
        else "Halted (Missing Artifact)"
    )

    if ooda_result.act.executed:
        final_act = ooda_result.act.status_banner
        if ooda_result.act.action_tier == 2:
            final_pred = "Quarantined (Human Review)"
        elif ooda_result.act.final_classification is not None:
            final_pred = (
                f"{ooda_result.act.final_classification.class_label} "
                f"({ooda_result.act.final_classification.confidence * 100:.1f}%)"
            )
        else:
            final_pred = "-"
    else:
        final_act = "Not Executed"
        final_pred = "-"

    history.append(
        {
            "Filename": filename,
            "Attack": attack_name,
            "Epsilon": eps_str,
            "Original Prediction": orig_pred,
            "Adversarial Prediction": adv_pred,
            "S_pixel (DAE)": s_pix,
            "S_feature (Mahalanobis)": s_feat,
            "S_spatial (IsoForest)": s_spat,
            "sigma2_MC (Orient)": sigma2,
            "XGBoost Decision": xgb_dec,
            "Final Action": final_act,
            "Final Prediction": final_pred,
        }
    )


def _render_benchmark_reference() -> None:
    st.markdown(
        '<div class="section-heading">E. Experimental Benchmark Reference</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "The tables below report verified empirical benchmarks measured on the independent "
        "holdout test set (N = 889 scans). They are research context and are not predictions "
        "for the currently uploaded image."
    )

    col_b1, col_b2, col_b3 = st.columns(3)
    col_b1.metric("Clean Baseline Accuracy", BENCHMARK_BASELINE["clean_accuracy"])
    col_b2.metric("Correct Predictions", BENCHMARK_BASELINE["correct_predictions"])
    col_b3.metric("Weighted F1-Score", BENCHMARK_BASELINE["weighted_f1"])

    c_fgsm, c_pgd, c_def = st.columns(3)
    with c_fgsm:
        st.markdown("**FGSM Attack Benchmark**")
        st.dataframe(pd.DataFrame(BENCHMARK_FGSM), hide_index=True, use_container_width=True)
    with c_pgd:
        st.markdown("**PGD-20 Vulnerability Benchmark**")
        st.dataframe(pd.DataFrame(BENCHMARK_PGD20), hide_index=True, use_container_width=True)
    with c_def:
        st.markdown("**Integrated OODA Defense**")
        st.dataframe(
            pd.DataFrame(BENCHMARK_INTEGRATED_DEFENSE),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "**Safeguard Rate definition:** Fraction of scans resulting in either correct "
            "automated classification (after pass-through or wavelet repair) OR quarantine "
            "for human review."
        )


def _render_session_history() -> None:
    st.markdown(
        '<div class="section-heading">F. Local Session Experiment History</div>',
        unsafe_allow_html=True,
    )
    history: List[Dict[str, Any]] = st.session_state.get("session_history", [])
    col_msg, col_btn = st.columns([4, 1])
    with col_msg:
        st.caption(
            f"Stored strictly in current local browser session memory ({len(history)} run(s)). "
            "No images or results are written externally."
        )
    with col_btn:
        if st.button("Clear Session History", disabled=(len(history) == 0)):
            st.session_state["session_history"] = []
            st.rerun()

    if history:
        st.dataframe(pd.DataFrame(history), hide_index=True, use_container_width=True)
    else:
        st.info("No OODA defense runs recorded in the current session yet.")


def _render_footer() -> None:
    st.markdown(
        f"""
        <div class="research-footer">
            {", ".join(AUTHORS)} &nbsp;|&nbsp; {INSTITUTION}<br>
            Local OODA Medical Vision Defense Prototype &mdash; Bound to 127.0.0.1:8501
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_research_css()
    _render_header()

    paths_cfg = get_paths_config()
    bundle = get_cached_model_bundle()
    _render_system_status(bundle)

    mri = render_image_input(paths_cfg.dataset_root)
    if mri is not None:
        clean_pred = render_baseline_prediction(bundle, mri)
        if clean_pred is not None:
            attack_result = render_adversarial_attack(bundle, mri, clean_pred)

            st.markdown(
                '<div class="section-heading">D. OODA Defense Pipeline</div>',
                unsafe_allow_html=True,
            )

            has_adv = (
                attack_result is not None
                and st.session_state.get("attack_source_file") == mri.filename
            )
            source_options = ["Adversarial Image", "Clean Uploaded Image"] if has_adv else ["Clean Uploaded Image"]
            selected_source = st.radio(
                "Input to OODA Defense Pipeline",
                options=source_options,
                index=0,
                horizontal=True,
            )

            if selected_source == "Adversarial Image" and attack_result is not None:
                ooda_input_tensor = attack_result.x_adv
                ooda_input_cls = attack_result.adv_classification
                ooda_source_label = f"{attack_result.attack_type} (eps={attack_result.epsilon_label})"
            else:
                ooda_input_tensor = mri.x_pixel
                ooda_input_cls = clean_pred
                ooda_source_label = "Clean Uploaded MRI"

            if st.button("Run OODA Defense", type="primary"):
                with st.spinner("Executing Observe -> Orient -> Decide -> Act pipeline..."):
                    ooda_res = run_ooda_pipeline(
                        bundle=bundle,
                        x_pixel=ooda_input_tensor,
                        input_source_label=ooda_source_label,
                    )
                st.session_state["ooda_result"] = ooda_res
                st.session_state["ooda_source_file"] = mri.filename
                st.session_state["ooda_input_tensor"] = ooda_input_tensor
                _record_session_history(
                    mri.filename,
                    attack_result if selected_source == "Adversarial Image" else None,
                    ooda_res,
                )

            ooda_res: Optional[OODAPipelineResult] = st.session_state.get("ooda_result")
            if (
                ooda_res is not None
                and st.session_state.get("ooda_source_file") == mri.filename
            ):
                active_tensor = st.session_state.get("ooda_input_tensor", ooda_input_tensor)
                st.caption(
                    f"Evaluated input: **{ooda_res.input_source_label}** | "
                    f"Pipeline runtime: `{ooda_res.elapsed_ms:.1f} ms`"
                )

                render_observe_stage(ooda_res.observe, active_tensor)
                render_orient_stage(ooda_res.orient)
                render_decide_stage(ooda_res.decide)

                st.markdown("#### Stage 4: Act — Defense Response")
                render_act_result_details(
                    ooda_res.act,
                    active_tensor,
                    ooda_result=ooda_res,
                )

                render_decision_path_summary(
                    filename=mri.filename,
                    clean_pred=clean_pred,
                    attack_result=(
                        attack_result if selected_source == "Adversarial Image" else None
                    ),
                    ooda_result=ooda_res,
                )

            render_developer_act_tester(
                bundle=bundle,
                input_tensor=ooda_input_tensor,
                input_classification=ooda_input_cls,
            )

    _render_benchmark_reference()
    _render_session_history()
    _render_footer()


if __name__ == "__main__":
    main()
