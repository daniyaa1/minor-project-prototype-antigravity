"""Stage 4: Act Component, Complete Decision Path, and Developer Testing Mode."""

from typing import Optional

import pandas as pd
import streamlit as st
import torch

from config.settings import ACTION_LABELS, WAVELET_LEVEL, WAVELET_NAME
from services.model_loader import ModelBundle
from services.pipeline_service import (
    ActResult,
    AttackResult,
    ClassificationResult,
    OODAPipelineResult,
    execute_act_stage,
)
from services.preprocessing import tensor_to_pil


def render_act_result_details(
    act: ActResult,
    input_tensor: torch.Tensor,
    ooda_result: Optional[OODAPipelineResult] = None,
) -> None:
    """Renders the outcome of Pass-through (0), Repair (1), or Quarantine (2)."""
    if not act.executed:
        st.warning(act.status_banner or f"Act stage did not execute: {act.error}")
        return

    if act.is_developer_test:
        st.info(
            "Developer Testing Mode Output — Executed directly via the real Act module "
            "without an XGBoost meta-classifier decision."
        )

    if act.action_tier == 0:
        st.markdown(f'<div class="status-pass">{act.status_banner}</div>', unsafe_allow_html=True)
        st.markdown(act.explanation)
        col1, col2 = st.columns(2)
        with col1:
            if act.input_classification:
                st.metric(
                    "Input Classification (Before Act)",
                    act.input_classification.class_label,
                    delta=f"{act.input_classification.confidence * 100:.2f}% softmax",
                    delta_color="off",
                )
        with col2:
            if act.final_classification:
                st.metric(
                    "Final Classification (Pass-through)",
                    act.final_classification.class_label,
                    delta=f"{act.final_classification.confidence * 100:.2f}% softmax",
                    delta_color="off",
                )

    elif act.action_tier == 1:
        st.markdown(f'<div class="status-repair">{act.status_banner}</div>', unsafe_allow_html=True)
        st.markdown(act.explanation)
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(
                tensor_to_pil(input_tensor),
                caption="Input (Before Wavelet Repair)",
                use_container_width=True,
            )
        with col_img2:
            if act.repaired_tensor is not None:
                st.image(
                    tensor_to_pil(act.repaired_tensor),
                    caption=f"Repaired Image (2D DWT {WAVELET_NAME}, level {WAVELET_LEVEL}, BayesShrink)",
                    use_container_width=True,
                )

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            if act.input_classification:
                st.metric(
                    "Prediction Before Repair",
                    act.input_classification.class_label,
                    delta=f"{act.input_classification.confidence * 100:.2f}% softmax",
                    delta_color="off",
                )
        with col_m2:
            if act.final_classification:
                st.metric(
                    "Prediction After Repair",
                    act.final_classification.class_label,
                    delta=f"{act.final_classification.confidence * 100:.2f}% softmax",
                    delta_color="off",
                )
        with col_m3:
            changed_txt = "Yes (Class Changed)" if act.prediction_changed else "No (Same Class)"
            st.metric("Prediction Changed?", changed_txt)

        st.caption(
            "Note: Wavelet denoising suppresses high-frequency perturbations but does not "
            "guarantee restoration of the ground-truth class on all inputs."
        )

    elif act.action_tier == 2:
        st.markdown(
            f'<div class="status-quarantine">{act.status_banner}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(act.explanation)
        col_q1, col_q2 = st.columns([1.0, 1.4])
        with col_q1:
            st.image(
                tensor_to_pil(input_tensor),
                caption="Quarantined Input MRI (Flagged for Human Review)",
                use_container_width=True,
            )
        with col_q2:
            if act.input_classification:
                st.warning(
                    f"Unverified Reference Prediction (Not Trusted for Diagnosis): "
                    f"**{act.input_classification.class_label}** "
                    f"({act.input_classification.confidence * 100:.2f}% uncalibrated softmax)"
                )
            if ooda_result is not None:
                signal_rows = [
                    {
                        "Signal": "DAE MSE (S_pixel)",
                        "Value": (
                            f"{ooda_result.observe.dae.s_pixel:.6f}"
                            if ooda_result.observe.dae.executed
                            else "Unavailable"
                        ),
                    },
                    {
                        "Signal": "Mahalanobis (S_feature)",
                        "Value": (
                            f"{ooda_result.observe.mahalanobis.s_feature:.4f}"
                            if ooda_result.observe.mahalanobis.executed
                            else "Unavailable"
                        ),
                    },
                    {
                        "Signal": "Spatial IF (S_spatial)",
                        "Value": (
                            f"{ooda_result.observe.spatial_forest.s_spatial:.4f}"
                            if ooda_result.observe.spatial_forest.executed
                            else "Unavailable"
                        ),
                    },
                    {
                        "Signal": "MC Dropout (sigma2_MC)",
                        "Value": (
                            f"{ooda_result.orient.sigma2_mc:.6f}"
                            if ooda_result.orient.executed
                            else "Unavailable"
                        ),
                    },
                ]
                st.dataframe(pd.DataFrame(signal_rows), hide_index=True, use_container_width=True)
            if act.quarantine_packet:
                with st.expander("Quarantine Triage Telemetry Packet", expanded=False):
                    st.json(act.quarantine_packet)


def render_decision_path_summary(
    filename: str,
    clean_pred: ClassificationResult,
    attack_result: Optional[AttackResult],
    ooda_result: OODAPipelineResult,
) -> None:
    """Renders the concise vertical pipeline trace showing every genuinely executed stage."""
    st.markdown("#### Complete Decision Path")

    obs_parts = []
    if ooda_result.observe.dae.executed:
        obs_parts.append(f"S_pixel={ooda_result.observe.dae.s_pixel:.5f}")
    else:
        obs_parts.append("S_pixel=Missing")
    if ooda_result.observe.mahalanobis.executed:
        obs_parts.append(f"S_feature={ooda_result.observe.mahalanobis.s_feature:.3f}")
    else:
        obs_parts.append("S_feature=Missing")
    if ooda_result.observe.spatial_forest.executed:
        obs_parts.append(f"S_spatial={ooda_result.observe.spatial_forest.s_spatial:.3f}")
    else:
        obs_parts.append("S_spatial=Missing")

    orient_text = (
        f"sigma2_MC={ooda_result.orient.sigma2_mc:.6f} (T={ooda_result.orient.num_passes}, p={ooda_result.orient.dropout_p:.2f})"
        if ooda_result.orient.executed
        else "Orient unavailable"
    )

    if ooda_result.decide.executed:
        decide_class = "flow-step-active"
        decide_text = (
            f"Decide (XGBoost): Selected Action {ooda_result.decide.predicted_action} — "
            f"{ooda_result.decide.action_name}"
        )
    else:
        decide_class = "flow-step-blocked"
        decide_text = (
            "Decide (XGBoost): Halted — Missing "
            + ", ".join(ooda_result.decide.missing_components)
        )

    if ooda_result.act.executed:
        act_class = "flow-step-active"
        act_text = f"Act: {ooda_result.act.status_banner}"
        if ooda_result.act.action_tier == 2:
            final_text = "Final Result: QUARANTINED — Human review required (no automated diagnosis)"
        elif ooda_result.act.final_classification is not None:
            final_text = (
                f"Final Result: {ooda_result.act.final_classification.class_label} "
                f"({ooda_result.act.final_classification.confidence * 100:.2f}% softmax)"
            )
        else:
            final_text = "Final Result: Completed"
    else:
        act_class = "flow-step-blocked"
        act_text = "Act: Not executed (blocked at Decide stage)"
        final_text = "Final Result: Pipeline halted safely without automated routing"

    atk_text = (
        f"Adversarial Attack: {attack_result.attack_type} (eps={attack_result.epsilon_label}, "
        f"steps={attack_result.num_steps}) -> {attack_result.adv_classification.class_label} "
        f"({attack_result.adv_classification.confidence * 100:.2f}%)"
        if attack_result is not None
        else "Adversarial Attack: None (clean uploaded MRI evaluated)"
    )

    steps = [
        ("flow-step", f"Uploaded MRI: `{filename}` (224x224 RGB, [0, 1])"),
        (
            "flow-step",
            f"DenseNet-121 Baseline Prediction: {clean_pred.class_label} ({clean_pred.confidence * 100:.2f}% softmax)",
        ),
        ("flow-step", atk_text),
        ("flow-step", "Observe: " + " | ".join(obs_parts)),
        ("flow-step", f"Orient (MC Dropout): {orient_text}"),
        (decide_class, decide_text),
        (act_class, act_text),
        (act_class, final_text),
    ]

    for idx, (css_cls, text) in enumerate(steps):
        st.markdown(f'<div class="{css_cls}">{text}</div>', unsafe_allow_html=True)
        if idx < len(steps) - 1:
            st.markdown('<div class="flow-arrow">&darr;</div>', unsafe_allow_html=True)


def render_developer_act_tester(
    bundle: ModelBundle,
    input_tensor: torch.Tensor,
    input_classification: ClassificationResult,
) -> None:
    """Clearly separated developer-only mode to verify each Act action implementation independently."""
    with st.expander(
        "Developer-Only Testing Mode — Independent Act Path Verification (Not an XGBoost Prediction)",
        expanded=False,
    ):
        st.warning(
            "Developer Testing Mode: Manually invokes Action 0 (Pass-through), Action 1 "
            "(Wavelet Denoising + Re-inference), or Action 2 (Quarantine) directly on the "
            "active MRI tensor. Outputs shown here are NOT produced by the XGBoost meta-classifier."
        )
        selected_tier = st.radio(
            "Select Act Path to Verify",
            options=[0, 1, 2],
            format_func=lambda t: f"Action {t}: {ACTION_LABELS[t]}",
            horizontal=True,
            key="dev_test_action_tier",
        )
        if st.button("Execute Selected Action (Developer Test Mode)", key="run_dev_act_btn"):
            dev_res = execute_act_stage(
                bundle=bundle,
                x_pixel=input_tensor,
                action_tier=selected_tier,
                input_classification=input_classification,
                risk_metadata={"mode": "developer_independent_act_test"},
                is_developer_test=True,
            )
            st.session_state["dev_act_result"] = dev_res

        dev_res: Optional[ActResult] = st.session_state.get("dev_act_result")
        if dev_res is not None:
            render_act_result_details(dev_res, input_tensor, ooda_result=None)
