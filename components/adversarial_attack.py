"""Adversarial Attack Simulation Component (Pixel-Space FGSM & PGD)."""

from typing import Optional

import streamlit as st

from components.visualization import plot_perturbation_map
from config.settings import CLASS_DISPLAY_NAMES, EPSILON_OPTIONS, PGD_PRESETS
from services.model_loader import ModelBundle
from services.pipeline_service import (
    AttackResult,
    ClassificationResult,
    generate_adversarial_image,
)
from services.preprocessing import PreprocessedMRI, tensor_to_pil


def render_adversarial_attack(
    bundle: ModelBundle,
    mri: PreprocessedMRI,
    clean_pred: ClassificationResult,
) -> Optional[AttackResult]:
    """Renders controlled pixel-space FGSM / PGD adversarial attack demonstration."""
    st.markdown(
        '<div class="section-heading">C. Adversarial Attack Simulation (Controlled Demonstration)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Controlled adversarial demonstration operating strictly in [0, 1] pixel space "
        "prior to ImageNet normalization."
    )

    col_atk, col_eps, col_pgd, col_lbl = st.columns([1.0, 1.0, 1.4, 1.2])
    with col_atk:
        attack_type = st.selectbox("Attack Method", options=["FGSM", "PGD"])
    with col_eps:
        eps_label = st.selectbox(
            "Perturbation Budget (epsilon)",
            options=[label for label, _ in EPSILON_OPTIONS],
            index=2,  # 8/255 default
        )
        epsilon = dict(EPSILON_OPTIONS)[eps_label]
    with col_pgd:
        if attack_type == "PGD":
            preset_name = st.selectbox(
                "PGD Configuration",
                options=list(PGD_PRESETS.keys()),
                index=0,
                help=(
                    "PGD-10 (10 iterations) is used in the integrated defense evaluation; "
                    "PGD-20 (20 iterations) is used in the standalone vulnerability benchmark."
                ),
            )
            pgd_steps = int(PGD_PRESETS[preset_name]["steps"])
            st.caption(f"Iterations: `{pgd_steps}` | Step size alpha = `{eps_label} / 4`")
        else:
            pgd_steps = 1
            st.markdown("**FGSM Configuration**")
            st.caption("Single-step gradient sign perturbation (`1` step).")
    with col_lbl:
        default_idx = clean_pred.pred_idx
        known_true = st.session_state.get("known_true_class")
        if known_true in bundle.classes:
            default_idx = bundle.classes.index(known_true)
        target_idx = st.selectbox(
            "Reference Class for Loss Gradient",
            options=list(range(len(bundle.classes))),
            index=default_idx,
            format_func=lambda idx: CLASS_DISPLAY_NAMES.get(
                bundle.classes[idx], bundle.classes[idx]
            ),
            help="Untargeted attack maximizes cross-entropy loss with respect to this class.",
        )

    if st.button("Generate Adversarial Image", type="primary"):
        try:
            with st.spinner("Computing pixel-space adversarial perturbation..."):
                atk_result = generate_adversarial_image(
                    bundle=bundle,
                    x_pixel=mri.x_pixel,
                    target_class_idx=target_idx,
                    attack_type=attack_type,
                    epsilon=epsilon,
                    epsilon_label=eps_label,
                    pgd_steps=pgd_steps,
                )
            st.session_state["attack_result"] = atk_result
            st.session_state["attack_source_file"] = mri.filename
            # Reset stale OODA result whenever a new adversarial image is generated
            st.session_state.pop("ooda_result", None)
        except Exception as exc:
            st.error(f"Attack generation failed: {exc}")
            return None

    atk_result: Optional[AttackResult] = st.session_state.get("attack_result")
    if atk_result is None or st.session_state.get("attack_source_file") != mri.filename:
        return None

    col_clean, col_adv, col_diff = st.columns([1.0, 1.0, 1.0])
    with col_clean:
        st.image(
            tensor_to_pil(atk_result.x_clean),
            caption=(
                f"Clean MRI (224x224)\n"
                f"Prediction: {atk_result.clean_classification.class_label} "
                f"({atk_result.clean_classification.confidence * 100:.2f}%)"
            ),
            use_container_width=True,
        )
    with col_adv:
        st.image(
            tensor_to_pil(atk_result.x_adv),
            caption=(
                f"Adversarial MRI ({atk_result.attack_type}, eps={atk_result.epsilon_label})\n"
                f"Prediction: {atk_result.adv_classification.class_label} "
                f"({atk_result.adv_classification.confidence * 100:.2f}%)"
            ),
            use_container_width=True,
        )
    with col_diff:
        fig_diff = plot_perturbation_map(atk_result.perturbation, atk_result.epsilon)
        st.pyplot(fig_diff, clear_figure=True)

    flipped = (
        atk_result.adv_classification.pred_idx != atk_result.clean_classification.pred_idx
    )
    iter_text = (
        f"{atk_result.num_steps} iterations (alpha={atk_result.alpha:.5f})"
        if atk_result.attack_type == "PGD"
        else "1 step"
    )
    bounds = atk_result.bounds
    st.markdown(
        f"- **Selected Attack:** `{atk_result.attack_type}` | **Epsilon:** `{atk_result.epsilon_label}` (`{atk_result.epsilon:.5f}`) | **Iterations:** `{iter_text}`\n"
        f"- **Clean Prediction:** `{atk_result.clean_classification.class_label}` (`{atk_result.clean_classification.confidence * 100:.2f}%` softmax)\n"
        f"- **Adversarial Prediction:** `{atk_result.adv_classification.class_label}` (`{atk_result.adv_classification.confidence * 100:.2f}%` softmax) — "
        f"{'**Prediction changed under attack**' if flipped else '**Prediction remained unchanged**'}\n"
        f"- **Verified Perturbation Bounds:** max L-inf = `{bounds['max_l_inf']:.6f}`, "
        f"mean |Delta| = `{bounds['mean_perturbation']:.6f}`, "
        f"L2 norm = `{bounds['l2_norm']:.4f}`, "
        f"pixel range = `[{bounds['min_pixel_value']:.4f}, {bounds['max_pixel_value']:.4f}]`"
    )

    return atk_result
