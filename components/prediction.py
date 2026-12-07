"""Section B: Baseline DenseNet-121 Prediction Component."""

from typing import Optional

import pandas as pd
import streamlit as st

from components.visualization import plot_class_probabilities
from services.model_loader import ModelBundle
from services.pipeline_service import ClassificationResult, classify_image
from services.preprocessing import PreprocessedMRI


def render_baseline_prediction(
    bundle: ModelBundle, mri: PreprocessedMRI
) -> Optional[ClassificationResult]:
    """Runs DenseNet-121 baseline inference and displays uncalibrated softmax scores."""
    st.markdown('<div class="section-heading">B. Baseline DenseNet-121 Prediction</div>', unsafe_allow_html=True)

    if not bundle.can_run_baseline:
        st.error(
            f"DenseNet-121 classifier cannot run: {bundle.statuses['densenet'].details}"
        )
        return None

    try:
        result = classify_image(bundle, mri.x_pixel)
    except Exception as exc:
        st.error(f"Baseline inference failed: {exc}")
        return None

    col_metrics, col_chart = st.columns([1.1, 1.4])
    with col_metrics:
        st.metric("Predicted Class", result.class_label)
        st.metric(
            "Uncalibrated Model Softmax Score",
            f"{result.confidence * 100.0:.2f}%",
        )
        st.caption(
            "Note: This value is the raw DenseNet-121 softmax output score, "
            "not a calibrated diagnostic probability."
        )

        df_scores = pd.DataFrame(
            [
                {
                    "Class": cls_name,
                    "Softmax Score": f"{prob * 100.0:.2f}%",
                    "Raw Probability": f"{prob:.6f}",
                }
                for cls_name, prob in result.class_scores.items()
            ]
        )
        st.dataframe(df_scores, hide_index=True, use_container_width=True)

    with col_chart:
        fig = plot_class_probabilities(
            result.class_scores, "DenseNet-121 Class-wise Softmax Scores (Clean MRI)"
        )
        st.pyplot(fig, clear_figure=True)

    return result
