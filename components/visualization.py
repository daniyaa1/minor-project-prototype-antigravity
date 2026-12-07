"""Institutional styling and genuine data-backed matplotlib visualizations."""

from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

NAVY = "#0F294A"
TEAL = "#0D7377"
SLATE = "#475569"
BORDER = "#CBD5E1"
BG_CARD = "#F8FAFC"


def inject_research_css() -> None:
    """Applies a clean, restrained academic research aesthetic."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #132033;
        }
        .research-header {
            border-bottom: 2px solid #0F294A;
            padding-bottom: 0.75rem;
            margin-bottom: 1rem;
        }
        .research-title {
            color: #0F294A;
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.3;
            margin-bottom: 0.25rem;
        }
        .research-subtitle {
            color: #475569;
            font-size: 0.92rem;
            margin: 0;
        }
        .disclaimer-banner {
            background-color: #F4F7FA;
            border-left: 4px solid #0F294A;
            border-top: 1px solid #DCE3EB;
            border-right: 1px solid #DCE3EB;
            border-bottom: 1px solid #DCE3EB;
            padding: 0.75rem 1rem;
            border-radius: 4px;
            font-size: 0.88rem;
            color: #1E293B;
            margin-bottom: 1.25rem;
        }
        .section-heading {
            color: #0F294A;
            font-size: 1.15rem;
            font-weight: 700;
            border-bottom: 1px solid #DCE3EB;
            padding-bottom: 0.35rem;
            margin-top: 1.25rem;
            margin-bottom: 0.75rem;
        }
        .stage-box {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0D7377;
            border-radius: 4px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .stage-box-halt {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 4px solid #991B1B;
            border-radius: 4px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
        }
        .status-pass {
            background-color: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 5px solid #065F46;
            color: #064E3B;
            padding: 0.8rem 1rem;
            border-radius: 4px;
            font-weight: 600;
        }
        .status-repair {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 5px solid #0F294A;
            color: #0F294A;
            padding: 0.8rem 1rem;
            border-radius: 4px;
            font-weight: 600;
        }
        .status-quarantine {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 5px solid #991B1B;
            color: #7F1D1D;
            padding: 0.8rem 1rem;
            border-radius: 4px;
            font-weight: 600;
        }
        .flow-step {
            border: 1px solid #CBD5E1;
            background-color: #FFFFFF;
            border-radius: 4px;
            padding: 0.5rem 0.8rem;
            margin: 0.25rem 0;
            font-size: 0.9rem;
        }
        .flow-step-active {
            border: 2px solid #0F294A;
            background-color: #F0F5FA;
            border-radius: 4px;
            padding: 0.55rem 0.85rem;
            margin: 0.25rem 0;
            font-size: 0.92rem;
            font-weight: 600;
        }
        .flow-step-blocked {
            border: 1px dashed #B91C1C;
            background-color: #FEF2F2;
            border-radius: 4px;
            padding: 0.5rem 0.8rem;
            margin: 0.25rem 0;
            font-size: 0.9rem;
            color: #7F1D1D;
        }
        .flow-arrow {
            text-align: center;
            color: #475569;
            font-weight: 700;
            line-height: 1.0;
            margin: 0.1rem 0;
        }
        .research-footer {
            border-top: 1px solid #CBD5E1;
            margin-top: 2rem;
            padding-top: 0.75rem;
            font-size: 0.85rem;
            color: #475569;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def plot_class_probabilities(scores: Dict[str, float], title: str) -> plt.Figure:
    """Plots horizontal bar chart of softmax scores across the 4 MRI classes."""
    labels = list(scores.keys())
    values = [scores[k] * 100.0 for k in labels]

    fig, ax = plt.subplots(figsize=(5.4, 2.5), dpi=140)
    y_pos = np.arange(len(labels))
    colors = [NAVY if v == max(values) else TEAL for v in values]
    bars = ax.barh(y_pos, values, color=colors, edgecolor="#0F294A", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Uncalibrated Softmax Score (%)", fontsize=9, color=SLATE)
    ax.set_title(title, fontsize=10, fontweight="bold", color=NAVY)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 101),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8.5,
            color="#132033",
        )
    fig.tight_layout()
    return fig


def plot_perturbation_map(
    perturbation_tensor, epsilon: float
) -> plt.Figure:
    """Plots true unexaggerated |x_adv - x_clean| magnitude map with real scale."""
    diff = np.abs(perturbation_tensor.squeeze(0).permute(1, 2, 0).numpy())
    diff_gray = np.mean(diff, axis=2)

    fig, ax = plt.subplots(figsize=(3.8, 3.2), dpi=140)
    vmax = max(float(epsilon), 1e-6)
    im = ax.imshow(diff_gray, cmap="cividis", vmin=0.0, vmax=vmax)
    ax.set_title(
        f"Mean |Delta| per Pixel (Scale: 0 to eps={vmax:.4f})",
        fontsize=9,
        fontweight="bold",
        color=NAVY,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def plot_spatial_heatmap(grid_scores: np.ndarray) -> plt.Figure:
    """Plots the genuine 7x7 spatial Isolation Forest anomaly score grid."""
    fig, ax = plt.subplots(figsize=(4.0, 3.4), dpi=140)
    im = ax.imshow(grid_scores, cmap="YlGnBu")
    ax.set_title(
        "Spatial Isolation Forest (7x7 DenseBlock 4 Grid)",
        fontsize=9.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.set_xlabel("Spatial Column (0-6)", fontsize=8.5, color=SLATE)
    ax.set_ylabel("Spatial Row (0-6)", fontsize=8.5, color=SLATE)
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.tick_params(labelsize=8)

    mid = (float(np.min(grid_scores)) + float(np.max(grid_scores))) / 2.0
    for r in range(7):
        for c in range(7):
            val = float(grid_scores[r, c])
            txt_color = "white" if val > mid else "#0F294A"
            ax.text(
                c,
                r,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def plot_mc_dropout_variability(
    mean_probs: Dict[str, float], class_stds: Dict[str, float]
) -> plt.Figure:
    """Plots mean predictive probabilities with +/- 1 SD error bars across T stochastic passes."""
    labels = list(mean_probs.keys())
    means = [mean_probs[k] * 100.0 for k in labels]
    stds = [class_stds[k] * 100.0 for k in labels]

    fig, ax = plt.subplots(figsize=(5.4, 2.5), dpi=140)
    y_pos = np.arange(len(labels))
    ax.barh(
        y_pos,
        means,
        xerr=stds,
        color=TEAL,
        edgecolor=NAVY,
        linewidth=0.6,
        ecolor=NAVY,
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Stochastic Mean Probability +/- 1 SD (%)", fontsize=9, color=SLATE)
    ax.set_title(
        "MC Dropout Class-wise Variability (T=10, p=0.20)",
        fontsize=10,
        fontweight="bold",
        color=NAVY,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_action_probabilities(action_probs: Dict[str, float]) -> plt.Figure:
    """Plots XGBoost decision probabilities over the three OODA actions."""
    labels = list(action_probs.keys())
    values = [action_probs[k] * 100.0 for k in labels]

    fig, ax = plt.subplots(figsize=(5.2, 2.2), dpi=140)
    y_pos = np.arange(len(labels))
    colors = [NAVY if v == max(values) else "#64748B" for v in values]
    bars = ax.barh(y_pos, values, color=colors, edgecolor=NAVY, linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("XGBoost Action Probability (%)", fontsize=9, color=SLATE)
    ax.set_title("Decide Stage Action Probabilities", fontsize=10, fontweight="bold", color=NAVY)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 102),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8.5,
        )
    fig.tight_layout()
    return fig
