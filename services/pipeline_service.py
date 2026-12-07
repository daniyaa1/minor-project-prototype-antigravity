"""End-to-end execution service for inference, adversarial attacks, and OODA defense."""

from dataclasses import dataclass, field
import datetime
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from config.settings import (
    ACTION_LABELS,
    CLASS_DISPLAY_NAMES,
    MC_DROPOUT_PASSES,
    WAVELET_LEVEL,
    WAVELET_NAME,
)
from services.model_loader import ModelBundle
from services.src_bridge import (
    HAS_PYWT,
    DynamicMitigationActuator,
    XGBoostRiskClassifier,
    fgsm_attack_pixel_space,
    normalize_pixel_tensor,
    pgd20_attack_pixel_space,
    verify_perturbation_bounds,
    wavelet_denoise_tensor,
)


@dataclass
class ClassificationResult:
    pred_idx: int
    class_key: str
    class_label: str
    confidence: float
    class_scores: Dict[str, float]


@dataclass
class AttackResult:
    attack_type: str
    epsilon: float
    epsilon_label: str
    num_steps: Optional[int]
    alpha: Optional[float]
    target_class_idx: int
    target_class_label: str
    x_clean: torch.Tensor  # CPU (1, 3, 224, 224)
    x_adv: torch.Tensor  # CPU (1, 3, 224, 224)
    perturbation: torch.Tensor  # CPU (1, 3, 224, 224)
    clean_classification: ClassificationResult
    adv_classification: ClassificationResult
    bounds: Dict[str, Any]


@dataclass
class DAEObservation:
    executed: bool
    s_pixel: Optional[float] = None
    reconstructed_tensor: Optional[torch.Tensor] = None
    error: Optional[str] = None


@dataclass
class MahalanobisObservation:
    executed: bool
    s_feature: Optional[float] = None
    per_class_distances: Optional[Dict[str, float]] = None
    error: Optional[str] = None


@dataclass
class SpatialObservation:
    executed: bool
    s_spatial: Optional[float] = None
    grid_scores: Optional[np.ndarray] = None  # shape (7, 7)
    error: Optional[str] = None


@dataclass
class ObserveResult:
    dae: DAEObservation
    mahalanobis: MahalanobisObservation
    spatial_forest: SpatialObservation

    @property
    def all_executed(self) -> bool:
        return self.dae.executed and self.mahalanobis.executed and self.spatial_forest.executed


@dataclass
class OrientResult:
    executed: bool
    num_passes: int = MC_DROPOUT_PASSES
    dropout_p: float = 0.20
    sigma2_mc: Optional[float] = None
    entropy: Optional[float] = None
    mean_probs: Optional[Dict[str, float]] = None
    class_variances: Optional[Dict[str, float]] = None
    class_stds: Optional[Dict[str, float]] = None
    error: Optional[str] = None


@dataclass
class DecideResult:
    executed: bool
    risk_vector: Optional[Dict[str, float]] = None
    predicted_action: Optional[int] = None
    action_name: Optional[str] = None
    action_probabilities: Optional[Dict[str, float]] = None
    missing_components: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class ActResult:
    executed: bool
    action_tier: Optional[int] = None
    status_banner: str = ""
    explanation: str = ""
    is_developer_test: bool = False
    input_classification: Optional[ClassificationResult] = None
    final_classification: Optional[ClassificationResult] = None
    repaired_tensor: Optional[torch.Tensor] = None
    prediction_changed: Optional[bool] = None
    quarantine_packet: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class OODAPipelineResult:
    input_source_label: str
    input_classification: ClassificationResult
    observe: ObserveResult
    orient: OrientResult
    decide: DecideResult
    act: ActResult
    elapsed_ms: float
    pipeline_halted: bool
    halt_reason: Optional[str] = None


def classify_image(bundle: ModelBundle, x_pixel: torch.Tensor) -> ClassificationResult:
    """Runs DenseNet-121 inference on a [0, 1] tensor after single ImageNet normalization."""
    if bundle.densenet is None:
        raise RuntimeError(bundle.statuses["densenet"].details)

    x_dev = x_pixel.detach().to(bundle.device)
    with torch.no_grad():
        x_norm = normalize_pixel_tensor(x_dev, bundle.device)
        logits = bundle.densenet(x_norm)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    class_key = bundle.classes[pred_idx]
    class_label = CLASS_DISPLAY_NAMES.get(class_key, class_key)
    class_scores = {
        CLASS_DISPLAY_NAMES.get(cls_k, cls_k): float(probs[i])
        for i, cls_k in enumerate(bundle.classes)
    }
    return ClassificationResult(
        pred_idx=pred_idx,
        class_key=class_key,
        class_label=class_label,
        confidence=float(probs[pred_idx]),
        class_scores=class_scores,
    )


def generate_adversarial_image(
    bundle: ModelBundle,
    x_pixel: torch.Tensor,
    target_class_idx: int,
    attack_type: str,
    epsilon: float,
    epsilon_label: str,
    pgd_steps: int = 10,
) -> AttackResult:
    """Generates FGSM or PGD adversarial sample strictly in [0, 1] pixel space."""
    if bundle.densenet is None:
        raise RuntimeError(bundle.statuses["densenet"].details)

    clean_classification = classify_image(bundle, x_pixel)
    x_clean_dev = x_pixel.detach().to(bundle.device)
    y_tensor = torch.tensor([target_class_idx], dtype=torch.long, device=bundle.device)

    attack_norm = attack_type.strip().upper()
    if attack_norm == "FGSM":
        x_adv_dev, perturb_dev = fgsm_attack_pixel_space(
            model=bundle.densenet,
            x_pixel=x_clean_dev,
            y=y_tensor,
            epsilon=epsilon,
            device=bundle.device,
        )
        steps_used = 1
        alpha_used = None
    elif attack_norm == "PGD":
        alpha_used = epsilon / 4.0
        steps_used = int(pgd_steps)
        x_adv_dev, perturb_dev = pgd20_attack_pixel_space(
            model=bundle.densenet,
            x_pixel=x_clean_dev,
            y=y_tensor,
            epsilon=epsilon,
            alpha=alpha_used,
            num_steps=steps_used,
            device=bundle.device,
            random_start=True,
        )
    else:
        raise ValueError(f"Unsupported attack type: {attack_type}")

    bounds = verify_perturbation_bounds(x_clean_dev, x_adv_dev, epsilon=epsilon)
    adv_classification = classify_image(bundle, x_adv_dev)
    target_key = bundle.classes[target_class_idx]

    return AttackResult(
        attack_type=attack_norm,
        epsilon=epsilon,
        epsilon_label=epsilon_label,
        num_steps=steps_used,
        alpha=alpha_used,
        target_class_idx=target_class_idx,
        target_class_label=CLASS_DISPLAY_NAMES.get(target_key, target_key),
        x_clean=x_pixel.detach().cpu(),
        x_adv=x_adv_dev.detach().cpu(),
        perturbation=perturb_dev.detach().cpu(),
        clean_classification=clean_classification,
        adv_classification=adv_classification,
        bounds=bounds,
    )


def run_observe_stage(bundle: ModelBundle, x_pixel: torch.Tensor) -> ObserveResult:
    """Executes all available Observe anomaly detectors genuinely."""
    x_dev = x_pixel.detach().to(bundle.device)
    x_norm = normalize_pixel_tensor(x_dev, bundle.device)

    # 1. Denoising Autoencoder (S_pixel)
    if bundle.dae is not None:
        with torch.no_grad():
            reconstructed = bundle.dae(x_dev)
            s_pixel = float(torch.mean((x_dev - reconstructed) ** 2, dim=[1, 2, 3]).item())
        dae_obs = DAEObservation(
            executed=True,
            s_pixel=s_pixel,
            reconstructed_tensor=reconstructed.detach().cpu(),
        )
    else:
        dae_obs = DAEObservation(
            executed=False,
            error=bundle.statuses["dae"].details,
        )

    # 2. Mahalanobis Feature Anomaly (S_feature)
    if bundle.mahalanobis is not None and bundle.densenet is not None:
        with torch.no_grad():
            z = bundle.mahalanobis.extract_features(bundle.densenet, x_norm)  # (1, 1024)
            means = bundle.mahalanobis.class_means.to(bundle.device)
            prec = bundle.mahalanobis.precision_matrix.to(bundle.device)
            diffs = z - means
            dists_sq = torch.sum(torch.mm(diffs, prec) * diffs, dim=1)
            dists = torch.sqrt(torch.clamp(dists_sq, min=0.0)).detach().cpu().numpy()
            s_feature = float(np.min(dists))
            per_class_dists = {
                CLASS_DISPLAY_NAMES.get(cls_k, cls_k): float(dists[i])
                for i, cls_k in enumerate(bundle.classes)
            }
        maha_obs = MahalanobisObservation(
            executed=True,
            s_feature=s_feature,
            per_class_distances=per_class_dists,
        )
    else:
        maha_obs = MahalanobisObservation(
            executed=False,
            error=bundle.statuses["mahalanobis"].details,
        )

    # 3. Spatial Isolation Forest (S_spatial) over 7x7 = 49 DenseBlock 4 vectors
    if bundle.isolation_forest is not None and bundle.densenet is not None:
        with torch.no_grad():
            tokens = bundle.isolation_forest.extract_spatial_tokens(
                bundle.densenet, x_norm
            ).cpu().numpy()  # (1, 49, 1024)
            flat_tokens = tokens.reshape(-1, tokens.shape[-1])
            scores = -bundle.isolation_forest.model.score_samples(flat_tokens)
            grid_7x7 = scores.reshape(7, 7)
            s_spatial = float(np.max(grid_7x7))
        spatial_obs = SpatialObservation(
            executed=True,
            s_spatial=s_spatial,
            grid_scores=grid_7x7,
        )
    else:
        spatial_obs = SpatialObservation(
            executed=False,
            error=bundle.statuses["isolation_forest"].details,
        )

    return ObserveResult(dae=dae_obs, mahalanobis=maha_obs, spatial_forest=spatial_obs)


def run_orient_stage(
    bundle: ModelBundle, x_pixel: torch.Tensor, num_passes: int = MC_DROPOUT_PASSES
) -> OrientResult:
    """Runs inference-time MC Dropout (p=0.20, T=10) via MCDropoutDenseNet."""
    if bundle.mc_dropout is None or bundle.densenet is None:
        return OrientResult(
            executed=False,
            error=bundle.statuses["mc_dropout"].details,
        )

    x_dev = x_pixel.detach().to(bundle.device)
    x_norm = normalize_pixel_tensor(x_dev, bundle.device)

    stochastic_probs = []
    with torch.no_grad():
        for _ in range(num_passes):
            probs = bundle.mc_dropout.forward_stochastic(x_norm)
            stochastic_probs.append(probs)

    stacked = torch.stack(stochastic_probs, dim=0)  # (T, 1, C)
    mean_probs = torch.mean(stacked, dim=0)  # (1, C)
    diffs = stacked - mean_probs.unsqueeze(0)
    var_per_class = torch.mean(diffs ** 2, dim=0).squeeze(0)  # (C,)
    std_per_class = torch.sqrt(torch.clamp(var_per_class, min=0.0))
    total_variance = float(torch.sum(var_per_class).item())
    entropy = float(
        -torch.sum(mean_probs * torch.log(mean_probs + 1e-12), dim=1).item()
    )

    mean_np = mean_probs.squeeze(0).cpu().numpy()
    var_np = var_per_class.cpu().numpy()
    std_np = std_per_class.cpu().numpy()

    return OrientResult(
        executed=True,
        num_passes=num_passes,
        dropout_p=bundle.mc_dropout.dropout_p,
        sigma2_mc=total_variance,
        entropy=entropy,
        mean_probs={
            CLASS_DISPLAY_NAMES.get(cls_k, cls_k): float(mean_np[i])
            for i, cls_k in enumerate(bundle.classes)
        },
        class_variances={
            CLASS_DISPLAY_NAMES.get(cls_k, cls_k): float(var_np[i])
            for i, cls_k in enumerate(bundle.classes)
        },
        class_stds={
            CLASS_DISPLAY_NAMES.get(cls_k, cls_k): float(std_np[i])
            for i, cls_k in enumerate(bundle.classes)
        },
    )


def run_decide_stage(
    bundle: ModelBundle, observe: ObserveResult, orient: OrientResult
) -> DecideResult:
    """Runs the trained XGBoost risk classifier ONLY if all 4 signals and checkpoint exist."""
    missing: List[str] = []
    if not observe.dae.executed:
        missing.append("Observe Tier 1 (MRIDAE S_pixel)")
    if not observe.mahalanobis.executed:
        missing.append("Observe Tier 2 (Mahalanobis S_feature)")
    if not observe.spatial_forest.executed:
        missing.append("Observe Tier 3 (Spatial Isolation Forest S_spatial)")
    if not orient.executed:
        missing.append("Orient (MC Dropout sigma2_MC)")
    if bundle.xgboost_classifier is None:
        missing.append("Decide (Trained XGBoost checkpoint)")

    if missing:
        return DecideResult(
            executed=False,
            missing_components=missing,
            error=(
                "Cannot execute XGBoost risk decision because required trained artifacts "
                "are unavailable: " + ", ".join(missing)
            ),
        )

    s_pixel_t = torch.tensor([observe.dae.s_pixel], dtype=torch.float32)
    s_feat_t = torch.tensor([observe.mahalanobis.s_feature], dtype=torch.float32)
    s_spat_t = torch.tensor([observe.spatial_forest.s_spatial], dtype=torch.float32)
    sigma2_t = torch.tensor([orient.sigma2_mc], dtype=torch.float32)

    r_matrix = XGBoostRiskClassifier.assemble_risk_vector(
        s_pixel_t, s_feat_t, s_spat_t, sigma2_t
    )
    preds, probs = bundle.xgboost_classifier.predict_risk_tier(r_matrix)
    action_idx = int(preds[0])
    prob_row = probs[0]

    return DecideResult(
        executed=True,
        risk_vector={
            "S_pixel": float(observe.dae.s_pixel),
            "S_feature": float(observe.mahalanobis.s_feature),
            "S_spatial": float(observe.spatial_forest.s_spatial),
            "sigma2_MC": float(orient.sigma2_mc),
        },
        predicted_action=action_idx,
        action_name=ACTION_LABELS.get(action_idx, f"Action {action_idx}"),
        action_probabilities={
            ACTION_LABELS.get(i, f"Action {i}"): float(prob_row[i])
            for i in range(len(prob_row))
        },
    )


def execute_act_stage(
    bundle: ModelBundle,
    x_pixel: torch.Tensor,
    action_tier: int,
    input_classification: Optional[ClassificationResult] = None,
    risk_metadata: Optional[Dict[str, Any]] = None,
    is_developer_test: bool = False,
) -> ActResult:
    """Executes Pass-through (0), Wavelet Repair (1), or Quarantine (2) using src/act/mitigation.py."""
    if bundle.densenet is None:
        return ActResult(
            executed=False,
            action_tier=action_tier,
            is_developer_test=is_developer_test,
            error=bundle.statuses["densenet"].details,
        )

    if input_classification is None:
        input_classification = classify_image(bundle, x_pixel)

    if action_tier == 0:
        final_cls = classify_image(bundle, x_pixel)
        return ActResult(
            executed=True,
            action_tier=0,
            status_banner="PASS — No mitigation applied.",
            explanation=(
                "The input MRI scan was passed directly to the DenseNet-121 classifier "
                "without applying wavelet denoising or quarantine."
            ),
            is_developer_test=is_developer_test,
            input_classification=input_classification,
            final_classification=final_cls,
            prediction_changed=(final_cls.pred_idx != input_classification.pred_idx),
        )

    if action_tier == 1:
        if not HAS_PYWT:
            return ActResult(
                executed=False,
                action_tier=1,
                is_developer_test=is_developer_test,
                input_classification=input_classification,
                error="PyWavelets (pywt) is required for db4 wavelet denoising.",
            )
        x_dev = x_pixel.detach().to(bundle.device)
        repaired_dev = wavelet_denoise_tensor(
            x_dev, wavelet=WAVELET_NAME, level=WAVELET_LEVEL
        )
        if repaired_dev.shape != x_dev.shape or not torch.isfinite(repaired_dev).all():
            return ActResult(
                executed=False,
                action_tier=1,
                is_developer_test=is_developer_test,
                input_classification=input_classification,
                error="Wavelet reconstruction produced invalid tensor dimensions or non-finite values.",
            )
        final_cls = classify_image(bundle, repaired_dev)
        changed = final_cls.pred_idx != input_classification.pred_idx
        return ActResult(
            executed=True,
            action_tier=1,
            status_banner="REPAIR — Wavelet denoising applied and image re-evaluated.",
            explanation=(
                f"Applied 2D Discrete Wavelet Transform ({WAVELET_NAME}, level {WAVELET_LEVEL}) "
                "with BayesShrink soft-thresholding on detail coefficients and waverec2 reconstruction, "
                "then re-evaluated the repaired scan through DenseNet-121."
            ),
            is_developer_test=is_developer_test,
            input_classification=input_classification,
            final_classification=final_cls,
            repaired_tensor=repaired_dev.detach().cpu(),
            prediction_changed=changed,
        )

    if action_tier == 2:
        actuator = DynamicMitigationActuator(
            bundle.densenet, normalize_pixel_tensor, bundle.classes
        )
        packet = actuator.execute_policy(
            policy_tier=2,
            x_pixel=x_pixel.detach().to(bundle.device),
            device=bundle.device,
            sample_metadata=risk_metadata or {},
        )
        packet.setdefault(
            "timestamp_utc",
            datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        )
        packet["unverified_reference_prediction"] = input_classification.class_label
        packet["unverified_reference_score"] = input_classification.confidence
        return ActResult(
            executed=True,
            action_tier=2,
            status_banner="QUARANTINE — Human review required.",
            explanation=(
                "The automated classifier output was withheld from diagnostic use. "
                "This scan is flagged for manual expert inspection; no clinical diagnosis is issued."
            ),
            is_developer_test=is_developer_test,
            input_classification=input_classification,
            final_classification=None,
            quarantine_packet=packet,
        )

    return ActResult(
        executed=False,
        action_tier=action_tier,
        is_developer_test=is_developer_test,
        error=f"Unsupported action tier: {action_tier}",
    )


def run_ooda_pipeline(
    bundle: ModelBundle,
    x_pixel: torch.Tensor,
    input_source_label: str,
) -> OODAPipelineResult:
    """Executes the OODA loop genuinely, stopping safely if required trained artifacts are missing."""
    t0 = time.perf_counter()
    input_cls = classify_image(bundle, x_pixel)
    observe_res = run_observe_stage(bundle, x_pixel)
    orient_res = run_orient_stage(bundle, x_pixel, num_passes=MC_DROPOUT_PASSES)
    decide_res = run_decide_stage(bundle, observe_res, orient_res)

    if decide_res.executed and decide_res.predicted_action is not None:
        act_res = execute_act_stage(
            bundle=bundle,
            x_pixel=x_pixel,
            action_tier=decide_res.predicted_action,
            input_classification=input_cls,
            risk_metadata={
                **(decide_res.risk_vector or {}),
                "tier_probs": list((decide_res.action_probabilities or {}).values()),
            },
            is_developer_test=False,
        )
        halted = not act_res.executed
        halt_reason = act_res.error if halted else None
    else:
        act_res = ActResult(
            executed=False,
            status_banner="PIPELINE HALTED — Decide stage could not execute.",
            explanation=(
                "No automated action was selected because the Decide stage requires all four "
                "risk signals and the trained XGBoost meta-classifier checkpoint."
            ),
            input_classification=input_cls,
            error=decide_res.error,
        )
        halted = True
        halt_reason = decide_res.error

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return OODAPipelineResult(
        input_source_label=input_source_label,
        input_classification=input_cls,
        observe=observe_res,
        orient=orient_res,
        decide=decide_res,
        act=act_res,
        elapsed_ms=elapsed_ms,
        pipeline_halted=halted,
        halt_reason=halt_reason,
    )
