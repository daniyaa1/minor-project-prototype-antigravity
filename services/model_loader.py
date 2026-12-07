"""Strict model and defense artifact loader reusing src/ architectures."""

from dataclasses import dataclass, field
from pathlib import Path
import pickle
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from config.settings import (
    CLASS_NAMES,
    EXPECTED_DENSENET121_PARAMS,
    EXPECTED_NUM_CLASSES,
    ISOLATION_FOREST_ESTIMATORS,
    ISOLATION_FOREST_MAX_SAMPLES,
    ISOLATION_FOREST_RANDOM_STATE,
    MAHALANOBIS_REG_LAMBDA,
    MC_DROPOUT_P,
    ModelPathsConfig,
    get_paths_config,
)

try:
    import timm
except ImportError:
    timm = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

from services.src_bridge import (
    FeatureMahalanobisDetector,
    MCDropoutDenseNet,
    MRIDenoisingAutoencoder,
    SpatialPatchIsolationForest,
    XGBoostRiskClassifier,
)


@dataclass
class ComponentStatus:
    """Execution readiness and provenance for one model/pipeline component."""

    name: str
    stage: str
    available: bool
    status_label: str
    artifact_path: Optional[str]
    details: str


@dataclass
class ModelBundle:
    """All genuinely loaded models, detectors, and explicit availability statuses."""

    device: torch.device
    classes: List[str]
    densenet: Optional[nn.Module] = None
    densenet_meta: Dict[str, Any] = field(default_factory=dict)
    dae: Optional[MRIDenoisingAutoencoder] = None
    mahalanobis: Optional[FeatureMahalanobisDetector] = None
    isolation_forest: Optional[SpatialPatchIsolationForest] = None
    mc_dropout: Optional[MCDropoutDenseNet] = None
    xgboost_classifier: Optional[XGBoostRiskClassifier] = None
    statuses: Dict[str, ComponentStatus] = field(default_factory=dict)

    @property
    def can_run_baseline(self) -> bool:
        return self.densenet is not None

    @property
    def can_run_full_ooda(self) -> bool:
        return (
            self.densenet is not None
            and self.dae is not None
            and self.mahalanobis is not None
            and self.isolation_forest is not None
            and self.mc_dropout is not None
            and self.xgboost_classifier is not None
        )

    def missing_for_full_ooda(self) -> List[ComponentStatus]:
        required_keys = [
            "densenet",
            "dae",
            "mahalanobis",
            "isolation_forest",
            "mc_dropout",
            "xgboost",
        ]
        return [
            self.statuses[k]
            for k in required_keys
            if k in self.statuses and not self.statuses[k].available
        ]


def select_device() -> torch.device:
    """Uses CUDA when available, otherwise falls back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_densenet(
    checkpoint_path: Path, device: torch.device
) -> tuple[Optional[nn.Module], Dict[str, Any], List[str], ComponentStatus]:
    if timm is None:
        return (
            None,
            {},
            list(CLASS_NAMES),
            ComponentStatus(
                name="DenseNet-121 Classifier",
                stage="Baseline / Orient / Feature Extractor",
                available=False,
                status_label="Missing Dependency",
                artifact_path=str(checkpoint_path),
                details="Package 'timm' is not installed in the active Python environment.",
            ),
        )

    if not checkpoint_path.is_file():
        return (
            None,
            {},
            list(CLASS_NAMES),
            ComponentStatus(
                name="DenseNet-121 Classifier",
                stage="Baseline / Orient / Feature Extractor",
                available=False,
                status_label="Checkpoint Missing",
                artifact_path=str(checkpoint_path),
                details=f"Checkpoint file not found at {checkpoint_path}",
            ),
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        required_keys = ["model_state_dict", "classes", "num_classes"]
        for key in required_keys:
            if key not in checkpoint:
                raise KeyError(f"Checkpoint missing required key '{key}'.")

        classes = list(checkpoint["classes"])
        num_classes = int(checkpoint["num_classes"])
        if num_classes != EXPECTED_NUM_CLASSES:
            raise ValueError(f"Expected num_classes={EXPECTED_NUM_CLASSES}, got {num_classes}.")
        if classes != CLASS_NAMES:
            raise ValueError(f"Unexpected class ordering {classes}; expected {CLASS_NAMES}.")

        model = timm.create_model("densenet121", pretrained=False, num_classes=num_classes)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        total_params = sum(p.numel() for p in model.parameters())
        if total_params != EXPECTED_DENSENET121_PARAMS:
            raise ValueError(
                f"Parameter count mismatch: expected {EXPECTED_DENSENET121_PARAMS:,}, got {total_params:,}."
            )

        model.to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        meta = {
            "checkpoint_path": str(checkpoint_path),
            "total_params": total_params,
            "num_classes": num_classes,
            "classes": classes,
            "device": str(device),
        }
        status = ComponentStatus(
            name="DenseNet-121 Classifier",
            stage="Baseline / Orient / Feature Extractor",
            available=True,
            status_label="Loaded (Verified)",
            artifact_path=str(checkpoint_path),
            details=f"Strict match loaded ({total_params:,} parameters) on {device}.",
        )
        return model, meta, classes, status
    except Exception as exc:
        return (
            None,
            {},
            list(CLASS_NAMES),
            ComponentStatus(
                name="DenseNet-121 Classifier",
                stage="Baseline / Orient / Feature Extractor",
                available=False,
                status_label="Load Error",
                artifact_path=str(checkpoint_path),
                details=f"Failed to load DenseNet-121 checkpoint: {exc}",
            ),
        )


def _load_dae(
    checkpoint_path: Path, device: torch.device
) -> tuple[Optional[MRIDenoisingAutoencoder], ComponentStatus]:
    if not checkpoint_path.is_file():
        return (
            None,
            ComponentStatus(
                name="MRIDAE (Denoising Autoencoder)",
                stage="Observe Tier 1 (Pixel)",
                available=False,
                status_label="Checkpoint Missing",
                artifact_path=str(checkpoint_path),
                details=f"DAE weights not found at {checkpoint_path}",
            ),
        )

    try:
        dae = MRIDenoisingAutoencoder(in_channels=3, latent_dim=128)
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        dae.load_state_dict(state, strict=True)
        dae.to(device)
        dae.eval()
        for param in dae.parameters():
            param.requires_grad = False
        total_params = sum(p.numel() for p in dae.parameters())
        return (
            dae,
            ComponentStatus(
                name="MRIDAE (Denoising Autoencoder)",
                stage="Observe Tier 1 (Pixel)",
                available=True,
                status_label="Loaded (Verified)",
                artifact_path=str(checkpoint_path),
                details=f"Strict match loaded ({total_params:,} parameters) on {device}.",
            ),
        )
    except Exception as exc:
        return (
            None,
            ComponentStatus(
                name="MRIDAE (Denoising Autoencoder)",
                stage="Observe Tier 1 (Pixel)",
                available=False,
                status_label="Load Error",
                artifact_path=str(checkpoint_path),
                details=f"Failed to load DAE weights: {exc}",
            ),
        )


def _load_mahalanobis(
    checkpoint_path: Path,
) -> tuple[Optional[FeatureMahalanobisDetector], ComponentStatus]:
    if not checkpoint_path.is_file():
        return (
            None,
            ComponentStatus(
                name="Mahalanobis Feature Statistics",
                stage="Observe Tier 2 (Feature)",
                available=False,
                status_label="Artifact Missing on Disk",
                artifact_path=str(checkpoint_path),
                details=(
                    f"Fitted Mahalanobis statistics file not found at {checkpoint_path}. "
                    "Notebook 05 computed these in memory on the training split without exporting a .pth file."
                ),
            ),
        )

    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        detector = FeatureMahalanobisDetector(
            num_classes=int(state.get("num_classes", EXPECTED_NUM_CLASSES)),
            feature_dim=int(state.get("feature_dim", 1024)),
            reg_lambda=float(state.get("reg_lambda", MAHALANOBIS_REG_LAMBDA)),
        )
        if "class_means" in state and "precision_matrix" in state:
            detector.class_means = state["class_means"].float()
            detector.precision_matrix = state["precision_matrix"].float()
        elif "means" in state and "precision" in state:
            detector.class_means = state["means"].float()
            detector.precision_matrix = state["precision"].float()
        else:
            raise KeyError(
                f"Unrecognized Mahalanobis checkpoint schema. Found keys: {list(state.keys())}"
            )

        if detector.class_means.shape != (EXPECTED_NUM_CLASSES, 1024):
            raise ValueError(f"Expected class_means shape (4, 1024), got {tuple(detector.class_means.shape)}")
        if detector.precision_matrix.shape != (1024, 1024):
            raise ValueError(
                f"Expected precision_matrix shape (1024, 1024), got {tuple(detector.precision_matrix.shape)}"
            )

        detector.shrinkage_factor = float(state.get("shrinkage_factor", 0.0))
        detector.is_fitted = bool(state.get("is_fitted", True))
        return (
            detector,
            ComponentStatus(
                name="Mahalanobis Feature Statistics",
                stage="Observe Tier 2 (Feature)",
                available=True,
                status_label="Loaded (Verified)",
                artifact_path=str(checkpoint_path),
                details="Loaded class-conditioned means (4x1024) and regularized precision matrix (1024x1024).",
            ),
        )
    except Exception as exc:
        return (
            None,
            ComponentStatus(
                name="Mahalanobis Feature Statistics",
                stage="Observe Tier 2 (Feature)",
                available=False,
                status_label="Load Error",
                artifact_path=str(checkpoint_path),
                details=f"Failed to load Mahalanobis statistics: {exc}",
            ),
        )


def _load_isolation_forest(
    checkpoint_path: Path,
) -> tuple[Optional[SpatialPatchIsolationForest], ComponentStatus]:
    if not checkpoint_path.is_file():
        return (
            None,
            ComponentStatus(
                name="Spatial Isolation Forest",
                stage="Observe Tier 3 (Spatial)",
                available=False,
                status_label="Artifact Missing on Disk",
                artifact_path=str(checkpoint_path),
                details=(
                    f"Fitted Isolation Forest file not found at {checkpoint_path}. "
                    "Notebook 05 fitted this in memory on training spatial vectors without exporting a .pkl file."
                ),
            ),
        )

    try:
        with open(checkpoint_path, "rb") as f:
            loaded = pickle.load(f)

        forest = SpatialPatchIsolationForest(
            n_estimators=ISOLATION_FOREST_ESTIMATORS,
            max_samples=ISOLATION_FOREST_MAX_SAMPLES,
            random_state=ISOLATION_FOREST_RANDOM_STATE,
        )
        if isinstance(loaded, dict) and "model" in loaded:
            forest.model = loaded["model"]
            forest.is_fitted = bool(loaded.get("is_fitted", True))
            forest.n_estimators = int(loaded.get("n_estimators", ISOLATION_FOREST_ESTIMATORS))
            forest.max_samples = int(loaded.get("max_samples", ISOLATION_FOREST_MAX_SAMPLES))
        else:
            forest.model = loaded
            forest.is_fitted = True

        if not hasattr(forest.model, "score_samples"):
            raise TypeError("Loaded object does not implement score_samples().")

        return (
            forest,
            ComponentStatus(
                name="Spatial Isolation Forest",
                stage="Observe Tier 3 (Spatial)",
                available=True,
                status_label="Loaded (Verified)",
                artifact_path=str(checkpoint_path),
                details=f"Loaded Isolation Forest ({forest.n_estimators} trees, max_samples={forest.max_samples}).",
            ),
        )
    except Exception as exc:
        return (
            None,
            ComponentStatus(
                name="Spatial Isolation Forest",
                stage="Observe Tier 3 (Spatial)",
                available=False,
                status_label="Load Error",
                artifact_path=str(checkpoint_path),
                details=f"Failed to load Spatial Isolation Forest: {exc}",
            ),
        )


def _load_xgboost(
    checkpoint_path: Path,
) -> tuple[Optional[XGBoostRiskClassifier], ComponentStatus]:
    if xgb is None:
        return (
            None,
            ComponentStatus(
                name="XGBoost Risk Meta-Classifier",
                stage="Decide (Risk Policy)",
                available=False,
                status_label="Missing Dependency",
                artifact_path=str(checkpoint_path),
                details="Package 'xgboost' is not installed in the active Python environment.",
            ),
        )

    if not checkpoint_path.is_file():
        return (
            None,
            ComponentStatus(
                name="XGBoost Risk Meta-Classifier",
                stage="Decide (Risk Policy)",
                available=False,
                status_label="Checkpoint Missing on Disk",
                artifact_path=str(checkpoint_path),
                details=(
                    f"Trained XGBoost checkpoint not found at {checkpoint_path}. "
                    "Notebook 05 trained this meta-classifier in memory on validation risk vectors without exporting a .pkl/.json file."
                ),
            ),
        )

    try:
        classifier = XGBoostRiskClassifier()
        suffix = checkpoint_path.suffix.lower()
        if suffix in (".json", ".ubj"):
            model = xgb.XGBClassifier()
            model.load_model(str(checkpoint_path))
            classifier.model = model
            classifier.is_fitted = True
        else:
            with open(checkpoint_path, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict) and "model" in loaded:
                classifier.model = loaded["model"]
                classifier.is_fitted = bool(loaded.get("is_fitted", True))
            else:
                classifier.model = loaded
                classifier.is_fitted = True

        if not hasattr(classifier.model, "predict_proba"):
            raise TypeError("Loaded XGBoost object does not implement predict_proba().")

        return (
            classifier,
            ComponentStatus(
                name="XGBoost Risk Meta-Classifier",
                stage="Decide (Risk Policy)",
                available=True,
                status_label="Loaded (Verified)",
                artifact_path=str(checkpoint_path),
                details="Loaded trained 3-class risk meta-classifier (Pass / Repair / Quarantine).",
            ),
        )
    except Exception as exc:
        return (
            None,
            ComponentStatus(
                name="XGBoost Risk Meta-Classifier",
                stage="Decide (Risk Policy)",
                available=False,
                status_label="Load Error",
                artifact_path=str(checkpoint_path),
                details=f"Failed to load XGBoost checkpoint: {exc}",
            ),
        )


def load_model_bundle(paths: Optional[ModelPathsConfig] = None) -> ModelBundle:
    """Loads all available models and reports exact status for every OODA component."""
    paths = paths or get_paths_config()
    device = select_device()

    densenet, densenet_meta, classes, densenet_status = _load_densenet(
        paths.densenet_checkpoint, device
    )
    dae, dae_status = _load_dae(paths.dae_checkpoint, device)
    mahalanobis, maha_status = _load_mahalanobis(paths.mahalanobis_checkpoint)
    isolation_forest, iso_status = _load_isolation_forest(paths.isolation_forest_checkpoint)
    xgb_clf, xgb_status = _load_xgboost(paths.xgboost_checkpoint)

    if densenet is not None:
        mc_dropout = MCDropoutDenseNet(densenet, dropout_p=MC_DROPOUT_P).to(device)
        mc_status = ComponentStatus(
            name="MC Dropout Epistemic Estimator",
            stage="Orient (Uncertainty)",
            available=True,
            status_label="Ready (Injected Dropout)",
            artifact_path=str(paths.densenet_checkpoint),
            details=f"Uses verified DenseNet-121 backbone with p={MC_DROPOUT_P:.2f} stochastic passes.",
        )
    else:
        mc_dropout = None
        mc_status = ComponentStatus(
            name="MC Dropout Epistemic Estimator",
            stage="Orient (Uncertainty)",
            available=False,
            status_label="Blocked (Backbone Missing)",
            artifact_path=str(paths.densenet_checkpoint),
            details="Requires DenseNet-121 checkpoint to run stochastic passes.",
        )

    wavelet_status = ComponentStatus(
        name="Wavelet BayesShrink Denoiser",
        stage="Act (Repair)",
        available=HAS_PYWT,
        status_label="Ready (PyWavelets db4)" if HAS_PYWT else "Missing Dependency",
        artifact_path=None,
        details=(
            f"PyWavelets {pywt.__version__} available (2D DWT db4, level 2)."
            if HAS_PYWT
            else "Package 'PyWavelets' is required for db4 wavelet denoising."
        ),
    )

    statuses = {
        "densenet": densenet_status,
        "dae": dae_status,
        "mahalanobis": maha_status,
        "isolation_forest": iso_status,
        "mc_dropout": mc_status,
        "xgboost": xgb_status,
        "wavelet": wavelet_status,
    }

    return ModelBundle(
        device=device,
        classes=classes,
        densenet=densenet,
        densenet_meta=densenet_meta,
        dae=dae,
        mahalanobis=mahalanobis,
        isolation_forest=isolation_forest,
        mc_dropout=mc_dropout,
        xgboost_classifier=xgb_clf,
        statuses=statuses,
    )
