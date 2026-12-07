"""Application configuration, model paths, hyperparameters, and verified benchmarks."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROTOTYPE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_REPO_ROOT = Path(
    os.getenv("OODA_SRC_ROOT", str(PROTOTYPE_ROOT.parent))
).expanduser()
EXTERNAL_PROJECT_ROOT = Path(
    "/Users/daniyaishteyaque/Documents/Minor Project/Minor Project Implementation"
)
EXTERNAL_DATASET_ROOT = Path(
    "/Users/daniyaishteyaque/Documents/Minor Project/BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI/Brain_Tumor_MRI_Dataset_Final"
)


def _load_dotenv_if_present() -> None:
    """Loads key=value pairs from Prototype/.env without external dependencies."""
    env_file = PROTOTYPE_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv_if_present()


def _resolve_existing_path(env_var: str, candidates: List[Path]) -> Path:
    """Returns configured path if set, otherwise first existing candidate or primary default."""
    override = os.getenv(env_var, "").strip()
    if override:
        return Path(override).expanduser()
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


# Project metadata
PROJECT_TITLE = (
    "Securing Medical Vision Classifiers via Multi-Tiered Agentic OODA Defense "
    "Frameworks: Evaluating Spatial Manifold Anomaly Detection and Epistemic Triage"
)
AUTHORS = ["Ameera Nausin", "Daniya Ishteyaque"]
INSTITUTION = "Amity School of Engineering & Technology, Amity University, Kolkata"
PRIVACY_DISCLAIMER = (
    "Research demonstration only. This prototype is not a medical diagnostic tool "
    "and must not be used for clinical decisions. All uploaded images are processed locally."
)

# Model & preprocessing constants (strictly matching src/utils/data_utils.py and checkpoint)
CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumor": "No Tumor",
    "pituitary": "Pituitary",
}
EXPECTED_DENSENET121_PARAMS = 6957956  # Exact parameter count verified on DenseNet121_brain_tumor.pth
EXPECTED_NUM_CLASSES = 4
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Upload validation bounds
ALLOWED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 8192

# Adversarial attack configuration
EPSILON_OPTIONS: List[Tuple[str, float]] = [
    ("2/255", 2.0 / 255.0),
    ("4/255", 4.0 / 255.0),
    ("8/255", 8.0 / 255.0),
    ("16/255", 16.0 / 255.0),
]
PGD_PRESETS = {
    "PGD-10 (Integrated Defense Eval)": {"steps": 10, "random_start": True},
    "PGD-20 (Vulnerability Benchmark)": {"steps": 20, "random_start": True},
}

# OODA hyperparameters (matching Notebook 05 & src/)
DAE_NOISE_STD = 0.10
DAE_TRAIN_EPOCHS = 10
MAHALANOBIS_REG_LAMBDA = 1e-4
ISOLATION_FOREST_ESTIMATORS = 100
ISOLATION_FOREST_MAX_SAMPLES = 256
ISOLATION_FOREST_RANDOM_STATE = 42
MC_DROPOUT_P = 0.20
MC_DROPOUT_PASSES = 10
WAVELET_NAME = "db4"
WAVELET_LEVEL = 2

ACTION_LABELS: Dict[int, str] = {
    0: "Pass-through",
    1: "Repair (Wavelet Denoising)",
    2: "Quarantine (Human Review)",
}

# Verified research benchmark reference tables (from executed Notebook 05 / README)
BENCHMARK_BASELINE = {
    "clean_accuracy": "98.76%",
    "correct_predictions": "878 / 889",
    "weighted_f1": "98.76%",
}
BENCHMARK_FGSM = [
    {"Epsilon": "2/255", "Adversarial Accuracy": "43.53%", "ASR": "55.92%"},
    {"Epsilon": "4/255", "Adversarial Accuracy": "18.45%", "ASR": "81.32%"},
    {"Epsilon": "8/255", "Adversarial Accuracy": "13.61%", "ASR": "86.33%"},
    {"Epsilon": "16/255", "Adversarial Accuracy": "13.27%", "ASR": "86.67%"},
]
BENCHMARK_PGD20 = [
    {"Epsilon": "2/255", "Adversarial Accuracy": "0.00%", "ASR": "100.00%"},
    {"Epsilon": "4/255", "Adversarial Accuracy": "0.00%", "ASR": "100.00%"},
    {"Epsilon": "8/255", "Adversarial Accuracy": "0.00%", "ASR": "100.00%"},
    {"Epsilon": "16/255", "Adversarial Accuracy": "0.00%", "ASR": "100.00%"},
]
BENCHMARK_INTEGRATED_DEFENSE = [
    {"Evaluation": "PGD-10, epsilon 8/255", "Safeguard Rate": "97.75%"},
    {"Evaluation": "Adaptive BPDA, epsilon 8/255", "Safeguard Rate": "95.39%"},
]


@dataclass(frozen=True)
class ModelPathsConfig:
    """Resolved local paths for checkpoints and optional reference dataset."""

    densenet_checkpoint: Path = field(
        default_factory=lambda: _resolve_existing_path(
            "OODA_DENSENET_CHECKPOINT",
            [
                PROTOTYPE_ROOT / "checkpoints" / "DenseNet121_brain_tumor.pth",
                PROJECT_REPO_ROOT / "models" / "DenseNet121_brain_tumor.pth",
                EXTERNAL_PROJECT_ROOT / "original" / "DenseNet121_brain_tumor.pth",
            ],
        )
    )
    dae_checkpoint: Path = field(
        default_factory=lambda: _resolve_existing_path(
            "OODA_DAE_CHECKPOINT",
            [
                PROTOTYPE_ROOT / "checkpoints" / "dae_weights.pth",
                PROJECT_REPO_ROOT / "results" / "master_pipeline" / "checkpoints" / "dae_weights.pth",
                EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "dae_weights.pth",
            ],
        )
    )
    mahalanobis_checkpoint: Path = field(
        default_factory=lambda: _resolve_existing_path(
            "OODA_MAHALANOBIS_CHECKPOINT",
            [
                PROTOTYPE_ROOT / "checkpoints" / "mahalanobis_params.pth",
                PROJECT_REPO_ROOT / "results" / "master_pipeline" / "checkpoints" / "mahalanobis_params.pth",
                EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "mahalanobis_params.pth",
            ],
        )
    )
    isolation_forest_checkpoint: Path = field(
        default_factory=lambda: _resolve_existing_path(
            "OODA_ISOLATION_FOREST_CHECKPOINT",
            [
                PROTOTYPE_ROOT / "checkpoints" / "token_forest.pkl",
                PROJECT_REPO_ROOT / "results" / "master_pipeline" / "checkpoints" / "token_forest.pkl",
                EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "token_forest.pkl",
            ],
        )
    )
    xgboost_checkpoint: Path = field(
        default_factory=lambda: _resolve_existing_path(
            "OODA_XGBOOST_CHECKPOINT",
            [
                PROTOTYPE_ROOT / "checkpoints" / "xgboost_meta_classifier.pkl",
                PROTOTYPE_ROOT / "checkpoints" / "xgboost_meta_classifier.json",
                PROJECT_REPO_ROOT / "results" / "master_pipeline" / "checkpoints" / "xgboost_meta_classifier.pkl",
                EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "xgboost_meta_classifier.pkl",
            ],
        )
    )
    dataset_root: Optional[Path] = field(
        default_factory=lambda: _resolve_existing_path(
            "OODA_DATASET_ROOT",
            [
                PROTOTYPE_ROOT / "data" / "Brain_Tumor_MRI_Dataset",
                PROJECT_REPO_ROOT / "data" / "Brain_Tumor_MRI_Dataset",
            ],
        )
    )


def get_paths_config() -> ModelPathsConfig:
    """Returns resolved ModelPathsConfig."""
    return ModelPathsConfig()
