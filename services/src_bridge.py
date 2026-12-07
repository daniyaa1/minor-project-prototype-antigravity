"""Clean loader for original src/ modules without triggering broken package __init__.py files."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

from config.settings import PROJECT_REPO_ROOT


def _load_module_from_src(module_alias: str, relative_path: str) -> ModuleType:
    """Loads a Python module directly from the parent repo's src/ tree."""
    if module_alias in sys.modules:
        return sys.modules[module_alias]

    file_path = PROJECT_REPO_ROOT / relative_path
    if not file_path.is_file():
        raise FileNotFoundError(f"Required original source module not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_alias, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create module spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_alias] = module
    spec.loader.exec_module(module)
    return module


_data_utils = _load_module_from_src("orig_src_data_utils", "src/utils/data_utils.py")
_attack_utils = _load_module_from_src("orig_src_attack_utils", "src/utils/attack_utils.py")
_dae_mod = _load_module_from_src("orig_src_dae", "src/models/dae.py")
_maha_mod = _load_module_from_src("orig_src_mahalanobis", "src/observe/mahalanobis.py")
_iso_mod = _load_module_from_src(
    "orig_src_patch_if", "src/observe/patch_isolation_forest.py"
)
_mc_mod = _load_module_from_src("orig_src_mc_dropout", "src/orient/mc_dropout.py")
_xgb_mod = _load_module_from_src("orig_src_xgboost_risk", "src/decide/xgboost_risk.py")
_mit_mod = _load_module_from_src("orig_src_mitigation", "src/act/mitigation.py")

get_eval_transforms = _data_utils.get_eval_transforms
DualSpaceMRIDataset = _data_utils.DualSpaceMRIDataset

normalize_pixel_tensor = _attack_utils.normalize_pixel_tensor
fgsm_attack_pixel_space = _attack_utils.fgsm_attack_pixel_space
pgd20_attack_pixel_space = _attack_utils.pgd20_attack_pixel_space
verify_perturbation_bounds = _attack_utils.verify_perturbation_bounds

MRIDenoisingAutoencoder = _dae_mod.MRIDenoisingAutoencoder
FeatureMahalanobisDetector = _maha_mod.FeatureMahalanobisDetector
SpatialPatchIsolationForest = _iso_mod.SpatialPatchIsolationForest
MCDropoutDenseNet = _mc_mod.MCDropoutDenseNet
XGBoostRiskClassifier = _xgb_mod.XGBoostRiskClassifier

HAS_PYWT = _mit_mod.HAS_PYWT
wavelet_denoise_tensor = _mit_mod.wavelet_denoise_tensor
DynamicMitigationActuator = _mit_mod.DynamicMitigationActuator
