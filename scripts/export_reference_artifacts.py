"""Optional utility to materialize Notebook 05 in-memory OODA artifacts locally.

In `experiments/05_master_integrated_ooda_pipeline_executed.ipynb`, the authors
saved `DenseNet121_brain_tumor.pth` and `dae_weights.pth` to disk, while fitting
the Mahalanobis statistics, Spatial Isolation Forest, and XGBoost risk classifier
in memory with SEED=42 on `Brain_Tumor_MRI_Dataset_Final`.

This script is NEVER run automatically by the prototype. Run it explicitly only
if you wish to export those three deterministic Notebook 05 artifacts into
`./checkpoints/` for full automated end-to-end local demonstration.
"""

import argparse
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROTOTYPE_ROOT = Path(__file__).resolve().parent.parent
if str(PROTOTYPE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_ROOT))

from config.settings import (  # noqa: E402
    CLASS_NAMES,
    ISOLATION_FOREST_ESTIMATORS,
    ISOLATION_FOREST_MAX_SAMPLES,
    ISOLATION_FOREST_RANDOM_STATE,
    MAHALANOBIS_REG_LAMBDA,
    get_paths_config,
)
from services.model_loader import _load_dae, _load_densenet, select_device  # noqa: E402
from services.src_bridge import (  # noqa: E402
    DualSpaceMRIDataset,
    FeatureMahalanobisDetector,
    MCDropoutDenseNet,
    SpatialPatchIsolationForest,
    XGBoostRiskClassifier,
    fgsm_attack_pixel_space,
    normalize_pixel_tensor,
    pgd20_attack_pixel_space,
)

SEED = 42


def _collect_split_samples(dataset_root: Path, split: str) -> list[tuple[str, int]]:
    split_dir = dataset_root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {cls_dir}")
        for fname in sorted(cls_dir.iterdir()):
            if (
                fname.is_file()
                and not fname.name.startswith(".")
                and fname.suffix.lower() in (".jpg", ".jpeg", ".png")
            ):
                samples.append((str(fname), cls_idx))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize Notebook 05 Mahalanobis, Isolation Forest, and XGBoost artifacts."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROTOTYPE_ROOT / "checkpoints",
        help="Directory to write mahalanobis_params.pth, token_forest.pkl, xgboost_meta_classifier.pkl",
    )
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    paths = get_paths_config()
    if paths.dataset_root is None or not (paths.dataset_root / "train").is_dir():
        raise FileNotFoundError(
            f"Brain_Tumor_MRI_Dataset_Final not found at {paths.dataset_root}. "
            "Set OODA_DATASET_ROOT before running this script."
        )

    device = select_device()
    densenet, _, _, dn_status = _load_densenet(paths.densenet_checkpoint, device)
    if densenet is None:
        raise RuntimeError(dn_status.details)
    dae, dae_status = _load_dae(paths.dae_checkpoint, device)
    if dae is None:
        raise RuntimeError(dae_status.details)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = _collect_split_samples(paths.dataset_root, "train")
    val_samples = _collect_split_samples(paths.dataset_root, "val")
    train_loader = DataLoader(DualSpaceMRIDataset(train_samples), batch_size=32, shuffle=True)
    val_loader = DataLoader(DualSpaceMRIDataset(val_samples), batch_size=32, shuffle=False)

    print(f"Loaded train={len(train_samples)}, val={len(val_samples)} on {device}.")

    # 1. Fit Mahalanobis (Notebook 05 Section 5.2 empirical pooled covariance + 1e-4*I)
    print("Fitting Mahalanobis feature statistics...")
    class_feats = {c: [] for c in range(len(CLASS_NAMES))}
    with torch.no_grad():
        for _, norm, labels, _ in train_loader:
            z = FeatureMahalanobisDetector.extract_features(densenet, norm.to(device)).cpu()
            for i in range(len(labels)):
                class_feats[int(labels[i].item())].append(z[i])

    means = torch.stack([torch.mean(torch.stack(class_feats[c]), dim=0) for c in range(len(CLASS_NAMES))])
    cov_acc = torch.zeros(1024, 1024)
    total_cnt = 0
    for c in range(len(CLASS_NAMES)):
        cz = torch.stack(class_feats[c])
        diff = cz - means[c].unsqueeze(0)
        cov_acc += torch.mm(diff.t(), diff)
        total_cnt += cz.size(0)
    cov_pooled = cov_acc / total_cnt
    precision = torch.inverse(cov_pooled + torch.eye(1024) * MAHALANOBIS_REG_LAMBDA)

    mahalanobis = FeatureMahalanobisDetector(
        num_classes=len(CLASS_NAMES), feature_dim=1024, reg_lambda=MAHALANOBIS_REG_LAMBDA
    )
    mahalanobis.class_means = means
    mahalanobis.precision_matrix = precision
    mahalanobis.is_fitted = True
    mahalanobis.save(str(out_dir / "mahalanobis_params.pth"))
    print(f"Saved {out_dir / 'mahalanobis_params.pth'}")

    # 2. Fit Spatial Isolation Forest (Notebook 05 Section 5.3)
    print("Fitting Spatial Isolation Forest...")
    forest = SpatialPatchIsolationForest(
        n_estimators=ISOLATION_FOREST_ESTIMATORS,
        max_samples=ISOLATION_FOREST_MAX_SAMPLES,
        random_state=ISOLATION_FOREST_RANDOM_STATE,
    )
    forest.fit(densenet, train_loader, device=device, max_samples_pool=10000)
    forest.save(str(out_dir / "token_forest.pkl"))
    print(f"Saved {out_dir / 'token_forest.pkl'}")

    # 3. Fit XGBoost Risk Meta-Classifier (Notebook 05 Section 6.2)
    print("Building validation risk vectors and fitting XGBoost risk classifier...")
    mc_wrapper = MCDropoutDenseNet(densenet, dropout_p=0.20).to(device)
    x_risk_list, y_risk_list, groups_list = [], [], []

    for pix, _, labels, filepaths in val_loader:
        pix, labels = pix.to(device), labels.to(device)
        adv_fgsm, _ = fgsm_attack_pixel_space(densenet, pix, labels, epsilon=4.0 / 255.0, device=device)
        adv_pgd, _ = pgd20_attack_pixel_space(
            densenet, pix, labels, epsilon=16.0 / 255.0, alpha=4.0 / 255.0, num_steps=10, device=device
        )
        grp_arr = np.array(filepaths)
        for batch_pix, tier_label in [(pix, 0), (adv_fgsm, 1), (adv_pgd, 2)]:
            norm = normalize_pixel_tensor(batch_pix, device)
            s_pix = dae.compute_anomaly_score(batch_pix)
            s_feat = mahalanobis.compute_anomaly_score(densenet, norm, device)
            s_tok = forest.compute_anomaly_score(densenet, norm, device)
            _, sigma2, _ = mc_wrapper.estimate_uncertainty(norm, num_passes=10)
            r_batch = XGBoostRiskClassifier.assemble_risk_vector(s_pix, s_feat, s_tok, sigma2)
            x_risk_list.append(r_batch)
            y_risk_list.append(np.full(len(batch_pix), tier_label))
            groups_list.append(grp_arr)

    x_risk = np.vstack(x_risk_list)
    y_risk = np.concatenate(y_risk_list)
    groups_risk = np.concatenate(groups_list)

    xgb_clf = XGBoostRiskClassifier(random_state=SEED)
    _, _, metrics = xgb_clf.fit_with_groups(x_risk, y_risk, groups_risk, val_size=0.2)
    xgb_clf.save(str(out_dir / "xgboost_meta_classifier.pkl"))
    print(f"Saved {out_dir / 'xgboost_meta_classifier.pkl'} | Metrics: {metrics}")


if __name__ == "__main__":
    main()
