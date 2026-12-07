"""Automated end-to-end verification tests covering all 14 prototype test cases."""

import io
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from sklearn.ensemble import IsolationForest
import torch
import xgboost as xgb

PROTOTYPE_ROOT = Path(__file__).resolve().parent.parent
if str(PROTOTYPE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_ROOT))

from config.settings import ModelPathsConfig, get_paths_config  # noqa: E402
from services.model_loader import load_model_bundle  # noqa: E402
from services.pipeline_service import (  # noqa: E402
    classify_image,
    execute_act_stage,
    generate_adversarial_image,
    run_ooda_pipeline,
    run_orient_stage,
)
from services.preprocessing import (  # noqa: E402
    ImageValidationError,
    validate_and_preprocess_bytes,
)


def _make_synthetic_mri_bytes(fmt: str = "PNG") -> bytes:
    """Creates a valid non-uniform synthetic grayscale/RGB MRI-like image in memory."""
    yy, xx = np.mgrid[0:256, 0:256]
    dist = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    arr = np.clip(220.0 * np.exp(-(dist ** 2) / (2 * 55 ** 2)), 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


class TestPrototypeEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = get_paths_config()
        cls.bundle = load_model_bundle(cls.paths)

    def test_01_valid_mri_upload_and_preprocessing(self) -> None:
        raw = _make_synthetic_mri_bytes("PNG")
        mri = validate_and_preprocess_bytes(raw, "sample_scan.png")
        self.assertEqual(tuple(mri.x_pixel.shape), (1, 3, 224, 224))
        self.assertEqual(tuple(mri.x_norm.shape), (1, 3, 224, 224))
        self.assertGreaterEqual(float(mri.x_pixel.min()), 0.0)
        self.assertLessEqual(float(mri.x_pixel.max()), 1.0)

    def test_02_invalid_image_uploads_rejected(self) -> None:
        with self.assertRaises(ImageValidationError):
            validate_and_preprocess_bytes(b"not-an-image", "bad.png")
        with self.assertRaises(ImageValidationError):
            validate_and_preprocess_bytes(_make_synthetic_mri_bytes("PNG"), "scan.gif")
        with self.assertRaises(ImageValidationError):
            validate_and_preprocess_bytes(b"", "empty.jpg")

        # Uniform zero-variance image rejected
        uniform = Image.new("RGB", (224, 224), color=(128, 128, 128))
        buf = io.BytesIO()
        uniform.save(buf, format="PNG")
        with self.assertRaises(ImageValidationError):
            validate_and_preprocess_bytes(buf.getvalue(), "blank.png")

    def test_03_missing_checkpoints_handled_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_paths = ModelPathsConfig(
                densenet_checkpoint=tmp / "missing_dn.pth",
                dae_checkpoint=tmp / "missing_dae.pth",
                mahalanobis_checkpoint=tmp / "missing_maha.pth",
                isolation_forest_checkpoint=tmp / "missing_if.pkl",
                xgboost_checkpoint=tmp / "missing_xgb.pkl",
                dataset_root=None,
            )
            missing_bundle = load_model_bundle(missing_paths)
            self.assertFalse(missing_bundle.can_run_baseline)
            self.assertFalse(missing_bundle.can_run_full_ooda)
            self.assertEqual(missing_bundle.device.type, "cpu" if not torch.cuda.is_available() else "cuda")

    def test_04_baseline_densenet_and_attacks(self) -> None:
        self.assertTrue(self.bundle.can_run_baseline, "DenseNet-121 checkpoint should be loaded.")
        self.assertEqual(self.bundle.densenet_meta["total_params"], 6957956)
        self.assertEqual(self.bundle.classes, ["glioma", "meningioma", "no_tumor", "pituitary"])

        mri = validate_and_preprocess_bytes(_make_synthetic_mri_bytes("JPEG"), "test.jpg")
        clean_cls = classify_image(self.bundle, mri.x_pixel)
        self.assertIn(clean_cls.class_key, self.bundle.classes)
        self.assertAlmostEqual(sum(clean_cls.class_scores.values()), 1.0, places=4)

        eps = 8.0 / 255.0
        fgsm_res = generate_adversarial_image(
            self.bundle, mri.x_pixel, clean_cls.pred_idx, "FGSM", eps, "8/255"
        )
        self.assertTrue(fgsm_res.bounds["passed_verification"])
        self.assertEqual(fgsm_res.num_steps, 1)

        pgd_res = generate_adversarial_image(
            self.bundle, mri.x_pixel, clean_cls.pred_idx, "PGD", eps, "8/255", pgd_steps=10
        )
        self.assertTrue(pgd_res.bounds["passed_verification"])
        self.assertEqual(pgd_res.num_steps, 10)

    def test_05_observe_dae_orient_and_missing_halt(self) -> None:
        mri = validate_and_preprocess_bytes(_make_synthetic_mri_bytes("PNG"), "mri.png")
        ooda_res = run_ooda_pipeline(self.bundle, mri.x_pixel, "Clean test")

        # DAE and MC Dropout must execute genuinely using the saved checkpoints
        self.assertTrue(ooda_res.observe.dae.executed)
        self.assertIsNotNone(ooda_res.observe.dae.s_pixel)
        self.assertTrue(ooda_res.orient.executed)
        self.assertEqual(ooda_res.orient.num_passes, 10)
        self.assertIsNotNone(ooda_res.orient.sigma2_mc)

        # If Mahalanobis/IF/XGBoost are missing on disk, Decide must halt instead of faking
        if not self.bundle.can_run_full_ooda:
            self.assertTrue(ooda_res.pipeline_halted)
            self.assertFalse(ooda_res.decide.executed)
            self.assertGreater(len(ooda_res.decide.missing_components), 0)

    def test_06_all_three_act_paths_execute_genuinely(self) -> None:
        mri = validate_and_preprocess_bytes(_make_synthetic_mri_bytes("PNG"), "mri.png")
        clean_cls = classify_image(self.bundle, mri.x_pixel)

        act0 = execute_act_stage(self.bundle, mri.x_pixel, 0, clean_cls, is_developer_test=True)
        self.assertTrue(act0.executed)
        self.assertEqual(act0.status_banner, "PASS — No mitigation applied.")
        self.assertIsNotNone(act0.final_classification)

        act1 = execute_act_stage(self.bundle, mri.x_pixel, 1, clean_cls, is_developer_test=True)
        self.assertTrue(act1.executed)
        self.assertEqual(act1.status_banner, "REPAIR — Wavelet denoising applied and image re-evaluated.")
        self.assertIsNotNone(act1.repaired_tensor)
        self.assertEqual(tuple(act1.repaired_tensor.shape), (1, 3, 224, 224))
        self.assertIsNotNone(act1.final_classification)

        act2 = execute_act_stage(self.bundle, mri.x_pixel, 2, clean_cls, is_developer_test=True)
        self.assertTrue(act2.executed)
        self.assertEqual(act2.status_banner, "QUARANTINE — Human review required.")
        self.assertIsNone(act2.final_classification)
        self.assertIsNotNone(act2.quarantine_packet)

    def test_07_full_ooda_with_serialized_artifacts_contract(self) -> None:
        """Verifies full Observe -> Orient -> Decide -> Act flow when all 5 checkpoints exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            maha_path = tmp / "mahalanobis_params.pth"
            if_path = tmp / "token_forest.pkl"
            xgb_path = tmp / "xgboost_meta_classifier.pkl"

            torch.save(
                {
                    "class_means": torch.zeros(4, 1024),
                    "precision_matrix": torch.eye(1024),
                    "num_classes": 4,
                    "feature_dim": 1024,
                    "reg_lambda": 1e-4,
                    "is_fitted": True,
                },
                maha_path,
            )

            rng = np.random.default_rng(42)
            iso = IsolationForest(n_estimators=10, max_samples=32, random_state=42)
            iso.fit(rng.normal(size=(64, 1024)))
            with open(if_path, "wb") as f:
                pickle.dump({"model": iso, "is_fitted": True, "n_estimators": 10, "max_samples": 32}, f)

            clf = xgb.XGBClassifier(n_estimators=5, max_depth=2, random_state=42)
            X_syn = np.array([[0.01, 1.0, 0.4, 0.001], [0.05, 5.0, 0.5, 0.05], [0.2, 12.0, 0.7, 0.2]] * 4)
            y_syn = np.array([0, 1, 2] * 4)
            clf.fit(X_syn, y_syn)
            with open(xgb_path, "wb") as f:
                pickle.dump({"model": clf, "is_fitted": True}, f)

            full_paths = ModelPathsConfig(
                densenet_checkpoint=self.paths.densenet_checkpoint,
                dae_checkpoint=self.paths.dae_checkpoint,
                mahalanobis_checkpoint=maha_path,
                isolation_forest_checkpoint=if_path,
                xgboost_checkpoint=xgb_path,
                dataset_root=None,
            )
            full_bundle = load_model_bundle(full_paths)
            self.assertTrue(full_bundle.can_run_full_ooda)

            mri = validate_and_preprocess_bytes(_make_synthetic_mri_bytes("PNG"), "full.png")
            res = run_ooda_pipeline(full_bundle, mri.x_pixel, "Full contract test")
            self.assertFalse(res.pipeline_halted)
            self.assertTrue(res.observe.all_executed)
            self.assertEqual(res.observe.spatial_forest.grid_scores.shape, (7, 7))
            self.assertTrue(res.orient.executed)
            self.assertTrue(res.decide.executed)
            self.assertIn(res.decide.predicted_action, [0, 1, 2])
            self.assertTrue(res.act.executed)


if __name__ == "__main__":
    unittest.main()
