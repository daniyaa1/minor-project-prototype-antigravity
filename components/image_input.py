"""Section A: MRI Image Upload, Validation, and Preprocessing Preview."""

from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from config.settings import CLASS_DISPLAY_NAMES, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from services.preprocessing import (
    ImageValidationError,
    PreprocessedMRI,
    validate_and_preprocess_bytes,
)


def _discover_local_test_samples(dataset_root: Optional[Path]) -> Dict[str, List[Path]]:
    """Lists up to 5 local holdout test images per class when dataset is available."""
    samples: Dict[str, List[Path]] = {}
    if dataset_root is None:
        return samples
    test_dir = dataset_root / "test"
    if not test_dir.is_dir():
        return samples

    for cls_name in CLASS_NAMES:
        cls_dir = test_dir / cls_name
        if not cls_dir.is_dir():
            continue
        files = sorted(
            [
                p
                for p in cls_dir.iterdir()
                if p.is_file()
                and not p.name.startswith(".")
                and p.suffix.lower() in (".png", ".jpg", ".jpeg")
            ]
        )
        if files:
            samples[cls_name] = files[:8]
    return samples


def render_image_input(dataset_root: Optional[Path]) -> Optional[PreprocessedMRI]:
    """Renders MRI upload control, optional local test-set picker, validation, and preview."""
    st.markdown('<div class="section-heading">A. Image Input & Preprocessing</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload a brain MRI scan (PNG, JPG, or JPEG)",
        type=["png", "jpg", "jpeg"],
        help="Uploaded images are validated and processed strictly in memory on localhost.",
    )

    raw_bytes: Optional[bytes] = None
    filename: Optional[str] = None
    sample_true_class: Optional[str] = None

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        filename = uploaded.name
    elif dataset_root is not None and (dataset_root / "test").is_dir():
        local_samples = _discover_local_test_samples(dataset_root)
        if local_samples:
            with st.expander("Or select a holdout test MRI from the local dataset (optional)", expanded=False):
                cls_choice = st.selectbox(
                    "Holdout Test Class",
                    options=list(local_samples.keys()),
                    format_func=lambda c: CLASS_DISPLAY_NAMES.get(c, c),
                )
                file_choices = local_samples[cls_choice]
                chosen_path = st.selectbox(
                    "Sample Scan",
                    options=file_choices,
                    format_func=lambda p: p.name,
                )
                if st.button("Load Selected Local Test Scan", key="load_local_sample_btn"):
                    st.session_state["local_sample_path"] = str(chosen_path)
                    st.session_state["local_sample_class"] = cls_choice

            saved_path = st.session_state.get("local_sample_path")
            if saved_path and Path(saved_path).is_file():
                p = Path(saved_path)
                raw_bytes = p.read_bytes()
                filename = p.name
                sample_true_class = st.session_state.get("local_sample_class")

    if raw_bytes is None or filename is None:
        st.info("Upload a brain MRI image above (or load a local test scan if available) to begin.")
        return None

    try:
        mri = validate_and_preprocess_bytes(raw_bytes, filename)
    except ImageValidationError as exc:
        st.error(f"Invalid MRI upload: {exc}")
        return None

    if sample_true_class is not None:
        st.session_state["known_true_class"] = sample_true_class
    elif uploaded is not None:
        st.session_state.pop("known_true_class", None)

    col_prev, col_proc, col_meta = st.columns([1.2, 1.2, 1.4])
    with col_prev:
        st.image(mri.preview_pil, caption=f"Uploaded Preview ({mri.filename})", use_container_width=True)
    with col_proc:
        st.image(
            mri.resized_pil,
            caption=f"Preprocessed ({IMG_SIZE}x{IMG_SIZE} RGB, [0, 1])",
            use_container_width=True,
        )
    with col_meta:
        st.markdown("**Preprocessing Verification**")
        st.markdown(
            f"- **Filename:** `{mri.filename}`\n"
            f"- **Original Size / Mode:** `{mri.original_size[0]}x{mri.original_size[1]}` (`{mri.original_mode}`)\n"
            f"- **Model Input Size:** `{IMG_SIZE}x{IMG_SIZE}x3`\n"
            f"- **Pixel Tensor Range:** `[{float(mri.x_pixel.min()):.3f}, {float(mri.x_pixel.max()):.3f}]`\n"
            f"- **ImageNet Mean:** `{IMAGENET_MEAN}`\n"
            f"- **ImageNet Std:** `{IMAGENET_STD}`"
        )
        if sample_true_class:
            st.caption(
                f"Dataset folder label: **{CLASS_DISPLAY_NAMES.get(sample_true_class, sample_true_class)}**"
            )

    return mri
