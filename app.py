"""Streamlit prototype for CM4126 Knee Osteoarthritis (KOA) KL grading and Grad-CAM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.data_utils import KL_GRADE_LABELS
from src.datasets import IMAGENET_MEAN, IMAGENET_STD
from src.models import build_model_by_name
from src.preprocessing import KOAPreprocessingTransform
from src.visualisation import GradCAM, overlay_gradcam_on_image


def _infer_architecture(checkpoint_payload: dict[str, Any], filename: str) -> str:
    """Infer architecture identifier from checkpoint metadata, state_dict keys, or name."""
    if isinstance(checkpoint_payload, dict) and "arch" in checkpoint_payload:
        return str(checkpoint_payload["arch"])

    state_dict = checkpoint_payload.get("model_state_dict", checkpoint_payload)
    keys = list(state_dict.keys())
    if any(k.startswith("layer4.") for k in keys):
        return "resnet50"
    if any(k.startswith("features.0.0.") or k.startswith("features.8.") for k in keys):
        return "efficientnet_b0"
    if any(k.startswith("features.0.block.") for k in keys):
        return "baseline_cnn"

    lower_name = filename.lower()
    if "resnet" in lower_name:
        return "resnet50"
    if "efficientnet" in lower_name:
        return "efficientnet_b0"
    return "baseline_cnn"


@st.cache_resource
def load_trained_model(
    checkpoint_path: str,
    override_arch: str | None = None,
) -> tuple[torch.nn.Module, str, dict[str, Any]]:
    """Load a saved PyTorch checkpoint into the matching KOA model architecture."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    arch = override_arch or _infer_architecture(payload, Path(checkpoint_path).name)

    model = build_model_by_name(arch=arch, num_classes=5, pretrained=False)
    state_dict = payload.get("model_state_dict", payload)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, arch, payload if isinstance(payload, dict) else {}


def list_available_checkpoints(ckpt_dir: Path = Path("checkpoints")) -> list[Path]:
    """Return sorted checkpoint paths, prioritising improved models over baseline."""
    if not ckpt_dir.exists():
        return []
    files = sorted(ckpt_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    preferred = [p for p in files if "best" in p.name.lower() or "improved" in p.name.lower()]
    others = [p for p in files if p not in preferred]
    return preferred + others


def main() -> None:
    st.set_page_config(
        page_title="CM4126 KOA KL Grading Prototype",
        layout="wide",
    )

    st.title("CM4126 — Knee Osteoarthritis (KOA) KL Grading & Grad-CAM Prototype")
    st.warning(
        "**Research & Methods Prototype Only:** This tool is developed strictly for academic "
        "evaluation on the public OAI benchmark and has **not** been validated for clinical diagnosis."
    )

    checkpoints = list_available_checkpoints()
    with st.sidebar:
        st.header("Model & Preprocessing Settings")
        if checkpoints:
            ckpt_labels = [str(p) for p in checkpoints]
            selected_ckpt = st.selectbox("Saved Checkpoint", ckpt_labels, index=0)
        else:
            selected_ckpt = st.text_input(
                "Checkpoint Path (.pth)",
                value="checkpoints/improved_best_seed42.pth",
            )

        arch_choice = st.selectbox(
            "Architecture",
            options=["Auto-detect", "efficientnet_b0", "resnet50", "baseline_cnn"],
            index=0,
        )

        st.subheader("Domain Preprocessing")
        use_crop = st.checkbox("Anatomical Joint-Region Crop", value=True)
        use_clahe = st.checkbox("CLAHE Luminance Enhancement", value=True)
        top_margin = st.slider("Top / Bottom Crop Margin", 0.0, 0.25, 0.15, 0.01)
        side_margin = st.slider("Left / Right Crop Margin", 0.0, 0.20, 0.08, 0.01)
        clip_limit = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0, 0.25)

        st.subheader("Grad-CAM Visualisation")
        cam_target_mode = st.selectbox(
            "Target Class to Explain",
            options=["Predicted Class"] + [KL_GRADE_LABELS[i] for i in range(5)],
            index=0,
        )
        cam_alpha = st.slider("Heatmap Overlay Alpha", 0.10, 0.80, 0.42, 0.02)

    uploaded_file = st.file_uploader(
        "Upload a knee X-ray radiograph (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
    )

    sample_path_options: list[Path] = []
    test_dir = Path("data/test")
    if test_dir.exists():
        for g in range(5):
            g_dir = test_dir / str(g)
            if g_dir.is_dir():
                sample_path_options.extend(sorted(g_dir.glob("*.png"))[:2])

    selected_sample: Path | None = None
    if uploaded_file is None and sample_path_options:
        sample_labels = [f"KL {p.parent.name} — {p.name}" for p in sample_path_options]
        picked_label = st.selectbox(
            "Or select a held-out OAI test sample to inspect:",
            sample_labels,
            index=min(2, len(sample_labels) - 1),
        )
        selected_sample = sample_path_options[sample_labels.index(picked_label)]

    if uploaded_file is None and selected_sample is None:
        st.info("Upload a knee radiograph above or place test images inside `data/test/`.")
        return

    if not Path(selected_ckpt).is_file():
        st.error(
            f"Checkpoint not found at `{selected_ckpt}`. Run Sections 3–4 of "
            "`KOA_Grading_CM4126.ipynb` first to train and save a model checkpoint."
        )
        return

    override = None if arch_choice == "Auto-detect" else arch_choice
    model, resolved_arch, ckpt_meta = load_trained_model(selected_ckpt, override_arch=override)

    source_name = uploaded_file.name if uploaded_file is not None else selected_sample.name
    with Image.open(uploaded_file if uploaded_file is not None else selected_sample) as img:
        orig_pil = img.convert("RGB")

    preprocessor = KOAPreprocessingTransform(
        apply_crop=use_crop,
        apply_clahe=use_clahe,
        top_margin=top_margin,
        bottom_margin=top_margin,
        left_margin=side_margin,
        right_margin=side_margin,
        clip_limit=clip_limit,
        target_size=(224, 224),
    )
    preprocessed_pil = preprocessor(orig_pil)
    preprocessed_np = np.asarray(preprocessed_pil, dtype=np.uint8)

    tensor_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    input_tensor = tensor_transform(preprocessed_pil).unsqueeze(0)

    target_idx: int | None = None
    if cam_target_mode != "Predicted Class":
        target_idx = int(cam_target_mode.split()[1])

    with GradCAM(model) as cam:
        heatmap, pred_class, probs = cam.generate(input_tensor, target_class=target_idx)

    overlay_np = overlay_gradcam_on_image(preprocessed_np, heatmap, alpha=cam_alpha)

    val_qwk_str = (
        f" | Val QWK: {ckpt_meta['val_qwk']:.4f}" if "val_qwk" in ckpt_meta else ""
    )
    st.caption(
        f"Loaded `{Path(selected_ckpt).name}` (architecture: `{resolved_arch}`{val_qwk_str}) "
        f"| Input: `{source_name}`"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Original Radiograph")
        st.image(orig_pil, use_container_width=True)
    with col2:
        st.subheader("Preprocessed (Crop + CLAHE)")
        st.image(preprocessed_np, use_container_width=True)
    with col3:
        explain_label = KL_GRADE_LABELS[pred_class if target_idx is None else target_idx]
        st.subheader(f"Grad-CAM ({explain_label})")
        st.image(overlay_np, use_container_width=True)

    st.divider()
    mcol1, mcol2 = st.columns([1, 2])
    with mcol1:
        st.metric(
            label="Predicted KL Severity",
            value=KL_GRADE_LABELS[pred_class],
            delta=f"Confidence: {probs[pred_class] * 100:.1f}%",
        )
    with mcol2:
        prob_df = pd.DataFrame(
            {
                "KL Grade": [KL_GRADE_LABELS[i] for i in range(5)],
                "Probability": probs,
            }
        ).set_index("KL Grade")
        st.bar_chart(prob_df)


if __name__ == "__main__":
    main()
