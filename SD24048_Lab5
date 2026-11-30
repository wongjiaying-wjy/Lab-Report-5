import time

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

# -----------------------------
# 1. Page config
# -----------------------------
st.set_page_config(
    page_title="ResNet18 Image Classifier (CPU)",
    page_icon="🧠",
    layout="centered",
)

st.title(":blue[ResNet18 Image Classifier] Web App")
st.caption("MOK KER QIN SD24032  \nBSD3513 INTRODUCTION TO ARTIFICIAL INTELLIGENCE - LAB REPORT 5")
st.write(
    "Pre-trained **ResNet-18 (ImageNet-1K)** with **PyTorch + Streamlit**, "
    "running on :green[**CPU only**]."
)
st.divider()

# -----------------------------
# 2. CPU settings
# -----------------------------
device = torch.device("cpu")  # force CPU, no GPU required
torch.set_num_threads(max(1, torch.get_num_threads()))  # use available CPU threads


# -----------------------------
# 3. Load model (cached)
# -----------------------------
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()  # evaluation mode: disables dropout / batch-norm updates
    return model, weights


with st.spinner("Loading ResNet-18 weights..."):
    model, weights = load_model()

# -----------------------------
# 4. Preprocessing and labels
# -----------------------------
# Recommended transforms for ResNet18 weights:
# resize 256 -> center crop 224 -> tensor [0,1] -> ImageNet mean/std normalisation
preprocess = weights.transforms()
labels = weights.meta["categories"]  # 1,000 ImageNet class names

# -----------------------------
# 5. Sidebar: model info
# -----------------------------
with st.sidebar:
    st.header("Model info")
    n_params = sum(p.numel() for p in model.parameters())
    st.metric("Architecture", "ResNet-18")
    st.metric("Parameters", f"{n_params / 1e6:.1f} M")
    st.metric("Output classes", len(labels))
    st.metric("Device", str(device).upper())
    st.caption("Input: 3 x 224 x 224 RGB tensor")

# -----------------------------
# 6. Image input (upload or webcam)
# -----------------------------
image = None
image_source = st.radio(
    "Choose an image source",
    ["Upload an image", "Take a webcam photo"],
    horizontal=True,
)

if image_source == "Upload an image":
    uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Input image", width="stretch")
else:
    col1, col2 = st.columns(2)
    with col1:
        uploaded_file = st.camera_input("Take a photo")
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        with col2:
            st.image(image, caption="Captured image", width="stretch")

# -----------------------------
# 7. Prediction
# -----------------------------
if image is not None:
    start = time.perf_counter()

    # Image -> preprocessed tensor -> add batch dimension
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # [1, 3, 224, 224]

    # Inference without gradient computation
    with torch.no_grad():
        logits = model(input_batch)
        probabilities = F.softmax(logits[0], dim=0)

    elapsed_ms = (time.perf_counter() - start) * 1000

    # Top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.success(
        f"Top prediction: **{labels[top5_catid[0]]}** "
        f"({top5_prob[0].item():.2%} confidence)"
    )
    st.caption(f"Preprocessing + inference time on CPU: {elapsed_ms:.0f} ms")

    df = pd.DataFrame(
        {
            "Rank": list(range(1, 6)),
            "Class": [labels[i] for i in top5_catid],
            "Probability": [float(p) for p in top5_prob],
        }
    )
    df["Label"] = df["Rank"].astype(str) + ". " + df["Class"]

    st.subheader(":orange[🔍 Top-5 Predictions]")
    st.dataframe(
        df[["Rank", "Class", "Probability"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Probability": st.column_config.ProgressColumn(
                "Probability", min_value=0.0, max_value=1.0, format="%.4f"
            )
        },
    )

    # -----------------------------
    # 8. Bar chart of probabilities
    # -----------------------------
    st.subheader(":blue[📊 Prediction Probabilities]")
    st.bar_chart(df, x="Label", y="Probability", color="#4C8BF5", sort=False)

    # -----------------------------
    # 9. Process path (for the discussion)
    # -----------------------------
    with st.expander("How the prediction was made (process path)"):
        st.markdown(
            """
1. **Input**: the image is converted to RGB (H x W x 3 pixel intensities, 0-255).
2. **Preprocessing**: resize to 256, centre-crop 224 x 224, scale to [0, 1], then
   normalise with the ImageNet mean and standard deviation.
3. **Tensor**: reshaped to `[1, 3, 224, 224]` (batch, channels, height, width).
4. **Forward pass** (`torch.no_grad()`): convolution layers extract edges, then textures,
   then object parts; residual (skip) connections help deeper layers learn.
5. **Logits**: the final fully connected layer outputs 1,000 raw scores.
6. **Softmax**: scores become probabilities that sum to 1.
7. **Top-5**: the five highest probabilities are shown as the result.
"""
        )
        st.write("Preprocessed tensor shape:", tuple(input_batch.shape))
        st.write(
            "Probability mass covered by top-5:",
            f"{float(top5_prob.sum()):.2%}",
        )
else:
    st.info("👆 Please upload an image or take a photo to start.")
