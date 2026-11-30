import time
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

# -----------------------------
# 1. Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Image Recognition System",
    page_icon="🔍",
    layout="centered"
)

st.title(":blue[AI Image Recognition System]")
st.caption("WONG JIA YING SD24048  \nBSD3513 INTRODUCTION TO ARTIFICIAL INTELLIGENCE - LAB REPORT 5")
st.write("Image classification using **pretrained ResNet18**, PyTorch and Streamlit on :green[**CPU only**].")
st.divider()

# -----------------------------
# 2. CPU Configuration
# -----------------------------
device = torch.device("cpu")

# -----------------------------
# 3. Load Pretrained Model
# -----------------------------
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model, weights

with st.spinner("Loading ResNet18 model..."):
    model, weights = load_model()

# -----------------------------
# 4. Preprocessing and Labels
# -----------------------------
preprocess = weights.transforms()
labels = weights.meta["categories"]

# -----------------------------
# 5. Sidebar: Model Information
# -----------------------------
with st.sidebar:
    st.header("Model Information")
    n_params = sum(p.numel() for p in model.parameters())

    st.metric("Architecture", "ResNet18")
    st.metric("Parameters", f"{n_params / 1e6:.2f} M")
    st.metric("Output Classes", len(labels))
    st.metric("Device", "CPU")
    st.caption("Input size: 3 × 224 × 224 RGB tensor")

# -----------------------------
# 6. Image Input
# -----------------------------
image_source = st.radio(
    "Select an image source",
    ["Upload Image", "Use Webcam"],
    horizontal=True
)

if image_source == "Upload Image":
    image_file = st.file_uploader(
        "Upload a JPG or PNG image",
        type=["jpg", "jpeg", "png"]
    )
else:
    image_file = st.camera_input("Capture an image")

# -----------------------------
# 7. Image Classification
# -----------------------------
if image_file is not None:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="Selected Image", width="stretch")
    st.caption(f"Image dimensions: {image.width} × {image.height} pixels")

    start = time.perf_counter()

    # Preprocessing and tensor conversion
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)

    # Inference without gradient computation
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = F.softmax(outputs[0], dim=0)

    elapsed_ms = (time.perf_counter() - start) * 1000

    # Extract top-5 predictions
    top_probs, top_indices = torch.topk(probabilities, 5)

    st.subheader("🎯 Classification Results")
    st.success(f"Predicted Class: **{labels[top_indices[0].item()].title()}**")

    col1, col2 = st.columns(2)
    col1.metric("Prediction Confidence", f"{top_probs[0].item():.2%}")
    col2.metric("Processing Time", f"{elapsed_ms:.0f} ms")

    # Prediction table
    df = pd.DataFrame({
        "Rank": range(1, 6),
        "Class": [labels[i.item()] for i in top_indices],
        "Probability": [p.item() for p in top_probs]
    })

    df["Label"] = df["Rank"].astype(str) + ". " + df["Class"]

    st.subheader(":orange[🔍 Top-5 Predictions]")
    st.dataframe(
        df[["Rank", "Class", "Probability"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Probability": st.column_config.ProgressColumn(
                "Probability",
                min_value=0.0,
                max_value=1.0,
                format="%.4f"
            )
        }
    )

    # -----------------------------
    # 8. Probability Bar Chart
    # -----------------------------
    st.subheader(":blue[📊 Prediction Probabilities]")
    st.bar_chart(
        df, x="Label", y="Probability",
        color="#0D9488", sort=False
    )

    # -----------------------------
    # 9. Classification Process Path
    # -----------------------------
    with st.expander("Image Classification Process"):
        st.markdown("""
1. **Image Input:** Convert the image into RGB pixel data.
2. **Preprocessing:** Resize to 256, centre-crop to 224 × 224, convert to tensor and normalise.
3. **Tensor Conversion:** Add a batch dimension to form a [1, 3, 224, 224] tensor.
4. **Feature Extraction:** ResNet18 extracts edges, textures, shapes and complex visual features.
5. **Model Inference:** The model produces 1,000 raw class scores on the CPU.
6. **Softmax:** Convert class scores into probabilities.
7. **Top-5 Predictions:** Display the five classes with the highest probabilities.
""")

        st.write("Tensor shape:", tuple(input_batch.shape))
        st.write("Total top-5 probability:", f"{top_probs.sum().item():.2%}")

else:
    st.info("👆 Upload an image or capture a photo to begin.")

