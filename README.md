
# 🔍 AI Image Recognition System: ResNet18

**BSD3513 Introduction to Artificial Intelligence · Lab Report 5**

**SD24048 WONG JIA YING**

🌐 **Live Application:** https://wongjiaying-wjy-lab-report-5-sd24048-lab5-rshvmh.streamlit.app/

💻 **Source Code:** https://github.com/wongjiaying-wjy/Lab-Report-5

---

## 📌 About

This project is an interactive computer vision web application developed using Streamlit and PyTorch to perform image classification using a pretrained ResNet18 model.

The application allows users to upload an image or capture a photo using a webcam. The model processes the image and displays the five most likely predicted classes along with their probabilities.

The application runs entirely on the CPU without requiring a GPU or additional model training.

![Application Interface](images/interface.png)

## 🧠 Model Information

| Parameter | Description |
|---|---|
| Model Architecture | ResNet18 |
| Pretrained Dataset | ImageNet-1K |
| Model Type | Convolutional Neural Network (CNN) |
| Parameters | Approximately 11.69 million |
| Input Size | 224 × 224 pixels |
| Colour Channels | RGB (3 channels) |
| Output Classes | 1,000 |
| Processing Device | CPU |
| Output | Top-5 Predictions |

ResNet18 is a deep convolutional neural network that uses residual connections (skip connections) to improve information flow and address the vanishing gradient problem.

The model uses pretrained weights from ImageNet to recognise visual patterns such as edges, colours, textures, shapes and object structures.

---

## ⚙️ Application Features

### 1. Model Information

The sidebar displays the main information about the pretrained model:

- **Architecture:** ResNet18.
- **Parameters:** Total number of model parameters.
- **Output Classes:** 1,000 ImageNet categories.
- **Device:** CPU-based processing.
- **Input Size:** 3 × 224 × 224 RGB tensor.

### 2. Image Input

The application provides two image input methods:

| Input Method | Description | Screenshot |
|---|---|---|
| Upload Image | Upload an image in JPG, JPEG or PNG format. | <img src="images/upload_image.png" width="400"> |
| Use Webcam | Capture an image directly using a webcam. | <img src="images/webcam.png" width="400"> |

The selected image is converted into RGB format and displayed together with its original image dimensions.

### 3. Classification Results

The application automatically performs image classification after an image is uploaded or captured.

The results display three main outputs:

- **Predicted Class:** The class with the highest predicted probability.
- **Prediction Confidence:** The probability of the highest predicted class, expressed as a percentage.
- **Processing Time:** The time required for image preprocessing and model inference on the CPU, measured in milliseconds.

![Classification Results](images/classification.png)

### 4. Top-5 Predictions

The five classes with the highest probabilities are displayed in a table.

| Column | Description |
|---|---|
| Rank | Ranking of the predicted class from 1 to 5 |
| Class | Predicted ImageNet category |
| Probability | Softmax probability ranging from 0 to 1 |

Progress bars are included in the probability column to provide a clearer visual comparison between the predicted classes.

![Top-5 Predictions](images/predictions.png)

### 5. Prediction Probability Visualisation

A bar chart displays the probabilities of the five most likely predicted classes.

The horizontal axis represents the predicted classes, while the vertical axis represents their probabilities.

A taller bar indicates a higher predicted probability for the corresponding class.

![Prediction Probabilities](images/prediction_probabilities.png)

### 6. Image Classification Process

The application includes an expandable section that explains the image classification process, from image input to the final prediction.

It also displays the preprocessed tensor shape and the total probability covered by the top-5 predictions.

![Image Classification Process](images/process.png)

---

## 📊 Interpretation

The pretrained ResNet18 model recognises images by extracting meaningful visual features from numerical pixel data.

- **High Prediction Confidence:** Indicates that the model assigns a high probability to a particular image category.
- **Low Prediction Confidence:** Indicates that the model assigns a lower probability to its predicted category.
- **Similar Prediction Probabilities:** May indicate that the image contains visual features shared by several categories.
- **Processing Time:** Indicates the time required to preprocess and classify the image using the CPU.

The classification results depend on image quality, lighting conditions, object appearance, background complexity and the available ImageNet categories.

Since ResNet18 performs image classification rather than object detection, it predicts categories for the entire image without identifying individual object locations.

A high prediction confidence does not necessarily guarantee that the classification is correct.

---

## 🚀 How to Run

1. Clone or download this repository.

2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:

   ```bash
   streamlit run SD24048_Lab5.py
   ```

4. Open the Streamlit application in your browser.

5. Upload an image or capture a photo using the webcam.

6. Observe the predicted class, prediction confidence, processing time, top-5 predictions and probability bar chart.

---

## 🧠 How the Image Classification Model Works

1. Upload an image or capture a photo using the webcam.
2. Convert the image into RGB numerical pixel data.
3. Resize the shorter edge to 256 pixels and centre-crop the image to 224 × 224 pixels.
4. Convert the image into a tensor and normalise it using the ImageNet mean and standard deviation.
5. Add a batch dimension to obtain a tensor shape of `[1, 3, 224, 224]`.
6. Perform feature extraction and model inference using pretrained ResNet18 on the CPU.
7. Generate 1,000 raw class scores (logits).
8. Apply the softmax function to convert the class scores into probabilities.
9. Select the five classes with the highest probabilities.
10. Display the classification results using a prediction table and bar chart.

The application uses `torch.no_grad()` during inference to disable gradient computation and reduce unnecessary memory usage.

The pretrained model operates in evaluation mode using `model.eval()` without updating its parameters.

---

## 📁 Repository Structure

```text
Lab-Report-5/
│
├── SD24048_Lab5.py
├── requirements.txt
├── README.md
│
└── images/
    ├── classification.png
    ├── interface.png
    ├── prediction_probabilities.png
    ├── predictions.png
    ├── process.png
    ├── upload_image.png
    └── webcam.png
```

## 🛠️ Built With

- **Python** – Programming language
- **Streamlit** – Interactive web application and result visualisation
- **PyTorch** – Deep learning and model inference
- **Torchvision** – Pretrained ResNet18 model and image preprocessing
- **Pillow (PIL)** – Image loading and RGB conversion
- **Pandas** – Prediction table and data organisation

## ⏱️ Complexity Note

The pretrained ResNet18 model contains approximately 11.69 million parameters and processes an input tensor of size `[1, 3, 224, 224]` to generate probabilities for 1,000 ImageNet classes.

The application performs inference without additional model training or gradient computation, making it suitable for CPU-based image classification.

The model is cached using `@st.cache_resource` to avoid repeatedly loading the pretrained weights.

The computational cost mainly depends on the model architecture, image preprocessing and CPU performance. The application displays the preprocessing and inference time in milliseconds.

---
