import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt

# 1. Define the Classic LeNet-5 Architecture in PyTorch
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # Convolutional layers expect: [Batch, Channels, Height, Width]
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)  # Maintains 28x28
        self.relu1 = nn.ReLU()
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)      # Downsamples to 14x14
        
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)           # Shrinks to 10x10
        self.relu2 = nn.ReLU()
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)      # Downsamples to 5x5
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 10) # 10 Outputs representing Digits 0-9

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.relu4(self.fc2(x))
        x = self.fc3(x)
        return x

# 2. Instantiate and generate dummy background weights
@st.cache_resource
def load_deep_model():
    model = LeNet5()
    model.eval() # Put model in evaluation mode for inference stability
    
    # Create background data required by DeepExplainer to establish an inference baseline
    # SHAP compares active image inputs against this baseline cluster
    background_data = torch.zeros(20, 1, 28, 28)
    
    # Mocking some basic patterns into background data so explainer gradient calculations don't zero out
    for i in range(20):
        background_data[i, 0, 10:18, 10:18] = np.random.uniform(0.1, 0.5)
        
    return model, background_data

model, background_data = load_deep_model()

# 3. Streamlit Page Configuration
st.set_page_config(page_title="Deep Learning XAI Dashboard", layout="wide")
st.title("🧠 Deep Learning XAI: LeNet-5 Image Classifier")
st.markdown("### Interactive Convolutional Neural Network (CNN) Visualizer using SHAP DeepExplainer")

# 4. Interactive Simulation Matrix Setup
st.sidebar.header("🖌️ Synthesize Handwritten Input")
st.sidebar.write("Simulate drawing a custom digit by adding pixel blocks below:")

# Setup an interactive 4x4 matrix grid control in the sidebar for users to simulate writing a digit
grid_inputs = {}
for r in range(4):
    cols = st.sidebar.columns(4)
    for c in range(4):
        with cols[c]:
            # Each checkbox simulates local digital ink intensity
            grid_inputs[(r, c)] = st.checkbox(f"P {r},{c}", value=(r == c or r == 3-c))

# 5. Project the basic grid into a full 28x28 image canvas tensor
canvas = np.zeros((28, 28), dtype=np.float32)
for r in range(4):
    for c in range(4):
        if grid_inputs[(r, c)]:
            # Map the 4x4 coordinate boxes directly into blocks on the 28x28 resolution target
            r_start, r_end = 6 + (r * 4), 10 + (r * 4)
            c_start, c_end = 6 + (c * 4), 10 + (c * 4)
            canvas[r_start:r_end, c_start:c_end] = 1.0 # Max pixel intensity

# Format canvas for PyTorch consumption: shape [Batch=1, Channels=1, Height=28, Width=28]
input_tensor = torch.tensor(canvas).unsqueeze(0).unsqueeze(0)

# 6. Execute Model Inference Evaluations
with torch.no_grad():
    raw_logits = model(input_tensor)
    probabilities = torch.nn.functional.softmax(raw_logits, dim=1).numpy()[0]

predicted_digit = int(np.argmax(probabilities))
confidence_score = probabilities[predicted_digit]

# 7. Render Interactive Display UI Sections
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("🖼️ Live Input Matrix Image")
    fig_img, ax_img = plt.subplots(figsize=(4, 4))
    ax_img.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax_img.axis("off")
    st.pyplot(fig_img)
    
    st.metric(label="CNN Predicted Classification Target", value=f"Digit {predicted_digit}")
    st.metric(label="Prediction Confidence Score", value=f"{confidence_score:.2%}")

with col2:
    st.subheader("📊 Output Distribution Across Classes")
    # Show confidence allocation across all numeric nodes (0 to 9)
    chart_data = {"Digit": [str(i) for i in range(10)], "Probability": probabilities}
    st.bar_chart(data=chart_data, x="Digit", y="Probability")

# 8. Compute Deep Learning Heatmap Explanations via DeepExplainer
st.markdown("---")
st.subheader("🔍 Convolutional Saliency Heatmap (SHAP DeepExplainer)")
st.write(
    "The analysis below utilizes `DeepExplainer` to reverse-engineer the neural network's forward activations. "
    "**Red pixels** indicate layout elements that strongly caused the model to choose this classification, "
    "while **blue pixels** show regions that discouraged that choice."
)

# Initialize DeepExplainer engine targeting the initialized architecture model
explainer = shap.DeepExplainer(model, background_data)

# Compute values across target input tensor dimensions
# Outputs list matching label size length; we choose the slice corresponding to the model prediction
shap_values = explainer.shap_values(input_tensor)
# --- FIXED: Robust handling of SHAP version shape variances ---
if isinstance(shap_values, list):
    # Older SHAP version behavior: List of length 10, each element shape: (1, 1, 28, 28)
    shap_numpy = shap_values[predicted_digit][0, 0]
else:
    # Modern SHAP version behavior: Single array of shape (1, 1, 28, 28, 10) or (1, 28, 28, 1, 10)
    # We inspect dimensions dynamically to pull out the 28x28 matrix for our target class
    if shap_values.ndim == 5:
        # Expected shape pattern: (batch, channel, height, width, classes)
        shap_numpy = shap_values[0, 0, :, :, predicted_digit]
    else:
        # Fallback slice if dimensions vary by local setup configuration
        # This might need adjustment based on exact SHAP output for specific versions/models
        shap_numpy = shap_values[0, :, :, 0] # Assuming (batch, height, width, channel) and we want first channel
# --------------------------------------------------------------
# Render side-by-side comparative layout block
fig_xai, (ax_orig, ax_heat) = plt.subplots(1, 2, figsize=(10, 4))

# Plot structural item outline canvas
ax_orig.imshow(canvas, cmap="gray")
ax_orig.set_title("Input Image")
ax_orig.axis("off")

# Overlap structural SHAP importance map distribution using a diverging color space layout
max_val = np.max(np.abs(shap_numpy)) + 1e-8
im = ax_heat.imshow(shap_numpy, cmap="coolwarm", vmin=-max_val, vmax=max_val)
ax_heat.set_title(f"Pixel Importance Mapping (For Digit {predicted_digit})")
ax_heat.axis("off")
fig_xai.colorbar(im, ax=ax_heat, label="SHAP Attribution Vector Impact")

st.pyplot(fig_xai)
