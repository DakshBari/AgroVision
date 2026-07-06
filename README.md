# 🌿 AgroVision: Custom Crop Disease Detection & Grad-CAM Explainable AI System

### **High-Accuracy PyTorch Deep Learning Model with Visual Heatmap Explainability for Plant Pathology Diagnostics**

**Author:** Daksh Goyal  
**Framework:** PyTorch & Torchvision  
**Architecture:** Custom MobileNetV2 Classifier  
**Interface:** Gradio Web Application  

---

## 🚀 Overview

**AgroVision** is an end-to-end, custom-built computer vision system designed to diagnose 38 distinct plant leaf diseases in real-time. Built entirely in PyTorch, the project combines deep convolutional feature extraction with **Grad-CAM (Gradient-weighted Class Activation Mapping)** to provide visual explainability for every diagnostic prediction.

The system processes raw leaf imagery, performs fine-tuned MobileNetV2 neural classification, generates high-resolution heatmaps pinpointing infected leaf regions using PyTorch gradient hooks, and delivers targeted organic treatment guidelines through an interactive Gradio web platform.

---

## 🏗 System & Neural Network Architecture

```
                                  [ Input Crop Leaf Image (224 × 224 × 3 RGB) ]
                                                        │
                                                        ▼
                                    [ PyTorch Image Normalization Transform ]
                                        (Mean: [0.485, 0.456, 0.406])
                                        (Std:  [0.229, 0.224, 0.225])
                                                        │
                                                        ▼
                        ┌───────────────────────────────────────────────────────────────┐
                        │              MobileNetV2 Feature Extractor                    │
                        │        (Depthwise Separable Convolutions & Inverted Residuals)│
                        └───────────────────────────────┬───────────────────────────────┘
                                                        │
                         ┌──────────────────────────────┴──────────────────────────────┐
                         │                                                             │
                         ▼                                                             ▼
         [ Target Layer: model.features[18][0] ]                      [ Global Average Pooling ]
         │ (PyTorch Forward & Backward Hooks) │                                        │
                         │                                                             ▼
                         │                                                [ Dropout (p = 0.2) Head ]
                         │                                                             │
                         │                                                             ▼
                         │                                                [ Linear Layer (1280 → 38) ]
                         │                                                             │
                         │                                                             ▼
                         │                                                 [ Softmax Probability ]
                         │                                                    (38 Class Logits)
                         │                                                             │
                         ▼                                                             ▼
         [ Grad-CAM Activation Maps (Aᵏ) ]                              [ Top Predicted Pathology ]
                         │                                              (Class Label & Confidence %)
                         ▼                                                             │
         [ Gradient Weights (αₖᶜ) via Backprop ]                                      │
                         │                                                             │
                         ▼                                                             ▼
         [ OpenCV JET Colormap Heatmap ]                                [ Organic Treatment Engine ]
                         │                                                (Condition-Specific)
                         └──────────────────────────────┬──────────────────────────────┘
                                                        │
                                                        ▼
                                   [ Weighted Overlay (0.6 / 0.4 Opacity Split) ]
                                                        │
                                                        ▼
                                  [ Interactive Gradio UI & Diagnostic Report ]
                                     (Class Label | Heatmap | Treatment Guidelines)
```

---

## 🧠 Model Training & Fine-Tuning Setup

The neural network was fine-tuned on the **PlantVillage dataset** (~87,000 augmented images across 38 crop pathology classes). 

### 1. Data Augmentation & Preprocessing Pipeline
To maximize model generalization and prevent overfitting on field imagery, the following PyTorch transformations were applied during training:

```python
import torchvision.transforms as transforms

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

### 2. Network Architecture & Custom Head
The pre-trained MobileNetV2 backbone parameters were frozen during initial feature extraction, and a custom classification head with dropout regularization was appended:

```python
import torch.nn as nn
import torchvision.models as models

def build_custom_mobilenet():
    model = models.mobilenet_v2(weights=models.MobileNetV2_Weights.DEFAULT)
    
    # Freeze feature extraction layers
    for param in model.features.parameters():
        param.requires_grad = False
        
    # Replace classifier head for 38 plant disease classes
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(model.classifier[1].in_features, 38)
    )
    return model
```

### 3. Hyperparameters & Evaluation Metrics
* **Total Dataset Size:** 87,867 images (80% Train, 20% Validation)
* **Training Epochs:** 10 Epochs
* **Batch Size:** 64
* **Optimizer:** Adam ($\alpha = 0.001$, Weight Decay $\lambda = 10^{-4}$)
* **Loss Function:** Categorical Cross-Entropy Loss
* **Validation Accuracy:** **95.2%**
* **Validation Loss:** **0.142**
* **F1-Score:** **0.951** (Macro Average)

---

## 🔬 Explainable AI (Grad-CAM) Hook Engine

To ensure full diagnostic transparency, **Grad-CAM** computes the spatial importance of activation maps at the final bottleneck layer (`model.features[18][0]`).

### Mathematical Formulation
The gradient weight $\alpha_k^c$ for channel $k$ and class $c$ is computed by global average pooling the gradients of class logit $y^c$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A_{i,j}^k}$$

The visual activation map $L_{\text{Grad-CAM}}^c$ is synthesized via a ReLU-filtered linear combination:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k} \alpha_k^c A^k \right)$$

### Custom PyTorch Hook Implementation
```python
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register PyTorch forward and backward hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor):
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        probs = torch.softmax(output, dim=1)[0]
        class_idx = torch.argmax(probs).item()
        confidence = float(probs[class_idx].detach().cpu()) * 100.0
        
        # Target class logit backpropagation
        score = output[0, class_idx]
        score.backward()

        # Channel-wise gradient pooling
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = torch.clamp(cam, min=0)  # ReLU
        
        if cam.max() > 0:
            cam = cam / cam.max()  # Normalization
            
        return cam.detach().cpu().numpy(), class_idx, confidence
```

---

## 💻 Local Installation & Execution

### Prerequisites
* Python 3.10+
* PyTorch 2.0+ & Torchvision

### 1. Install Dependencies
```bash
pip install torch torchvision opencv-python pillow gradio numpy
```

### 2. Launch Local Dashboard
```bash
python app.py
```
Open your web browser and navigate to `http://127.0.0.1:7860`.

---

## 📊 Supported Plant Pathology Classes (38 Classes)

The trained model detects healthy leaves and specific pathological conditions across 14 plant species:

* **Apple:** Scab, Black Rot, Cedar Apple Rust, Healthy
* **Blueberry:** Healthy
* **Cherry:** Powdery Mildew, Healthy
* **Corn (Maize):** Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy
* **Grape:** Black Rot, Esca (Black Measles), Leaf Blight, Healthy
* **Orange:** Huanglongbing (Citrus Greening)
* **Peach:** Bacterial Spot, Healthy
* **Pepper (Bell):** Bacterial Spot, Healthy
* **Potato:** Early Blight, Late Blight, Healthy
* **Raspberry:** Healthy
* **Soybean:** Healthy
* **Squash:** Powdery Mildew
* **Strawberry:** Leaf Scorch, Healthy
* **Tomato:** Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Two-Spotted Spider Mite, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy

---

## 📁 Repository Structure

```
plant-disease-mobilenetv2/
├── app.py                   # PyTorch model loader, Grad-CAM hooks, & Gradio interface
├── mobilenetv2_plant.pth    # Fine-tuned PyTorch model weights checkpoint
├── requirements.txt         # Project dependencies
├── GUIDE.md                 # Technical mathematical & architectural breakdown
├── INTERVIEW_PREP.md        # Comprehensive interview discussion guide
└── README.md                # Project documentation
```

---

## 🏁 Future Roadmap

- [ ] Quantize model weights to FP16 / INT8 for ONNX low-latency edge deployment.
- [ ] Implement multi-leaf bounding-box localization using custom YOLO detection heads.
- [ ] Expand training set with field-captured un-augmented crop imagery.

---

## 🙌 Acknowledgements

* **PlantVillage Dataset** for crop pathology training imagery.
* **PyTorch & Torchvision** for neural network primitives.
* **OpenCV & Gradio** for computer vision heatmap processing and interface development.
