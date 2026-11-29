# Notes — Module 8: Neural Networks and Deep Learning

## Course Overview
In this module, we explore **Neural Networks and Deep Learning**, focusing on **Convolutional Neural Networks (CNNs)** for computer vision and image classification. While tree-based models (Module 6) dominate structured tabular data, deep learning excels on unstructured data such as images, audio, and text by automatically learning hierarchical feature representations directly from raw pixels.

Throughout this module, we build an end-to-end **Fashion Classification** system that classifies clothing images into 10 categories (dress, hat, longsleeve, outwear, pants, shirt, shoes, shorts, skirt, t-shirt). We cover both the core deep learning theory (originally presented with **TensorFlow/Keras** using **Xception**) and the modern **PyTorch** workflow (using **MobileNetV2** and exporting to **ONNX**). Starting from pre-trained ImageNet models, we apply **Transfer Learning** and systematically iterate on model performance through learning rate tuning, checkpointing, adding inner layers, dropout regularization, data augmentation, and scaling up to higher image resolutions.

---

## Explanation of Each Topic

### 1. Fashion Classification Project
Computer vision is one of the most impactful applications of deep learning. In the fashion classification project, a user uploads a photo of a clothing item and our service predicts which of 10 categories it belongs to:
- **Classes (10 categories)**: `dress`, `hat`, `longsleeve`, `outwear`, `pants`, `shirt`, `shoes`, `shorts`, `skirt`, `t-shirt`.
- **Dataset**: `clothing-dataset-small`, pre-organized into directory-based splits (`train/`, `validation/`, `test/`), where each subdirectory name corresponds to a class label.
- **Iterative Strategy**:
  1. Start fast with small images (`150x150` in Keras / `224x224` in PyTorch) to rapidly test hyperparameters.
  2. Leverage **Transfer Learning** instead of training a deep network from scratch.
  3. Tune one hyperparameter at a time (learning rate $\rightarrow$ inner layer size $\rightarrow$ dropout $\rightarrow$ data augmentation).
  4. Scale up to larger images (`299x299` for Xception) for the final model and evaluate once on the held-out test set.

---

### 2. TensorFlow, Keras, and PyTorch Fundamentals
Deep learning frameworks provide automatic differentiation (autograd), GPU acceleration, and modular neural network building blocks:
- **TensorFlow & Keras**: Keras is the high-level API built on top of TensorFlow, offering concise abstractions like `model.fit()`, `ImageDataGenerator`, and built-in callbacks.
- **PyTorch**: The industry-standard deep learning framework known for dynamic computation graphs (define-by-run), Pythonic design, explicit device management (`.to(device)`), and full control over the training loop.

#### How Images Are Represented
An RGB color image is represented as a 3D numerical array (tensor) of pixel intensities:
- **Dimensions**: `(Height, Width, Channels)` in NumPy/PIL/Keras (`HWC`), or `(Channels, Height, Width)` in PyTorch (`CHW`).
- **Channels**: 3 channels — Red, Green, Blue (RGB).
- **Pixel Values**: 8-bit unsigned integers (`uint8`) ranging from `0` (black) to `255` (full intensity), typically scaled/normalized to floating-point tensors before feeding into a neural network.

```python
# Loading an image with Pillow and NumPy
from PIL import Image
import numpy as np

img = Image.open('clothing-dataset-small/train/t-shirt/5f0a3fa0-6a3d-4b68-b213-72766a643de7.jpg')
img = img.resize((299, 299))
x = np.array(img)
print(x.shape)  # (299, 299, 3)
```

---

### 3. Pre-Trained Convolutional Neural Networks
Training a deep CNN from scratch requires millions of labeled images and massive compute. Instead, we start with models already pre-trained on **ImageNet** (1.4 million images across 1,000 object categories):
- **Xception** (Keras track): High-accuracy architecture using depthwise separable convolutions, default input size `299x299`.
- **MobileNetV2** (PyTorch track): Lightweight, fast architecture designed for efficiency, default input size `224x224`.
- **Other common backbones**: `ResNet50`, `EfficientNet`, `VGG16`, `InceptionV3`.

#### Inference with a Pre-Trained Model (Keras)
```python
from tensorflow.keras.applications.xception import Xception, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import load_img
import numpy as np

model = Xception(weights='imagenet', input_shape=(299, 299, 3))

img = load_img('t-shirt.jpg', target_size=(299, 299))
x = np.array(img)
X = np.array([x])          # Add batch dimension: (1, 299, 299, 3)
X = preprocess_input(X)    # Scale pixels to [-1, 1]

preds = model.predict(X)
decode_predictions(preds)  # Returns top-5 ImageNet classes and probabilities
```

#### Inference with a Pre-Trained Model (PyTorch)
```python
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image

model = models.mobilenet_v2(weights='IMAGENET1K_V1')
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

img = Image.open('pants.jpg')
batch_t = preprocess(img).unsqueeze(0)  # Shape: (1, 3, 224, 224)

with torch.no_grad():
    logits = model(batch_t)
```

> [!NOTE]
> ImageNet models recognize general categories (e.g., `jersey`, `jean`), which may not align with our exact business labels (`t-shirt`, `pants`, `longsleeve`). To adapt them to our custom classes, we use **Transfer Learning**.

---

### 4. Convolutional Neural Networks (CNNs) Architecture
A CNN transforms a raw 2D/3D image into a compact **vector representation** and then maps that vector to class predictions. It consists of four primary building blocks:

```text
Input Image (H × W × 3)
   │
   ▼
[ Convolutional Layers + ReLU ]  ──► Extracts edges → textures → shapes → object parts
   │
   ▼
[ Pooling Layers (Max / Avg) ]   ──► Downsamples spatial dimensions & reduces parameters
   │
   ▼
[ Flatten / Global Avg Pooling ] ──► Converts 3D feature maps into a 1D feature vector
   │
   ▼
[ Fully Connected (Dense) Layers ] ─► Combines features to output raw class scores (logits)
   │
   ▼
[ Activation (Sigmoid / Softmax) ] ─► Converts logits into probabilities
```

#### 1. Convolutional Layer (`Conv2d`)
A convolutional layer slides learnable small matrices called **filters (kernels)** (e.g., `3x3` or `5x5`) across the image, computing element-wise dot products to measure how strongly each patch matches the filter pattern. Each filter outputs one 2D **feature map**.
- Early layers learn simple patterns (edges, corners, color gradients).
- Deeper layers combine earlier feature maps into complex concepts (collars, sleeves, buttons, silhouettes).

The spatial output dimension after a `Conv2d` layer is:
$$\text{Output Size} = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$
where $W$ is the input width/height, $K$ is the kernel size, $P$ is padding, and $S$ is stride.

#### 2. ReLU Activation Layer
**ReLU (Rectified Linear Unit)** introduces non-linearity by zeroing out negative values:
$$\text{ReLU}(x) = \max(0, x)$$
Without non-linear activations, stacking multiple linear/convolutional layers would collapse into a single linear transformation.

#### 3. Pooling Layer (`MaxPool2d` / `GlobalAveragePooling2D`)
Pooling downsamples feature maps to reduce computational cost, control overfitting, and introduce slight translation invariance:
- **Max Pooling**: Takes the maximum value within each local window (e.g., `2x2` with stride `2` halves height and width).
- **Global Average Pooling**: Averages each entire feature map into a single scalar, directly converting a `(H, W, C)` tensor into a `C`-dimensional vector.

#### 4. Fully Connected (Dense / Linear) Layer & Output Activations
Dense layers take the flattened/pooled feature vector and compute linear combinations $z = Wx + b$ (raw scores called **logits**):
- **Binary Classification** (1 output logit): Apply **Sigmoid** $\sigma(z) = \frac{1}{1 + e^{-z}}$, paired with **Binary Cross-Entropy** (`BCEWithLogitsLoss` in PyTorch / `BinaryCrossentropy(from_logits=True)` in Keras).
- **Multiclass Classification** ($K$ output logits): Apply **Softmax** $\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}$, paired with **Categorical Cross-Entropy** (`CrossEntropyLoss` in PyTorch / `CategoricalCrossentropy(from_logits=True)` in Keras).

> [!IMPORTANT]
> When using numerically stable loss functions like PyTorch's `nn.BCEWithLogitsLoss()` or `nn.CrossEntropyLoss()`, the model's `forward()` method should return raw **logits** (do **not** apply `sigmoid` or `softmax` inside the model). Apply `sigmoid`/`softmax` only during inference or accuracy evaluation.

---

### 5. Transfer Learning
In **Transfer Learning**, we reuse the convolutional base (feature extractor) of a pre-trained network and replace only the top dense classification head for our target classes:
1. **Load the pre-trained base** without its ImageNet classification head (`include_top=False` in Keras, or replacing `model.classifier` in PyTorch).
2. **Freeze the base weights** (`base_model.trainable = False` / `param.requires_grad = False`) so we preserve the learned visual filters and avoid destroying them during early epochs.
3. **Attach a new classification head** (Global Average Pooling $\rightarrow$ Dense layer with `num_classes` outputs).
4. **Train only the new head** on our dataset.

#### Transfer Learning in Keras (Xception)
```python
from tensorflow import keras
from tensorflow.keras.applications.xception import Xception

base_model = Xception(weights='imagenet', include_top=False, input_shape=(150, 150, 3))
base_model.trainable = False

inputs = keras.Input(shape=(150, 150, 3))
base = base_model(inputs, training=False)
vectors = keras.layers.GlobalAveragePooling2D()(base)
outputs = keras.layers.Dense(10)(vectors)

model = keras.Model(inputs, outputs)
```

#### Transfer Learning in PyTorch (MobileNetV2)
```python
import torch.nn as nn
import torchvision.models as models

class ClothingClassifierMobileNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.base_model = models.mobilenet_v2(weights='IMAGENET1K_V1')
        for param in self.base_model.parameters():
            param.requires_grad = False  # Freeze convolutional base
        self.base_model.classifier = nn.Identity()
        self.global_avg_pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.output_layer = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.base_model.features(x)
        x = self.global_avg_pooling(x)
        x = x.flatten(1)
        return self.output_layer(x)
```

---

### 6. Adjusting the Learning Rate
The **learning rate** ($\eta$ or `lr`) controls the step size taken by the optimizer (e.g., `Adam`, `SGD`) when updating weights in the direction of the negative gradient:
- **Too high** (e.g., `0.1`): Updates overshoot the minimum; training is unstable or diverges, and validation accuracy stays poor.
- **Too low** (e.g., `0.0001`): Learning is extremely slow and may underfit within the epoch budget.
- **Just right** (e.g., `0.01` or `0.001` depending on optimizer and architecture): Converges smoothly to high validation accuracy without severe oscillation.

#### Systematic Tuning Approach
Compare learning rates on a logarithmic scale (`0.0001`, `0.001`, `0.01`, `0.1`) for ~10 epochs on smaller images (`150x150`), plotting both training and validation accuracy curves:
```python
scores = {}
for lr in [0.0001, 0.001, 0.01, 0.1]:
    model = make_model(learning_rate=lr)
    history = model.fit(train_ds, epochs=10, validation_data=val_ds)
    scores[lr] = history.history
```
In the Xception fashion classification experiment, `lr = 0.001` achieved the best balance of stability and validation accuracy (~80–82%) without rapidly overfitting like `lr = 0.01`.

---

### 7. Model Checkpointing
During training, validation accuracy often peaks at an intermediate epoch before overfitting causes it to degrade. **Checkpointing** automatically saves the model weights whenever validation performance improves:

#### Keras `ModelCheckpoint` Callback
```python
checkpoint = keras.callbacks.ModelCheckpoint(
    'xception_v1_{epoch:02d}_{val_accuracy:.3f}.h5',
    save_best_only=True,
    monitor='val_accuracy',
    mode='max'
)

history = model.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds,
    callbacks=[checkpoint]
)
```

#### PyTorch Manual Checkpointing
```python
best_val_accuracy = 0.0

for epoch in range(num_epochs):
    # ... train_one_epoch and validate ...
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        torch.save(model.state_dict(), f'mobilenet_v2_epoch_{epoch+1:02d}_{val_accuracy:.3f}.pth')
```

---

### 8. Adding More Layers
Instead of mapping the pooled vector directly to the output classes, we can add an **inner dense layer** with a **ReLU** activation to give the classification head more representational capacity:
```text
GlobalAvgPooling (2048) ──► Dense(size_inner, activation='relu') ──► Dense(10)
```
We treat `size_inner` as a hyperparameter and compare sizes such as `10`, `100`, and `1000`:
- Too small (`10`): Bottlenecks information flow and limits accuracy.
- Moderate (`100`): Provides a strong boost in representation without excessive parameters (often chosen as the best trade-off).
- Too large (`1000`): Adds many parameters, increasing training time and overfitting risk.

---

### 9. Regularization and Dropout
Neural networks with millions of parameters easily memorize the training set (high training accuracy ~99%, stagnant or dropping validation accuracy). **Dropout** is a key regularization technique to combat overfitting:
- **How it works**: During each training forward pass, dropout randomly zeroes out a fraction `droprate` (e.g., `0.2` = 20%) of activations in a layer.
- **Why it helps**: Prevents neurons from co-adapting to specific features (like memorizing a logo or background on a shirt), forcing the network to learn redundant, generalizable patterns.
- **Training vs. Inference**: Dropout is **only active during training** (`model.train()` in PyTorch / `training=True` in Keras). During evaluation/inference (`model.eval()`), all neurons are active and scaled appropriately.
- **Tuning**: Compare `droprate` values across `[0.0, 0.2, 0.5, 0.8]`. Because dropout slows down convergence, train for more epochs (e.g., 30 epochs). In the module, `droprate = 0.2` yielded the best validation accuracy.

---

### 10. Data Augmentation
**Data Augmentation** artificially expands the training dataset by applying random, label-preserving transformations to images on the fly during each epoch. Every epoch, the model sees slightly different variations of the same image.

#### Common Image Transformations
| Transformation | Effect | Example Parameter |
| --- | --- | --- |
| **Rotation** | Rotates the image by a random angle | `RandomRotation(50)` / `rotation_range=30` |
| **Translation / Shift** | Shifts image horizontally or vertically | `width_shift_range=0.2`, `height_shift_range=0.2` |
| **Zoom / Random Resized Crop** | Randomly crops and resizes to simulate scale changes | `RandomResizedCrop(200, scale=(0.9, 1.0))` |
| **Shear** | Tilts the image along an axis | `shear_range=10` |
| **Horizontal Flip** | Mirrors the image left-to-right | `RandomHorizontalFlip()` / `horizontal_flip=True` |

> [!WARNING]
> **Never apply random data augmentation to the validation or test sets.** Evaluation must remain deterministic and reflect real-world unaugmented inputs so metrics are comparable across epochs and experiments.

#### Practical Guidelines for Choosing Augmentations
1. Use **domain knowledge**: Does a horizontally flipped t-shirt still look like a t-shirt? Yes. Does an upside-down (vertical flip) dress appear in user uploads? Usually no.
2. **Test empirically**: Augmentation is a hyperparameter. Train longer (e.g., 20–50 epochs) because the model sees harder, varied examples; if validation accuracy does not improve, tune down or drop the augmentation.

```python
# PyTorch augmentation pipeline
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

---

### 11. Training a Larger Model
After identifying the best hyperparameters on fast `150x150` images, we scale up to the backbone's native higher resolution (`299x299` for Xception):
- Higher resolution preserves fine visual details (fabric textures, buttons, collars, shoe contours).
- Combine the winning settings: `learning_rate = 0.0005`, `size_inner = 100`, `droprate = 0.2`, light data augmentation, and `ModelCheckpoint`.
- Training takes longer per epoch, so doing hyperparameter search on smaller images first saves significant time and compute.
- The final `299x299` Xception model reaches roughly **89–90% validation and test accuracy**.

---

### 12. Using the Model & Exporting to ONNX
Once the best checkpoint is saved, we load it, evaluate it on the untouched **test set**, and run inference on new images:

#### Evaluating & Predicting (Keras)
```python
model = keras.models.load_model('xception_v4_1_13_0.903.h5')
model.evaluate(test_ds)  # ~90% test accuracy

pred = model.predict(X)
dict(zip(classes, pred[0]))
```

#### Exporting PyTorch Models to ONNX
**ONNX (Open Neural Network Exchange)** is a standardized, framework-agnostic model format ideal for production and serverless deployment (Module 9), eliminating the need to ship heavy PyTorch/TensorFlow runtimes:
```python
dummy_input = torch.randn(1, 3, 224, 224).to(device)
torch.onnx.export(
    model,
    dummy_input,
    'clothing_classifier_mobilenet_v2.onnx',
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)
```

---

### 13. TensorFlow/Keras vs PyTorch Quick Reference

| Concept | TensorFlow / Keras | PyTorch |
| --- | --- | --- |
| **Model Definition** | Functional API (`keras.Model`) / `Sequential` | Subclass of `nn.Module` |
| **Data Loading** | `ImageDataGenerator` / `tf.data` | `Dataset` (`ImageFolder`) + `DataLoader` |
| **Preprocessing** | `preprocessing_function` | `transforms.Compose([...])` |
| **Tensor Layout** | `NHWC` (Batch, Height, Width, Channels) | `NCHW` (Batch, Channels, Height, Width) |
| **Dense Layer** | `keras.layers.Dense(units)` | `nn.Linear(in_features, out_features)` |
| **Training** | `model.fit(...)` | Explicit training loop (`zero_grad` $\rightarrow$ `backward` $\rightarrow$ `step`) |
| **Binary Loss** | `BinaryCrossentropy(from_logits=True)` | `nn.BCEWithLogitsLoss()` |
| **Multiclass Loss** | `CategoricalCrossentropy(from_logits=True)` | `nn.CrossEntropyLoss()` |
| **Checkpointing** | `ModelCheckpoint` callback | `torch.save(model.state_dict(), path)` |
| **Model File** | `.h5` or `.keras` | `.pth` or `.pt` (or `.onnx` for export) |

---

## Summary (Module 8)
In Module 8, we built and optimized deep learning image classifiers using Convolutional Neural Networks and Transfer Learning:
1. **CNNs & Pre-Trained Models**: Learned how convolutional filters, ReLU activations, pooling layers, and dense layers transform raw image tensors into class predictions, and how to leverage ImageNet pre-trained models (`Xception`, `MobileNetV2`).
2. **Transfer Learning**: Froze the pre-trained convolutional feature extractor and trained a custom classification head for our 10-class fashion dataset.
3. **Iterative Tuning**: Experimented rapidly on smaller images (`150x150`) to tune the **learning rate**, add an **inner dense layer**, apply **dropout regularization**, and test **data augmentation** (on training data only).
4. **Checkpointing & Scaling**: Used checkpointing to keep the best validation weights and scaled up to a larger `299x299` model achieving **~90% test accuracy**.
5. **PyTorch & Production Readiness**: Translated the full workflow to PyTorch (`ImageFolder`, `DataLoader`, `nn.Module`, explicit training loop, deterministic seeding) and exported trained models to **ONNX** for serverless inference in Module 9.

---

## Glossary
- **Convolutional Neural Network (CNN)**: A deep learning architecture specialized for grid-like data (such as images) that uses learnable spatial filters to extract hierarchical features.
- **Filter / Kernel**: A small learnable weight matrix (e.g., `3x3`) slid across an image or feature map during convolution to detect specific visual patterns.
- **Feature Map**: The 2D activation grid produced by applying a single convolutional filter across an input tensor.
- **Stride**: The number of pixels a convolutional or pooling kernel shifts at each step.
- **Padding**: Adding border pixels (typically zeros) around an input tensor to control the spatial dimensions of the output feature map.
- **ReLU (Rectified Linear Unit)**: Non-linear activation function defined as $f(x) = \max(0, x)$.
- **Pooling (`MaxPool2d` / `GlobalAveragePooling`)**: Downsampling operation that reduces spatial dimensions, parameter count, and sensitivity to small shifts.
- **Logits**: Raw, unnormalized prediction scores emitted by the final linear/dense layer before applying Sigmoid or Softmax.
- **Sigmoid**: Activation function $\sigma(z) = \frac{1}{1 + e^{-z}}$ mapping a single logit to a probability in $(0, 1)$ for binary classification.
- **Softmax**: Activation function converting a vector of $K$ logits into a probability distribution summing to $1$ for multiclass classification.
- **Transfer Learning**: Reusing weights learned by a neural network on a large source task (e.g., ImageNet) as a starting point or frozen feature extractor for a new target task.
- **Epoch**: One complete pass of the training algorithm over the entire training dataset.
- **Batch Size**: The number of training examples processed together in one forward/backward pass before updating model weights.
- **Learning Rate**: Hyperparameter controlling the magnitude of weight updates during gradient descent optimization.
- **Checkpointing**: Saving model weights periodically (typically whenever validation performance improves) so the best-performing epoch can be restored.
- **Dropout**: Regularization technique that randomly zeroes out a fraction of neuron activations during training to prevent co-adaptation and overfitting.
- **Data Augmentation**: Applying random, label-preserving transformations (rotation, crop, flip, zoom) to training images on the fly to improve generalization.
- **ONNX (Open Neural Network Exchange)**: Open-standard format for representing trained machine learning models so they can run efficiently across frameworks and runtimes.

