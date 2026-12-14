# Notes — Module 9: Serverless Deep Learning

## Course Overview
In this module, we explore **Serverless Deep Learning**, learning how to deploy machine learning and deep learning models as lightweight, auto-scaling, pay-per-request cloud functions using **AWS Lambda**, **Docker container images**, **ONNX Runtime**, and **Amazon API Gateway**.

Traditional web services (like a Flask or FastAPI server running on an EC2 instance or VM) require paying for idle compute capacity, managing OS updates, and configuring autoscaling manually. **Serverless computing** flips this paradigm: you package only your inference code and model, and the cloud provider automatically provisions, scales, and bills you strictly for actual execution time. While the original module used **TensorFlow Lite (TF-Lite)**, modern deployments use **ONNX (Open Neural Network Exchange)** and **ONNX Runtime**, which work seamlessly across PyTorch, TensorFlow/Keras, and Scikit-Learn with small container footprints and fast CPU inference.

---

## Explanation of Each Topic

### 1. Introduction to Serverless Computing
Serverless does not mean there are no servers—it means **server management is abstracted away** from the developer:
- **Pay-per-use**: You are billed only for the number of requests and compute duration (GB-seconds), not idle server uptime.
- **Automatic Scaling**: Scales from zero (no traffic = zero cost) to thousands of concurrent requests automatically.
- **Trade-offs**:
  - **Pros**: Zero server administration, cost-effective for spiky or low-to-medium traffic, fast iteration.
  - **Cons**: **Cold starts** (latency spike when a new container initializes and loads the model into memory), execution time limits (AWS Lambda max 15 minutes), memory/storage constraints (max 10 GB container image, up to 10 GB RAM).

| Feature | Dedicated Server (EC2 / VM) | Serverless (AWS Lambda) |
| --- | --- | --- |
| **Billing** | Fixed hourly rate (even when idle) | Per request + execution duration (ms) |
| **Scaling** | Manual or Auto Scaling Groups | Automatic per concurrent request |
| **Cold Start** | None (always warm) | Yes (first request loads container & model) |
| **Best For** | Steady high traffic, GPU workloads | Spiky traffic, lightweight CPU inference |

---

### 2. AWS Lambda Fundamentals
An **AWS Lambda function** is an event-driven Python function with a standardized signature:

```python
def lambda_handler(event, context):
    # event: dict containing input payload (direct invoke or API Gateway proxy event)
    # context: runtime metadata (request ID, remaining time, memory limit)
    payload = event
    if isinstance(event.get("body"), str):
        payload = json.loads(event["body"])

    result = predict(payload)
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(result),
    }
```

> [!TIP]
> Always load the ML/DL model **outside** `lambda_handler` (at module top level). AWS Lambda reuses warm execution environments across invocations, so loading the model once at import time avoids reloading it on every request.

---

### 3. Lightweight Inference: TensorFlow Lite vs. ONNX Runtime
Full deep learning training frameworks (`tensorflow` ~1.5+ GB, `torch` ~2+ GB) are far too large and slow to start inside a serverless function. Instead, we export the trained model into a compact, inference-only format:

- **TensorFlow Lite (Legacy approach)**:
  - Converts Keras `.h5` models into `.tflite` FlatBuffers using `tf.lite.TFLiteConverter`.
  - Runs via lightweight `tflite-runtime` (~few MB) instead of full TensorFlow.
  - *Limitation*: Modern `tflite-runtime` wheels are difficult to build/pin for newer Python versions (3.12+/3.13) on Amazon Linux.
- **ONNX & ONNX Runtime (Modern 2026 approach)**:
  - **ONNX (Open Neural Network Exchange)** is a framework-agnostic graph format supported by PyTorch (`torch.onnx.export`), TensorFlow (`tf2onnx`), and Scikit-Learn (`skl2onnx`).
  - **ONNX Runtime (`onnxruntime`)** provides fast, deterministic CPU inference with official wheels for modern Python versions and a much smaller footprint than PyTorch/TensorFlow.

#### Running Inference with ONNX Runtime
```python
import onnxruntime as ort

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

output = session.run([output_name], {input_name: input_tensor})[0]
```

> [!IMPORTANT]
> When an ONNX model stores weights in an external data file (e.g., `hair_classifier_v1.onnx` + `hair_classifier_v1.onnx.data`), **both files must stay in the same directory** with their exact filenames.

---

### 4. Preprocessing Without Heavy Frameworks
To keep the Lambda container small, image preprocessing must avoid importing `torchvision` or `tensorflow.keras.preprocessing`. Instead, we reproduce the exact training transform using only **Pillow (`PIL`)** and **NumPy**:

```python
from io import BytesIO
from urllib import request
import numpy as np
from PIL import Image

def download_image(url: str) -> Image.Image:
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")

def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    # ImageNet channel normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    array = (array - mean) / std
    # Convert HWC -> NCHW (batch, channels, height, width)
    return np.transpose(array, (2, 0, 1))[None, ...]
```

> [!WARNING]
> **Training-Serving Skew**: Every preprocessing detail—resize dimensions, interpolation mode (`BILINEAR` vs `NEAREST`), RGB conversion, pixel scaling (`[0, 1]` vs `[-1, 1]`), normalization mean/std, channel order (`NCHW` vs `NHWC`), and dtype (`float32`)—must match the training pipeline **exactly**. Even changing resize interpolation changes pixel values and model predictions.

---

### 5. Packaging as a Lambda Container Image (Docker)
AWS Lambda supports deploying functions as **Docker container images** (up to 10 GB) built from official AWS Lambda base images (`public.ecr.aws/lambda/python:<version>`), which include the **Lambda Runtime Interface Client (RIC)** and **Runtime Interface Emulator (RIE)** for local testing:

```dockerfile
FROM public.ecr.aws/lambda/python:3.13

COPY requirements-lambda.txt ${LAMBDA_TASK_ROOT}/
RUN python -m pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements-lambda.txt \
    --target ${LAMBDA_TASK_ROOT}

COPY lambda_function.py hair_classifier_v1.onnx hair_classifier_v1.onnx.data ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]
```

#### Local Testing with Lambda RIE
Build and run the Lambda container locally on port `9000` (mapped to container port `8080`):
```bash
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```
Invoke the local Lambda endpoint using `curl`:
```bash
curl -s \
  -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

---

### 6. Deploying to Amazon ECR & AWS Lambda
To deploy the container image to AWS:
1. **Create an ECR Repository**:
   ```bash
   aws ecr create-repository --repository-name hair-classifier-lambda
   ```
2. **Authenticate, Tag, and Push**:
   ```bash
   aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
   docker tag mlzoomcamp-2026-serverless:latest <account>.dkr.ecr.<region>.amazonaws.com/hair-classifier-lambda:v1
   docker push <account>.dkr.ecr.<region>.amazonaws.com/hair-classifier-lambda:v1
   ```
3. **Create the Lambda Function**:
   - Choose **Container image** and select the pushed ECR image (pinning by immutable digest `@sha256:...` is best practice).
   - **Tune Memory & Timeout**: Increase RAM (e.g., `1024 MB` — AWS Lambda allocates CPU proportionally to RAM, so more memory also speeds up inference) and set Timeout (e.g., `30 seconds`) to accommodate cold starts and image downloads.

---

### 7. Exposing Lambda via Amazon API Gateway
Lambda functions are not directly reachable over public HTTP by default. **Amazon API Gateway** acts as the HTTP front door:
```text
Client (curl / Web App) ──► POST /predict (API Gateway) ──► AWS Lambda (ONNX Container) ──► JSON Response
```
1. Create a **REST API** (or **HTTP API**) in API Gateway.
2. Create a resource `/predict` with a `POST` method integrated with the Lambda function.
3. Deploy the API to a stage (e.g., `prod`) to obtain a public HTTPS endpoint (`https://<api-id>.execute-api.<region>.amazonaws.com/prod/predict`).
4. Test the live endpoint with `requests.post(url, json={"image_url": ...})`.

---

### 8. Other Serverless & IaC Options
- **AWS SAM (Serverless Application Model)** / **Serverless Framework** / **Terraform**: Define Lambda functions, ECR images, IAM roles, and API Gateway routes declaratively as Infrastructure as Code (IaC) instead of clicking in the console.
- **Alternative Cloud Serverless Platforms**: Google Cloud Run / Cloud Functions, Azure Container Apps / Functions, Cloudflare Workers, Modal, and BentoCloud.

---

## Summary (Module 9)
In Module 9, we learned how to package and serve deep learning models serverlessly:
1. **Serverless Architecture**: Eliminates server management and idle costs with automatic scaling and pay-per-invocation billing, at the trade-off of cold-start latency.
2. **ONNX Runtime**: Replaces heavy training frameworks (`torch`, `tensorflow`) and legacy `tflite-runtime` with a fast, portable, framework-agnostic CPU inference runtime.
3. **Lightweight Preprocessing**: Reproduces exact training transforms (bilinear resize, RGB conversion, ImageNet normalization, `NCHW` layout, `float32`) using only Pillow and NumPy to prevent training-serving skew.
4. **Lambda Container Images**: Packages the handler, pinned dependencies, and ONNX model into `public.ecr.aws/lambda/python:3.13`, enabling reproducible local invocation via the Lambda Runtime Interface Emulator (`localhost:9000`).
5. **Cloud Deployment**: Pushes the container to Amazon ECR, configures memory/timeout on AWS Lambda, and exposes a public `POST /predict` endpoint via API Gateway.

---

## Glossary
- **Serverless Computing**: Cloud execution model where the provider dynamically manages infrastructure provisioning and scaling, billing strictly for actual compute usage.
- **AWS Lambda**: Amazon's Function-as-a-Service (FaaS) platform supporting ZIP packages and Docker container images up to 10 GB.
- **Cold Start**: Additional latency on the first request to a newly spun-up serverless container while the runtime initializes and loads the model into memory.
- **ONNX (Open Neural Network Exchange)**: Open-standard representation for ML/DL computation graphs enabling cross-framework interoperability.
- **ONNX Runtime (`onnxruntime`)**: High-performance inference engine for executing ONNX models on CPU or accelerators with minimal dependencies.
- **TensorFlow Lite (TF-Lite)**: Lightweight mobile/edge inference format for TensorFlow models (used in earlier versions of the course).
- **Training-Serving Skew**: Discrepancy between how data is preprocessed during model training vs. during production inference, leading to degraded or wrong predictions.
- **Lambda RIE (Runtime Interface Emulator)**: Local proxy built into AWS Lambda base container images that lets developers invoke Lambda containers via `POST /2015-03-31/functions/function/invocations`.
- **Amazon ECR (Elastic Container Registry)**: Managed Docker container registry on AWS used to store Lambda container images.
- **Amazon API Gateway**: Fully managed AWS service for creating, publishing, securing, and routing HTTP/REST APIs to backends like AWS Lambda.
- **AWS SAM (Serverless Application Model)**: Open-source IaC framework for defining and deploying serverless applications on AWS.
