# Homework 9: Serverless Deep Learning

📓 Full solution notebook & code: [homework.ipynb](./homework.ipynb) · [lambda_function.py](./lambda_function.py) · [Dockerfile](./Dockerfile)

---

## Questions & Answers

### Q1. Look at the ONNX Graph

Load `hair_classifier_v1.onnx` with ONNX Runtime and inspect `session.get_inputs()` and `session.get_outputs()`. What is the output node name?

- **`output`** ✅
- `sigmoid`
- `softmax`
- `prediction`

**Answer: `output`**

> **Explanation**:
> Inspecting the ONNX graph with `onnxruntime.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])`:
> ```text
> Inputs:  [('input', ['s77', 3, 200, 200], 'tensor(float)')]
> Outputs: [('output', ['s77', 1], 'tensor(float)')]
> ```
> The output node name is `output`, emitting a single float representing the probability of the `straight` class (`straight=1`).

---

### Q2. Target Size

What target size does `prepare_image` use?

- `64x64`
- `128x128`
- **`200x200`** ✅
- `256x256`

**Answer: `200x200`**

> **Explanation**:
> `prepare_image` resizes the RGB image to `(200, 200)` using `Image.Resampling.BILINEAR`, matching the ONNX input tensor shape `(batch, 3, 200, 200)`.

---

### Q3. Normalized Input

Download `sample.jpeg`, run `prepare_image`, and report the first value of the R channel (`tensor[0, 0, 0, 0]`) rounded to three decimal places (grader tolerance: `0.01`).

**Answer: `-1.056` (Exact value: `-1.056169`)**

> **Explanation**:
> After resizing `sample.jpeg` (`1024x1024` RGB) to `(200, 200)` with `Image.Resampling.BILINEAR`, scaling to `[0, 1]`, normalizing with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, and transposing to `NCHW`:
> ```python
> tensor[0, 0, 0, 0]  # -1.056169 ≈ -1.056
> ```

---

### Q4. Local ONNX Inference

Run `session.run(["output"], {"input": prepare_image(download_image(SAMPLE_URL))})[0]` on CPU and report the output probability rounded to three decimal places (grader tolerance: `0.02`).

**Answer: `0.728` (Exact value: `0.727697`)**

> **Explanation**:
> Executing ONNX Runtime (`CPUExecutionProvider`) on the prepared sample image tensor returns `0.727697`, which rounds to **`0.728`** (predicted class: `straight = True`).

---

### Q5. Look at the Lambda Configuration

Which runtime base image is declared in the `Dockerfile`?

- `public.ecr.aws/lambda/python:3.9`
- `public.ecr.aws/lambda/python:3.11`
- **`public.ecr.aws/lambda/python:3.13`** ✅
- `python:3.13-slim-bookworm`

**Answer: `public.ecr.aws/lambda/python:3.13`**

> **Explanation**:
> The first line of `Dockerfile` declares:
> ```dockerfile
> FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65c4c9bace18ce7cb5b670119b847140a9c1c45f2b24d06ce4e35bef0a9be
> ```

---

### Q6. Invoke the Container

Inspect the JSON string in the Lambda response body and report `straight_probability` rounded to three decimal places (grader tolerance: `0.02`).

**Answer: `0.728` (Exact value: `0.727697`)**

> **Explanation**:
> Invoking `lambda_handler` (and the Lambda container endpoint `POST /2015-03-31/functions/function/invocations`) with the sample `image_url` returns:
> ```json
> {"straight_probability": 0.727697, "straight": true}
> ```
> Rounding `0.727697` to three decimal places gives **`0.728`**, matching Question 4 since both paths use the identical ONNX model, image, preprocessing, and `CPUExecutionProvider`.
