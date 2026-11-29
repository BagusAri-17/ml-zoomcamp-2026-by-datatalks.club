# Homework 8: Neural Networks and Deep Learning

📓 Full solution notebook: [homework.ipynb](./homework.ipynb)

---

## Questions & Answers

### Q1. Loss and Output Contract

Which loss matches the `HairModel` architecture above?

- `nn.MSELoss()`
- **`nn.BCEWithLogitsLoss()`** ✅
- `nn.CrossEntropyLoss()`
- `nn.CosineEmbeddingLoss()`

**Answer: `nn.BCEWithLogitsLoss()`**

> **Explanation**:
> `HairModel` emits a single raw logit per example (`self.output = nn.Linear(64, 1)`) without a final sigmoid layer. For binary classification (`curly=0`, `straight=1`), `nn.BCEWithLogitsLoss()` combines a numerically stable sigmoid activation with binary cross-entropy loss in one operation. `torch.sigmoid(logits)` is applied only when computing predictions/accuracy.

---

### Q2. Parameter Count

What is the total number of trainable parameters? Count biases as well and use `sum(p.numel() for p in model.parameters())`.

- `896`
- `11214912`
- `15896912`
- **`20073473`** ✅

**Answer: `20073473`**

> **Explanation**:
> Breakdown of trainable parameters (weights + biases) per layer:
> - `conv` (`Conv2d(3, 32, kernel_size=3, stride=1, padding=0)`): $3 \times 32 \times 3 \times 3 + 32 = 896$
> - `hidden` (`Linear(32 * 99 * 99, 64)`): $313{,}632 \times 64 + 64 = 20{,}072{,}512$
> - `output` (`Linear(64, 1)`): $64 \times 1 + 1 = 65$
> - **Total**: $896 + 20{,}072{,}512 + 65 = 20{,}073{,}473$

---

### Q3. Baseline Accuracy

Calculate the median of `train_accuracy` in `history_baseline.json`. Submit the value rounded to two decimal places (grader tolerance: `0.05`).

**Answer: `0.81` (Exact median: `0.808125`)**

> **Explanation**:
> Baseline `train_accuracy` across the 10 epochs:
> ```text
> [0.6450, 0.7175, 0.7550, 0.7913, 0.8087, 0.8075, 0.8363, 0.8850, 0.9100, 0.9387]
> ```
> Sorted middle two values are `0.8075` and `0.80875`, yielding a median of `0.808125`, which rounds to **`0.81`**.

---

### Q4. Baseline Loss

Calculate the population standard deviation of `train_loss` in `history_baseline.json` (`np.std(values, ddof=0)`). Submit the value rounded to three decimal places (grader tolerance: `0.02`).

**Answer: `0.139` (Exact population std: `0.139341`)**

> **Explanation**:
> Baseline `train_loss` across the 10 epochs:
> ```text
> [0.6385, 0.5441, 0.4955, 0.4330, 0.4048, 0.3953, 0.3437, 0.2806, 0.2236, 0.1584]
> ```
> Computing `np.std(history_baseline["train_loss"], ddof=0)` gives `0.139341`, which rounds to **`0.139`**.

---

### Q5. Augmented Evaluation Loss

Calculate the mean of `evaluation_loss` in `history_augmented.json`. Submit the value rounded to three decimal places (grader tolerance: `0.02`).

**Answer: `0.575` (Exact mean: `0.575424`)**

> **Explanation**:
> Continuing training with the same `model` and `optimizer` for 10 additional epochs with data augmentation (`RandomRotation(50)`, `RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1))`, `RandomHorizontalFlip()`) yields `evaluation_loss` values:
> ```text
> [0.6552, 0.6608, 0.5787, 0.5679, 0.5680, 0.5510, 0.5288, 0.5401, 0.5632, 0.5406]
> ```
> The mean across all 10 augmented epochs is `0.575424`, which rounds to **`0.575`** (significantly lower than the baseline phase's overfitting spike to `1.0212` at epoch 10).

---

### Q6. Augmented Evaluation Accuracy

Calculate the mean of the last five values in `evaluation_accuracy` in `history_augmented.json` (epochs 6 through 10 of the augmented phase). Submit the value rounded to two decimal places (grader tolerance: `0.05`).

**Answer: `0.72` (Exact mean: `0.724378`)**

> **Explanation**:
> `evaluation_accuracy` for epochs 6 through 10 of the augmented phase:
> ```text
> [0.7015, 0.7413, 0.7114, 0.7363, 0.7313]
> ```
> The mean of these last 5 epochs is `0.724378`, which rounds to **`0.72`**, showing improved generalization on the held-out evaluation set compared to the unaugmented baseline.

