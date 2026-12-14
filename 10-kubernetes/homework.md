# Homework 10: Kubernetes and Model Serving

📂 Kubernetes manifests & test client: [deployment.yaml](./deployment.yaml) · [service.yaml](./service.yaml) · [hpa.yaml](./hpa.yaml) · [q6_test.py](./q6_test.py)

---

## Questions & Answers

### Q1. Local Container Schema

Build `zoomcamp-model:2026-hw10` from the 2026 Homework 5 deployment directory, run it on port `9696`, and execute `python q6_test.py`. Report `conversion_probability` rounded to three decimal places (grader tolerance: `0.005`).

**Answer: `0.770` (Exact value: `0.769799`)**

> **Explanation**:
> Running `zoomcamp-model:2026-hw10` on `localhost:9696` and invoking `q6_test.py` returns:
> ```json
> {"conversion_probability": 0.769799, "conversion": true}
> ```
> Rounding `0.769799` to three decimal places gives **`0.770`**.

---

### Q2. Environment Check

Run `kind --version` and `kubectl version --client` and record the output (diagnostic check, not graded).

**Recorded Output:**
```text
$ kubectl version --client
Client Version: v1.34.1
Kustomize Version: v5.7.1
```
*(Install `kind` via `brew install kind` on macOS if not yet installed.)*

---

### Q3. Kubernetes Primitives

What is the smallest deployable computing unit that Kubernetes creates and manages?

- Node
- **`Pod`** ✅
- Deployment
- Service

**Answer: `Pod`**

> **Explanation**:
> A **Pod** is the smallest deployable unit in Kubernetes, encapsulating one or more tightly coupled containers that share networking and storage.

---

### Q4. Default Service Type

List the services in the new `kind` cluster (`kubectl get services --context kind-mlzoomcamp-2026`). What is the `TYPE` of the service named `kubernetes`?

- `NodePort`
- **`ClusterIP`** ✅
- `ExternalName`
- `LoadBalancer`

**Answer: `ClusterIP`**

> **Explanation**:
> Every newly created Kubernetes cluster automatically includes a default `kubernetes` service in the `default` namespace with type `ClusterIP` to expose the cluster API server internally.

---

### Q5. Load the Local Image

Kind nodes cannot automatically see images in the host Docker daemon. Which command loads `zoomcamp-model:2026-hw10` into the named cluster?

- `kind create cluster`
- `kind build node-image`
- **`kind load docker-image`** ✅
- `kubectl apply`

**Answer: `kind load docker-image`**

> **Explanation**:
> ```bash
> kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026
> ```
> copies the local image from the host Docker daemon into the `kind` node's container runtime.

---

### Q6. Deploy the API

Inspect `deployment.yaml`. What value is used for the container port?

- `80`
- `8080`
- `9000`
- **`9696`** ✅

**Answer: `9696`**

> **Explanation**:
> In [deployment.yaml](./deployment.yaml):
> ```yaml
> ports:
>   - containerPort: 9696
> readinessProbe:
>   httpGet:
>     path: /health
>     port: 9696
> ```

---

### Q7. Expose the Deployment

Inspect `service.yaml`. Which selector value routes traffic to the deployment?

- `app: api`
- **`app: subscription`** ✅
- `app: lead-scoring`
- `app: zoomcamp-model`

**Answer: `app: subscription`**

> **Explanation**:
> In [service.yaml](./service.yaml), `spec.selector` specifies `app: subscription`, matching the pod template label `app: subscription` defined in [deployment.yaml](./deployment.yaml), and forwards service port `80` to `targetPort: 9696`.

---

### Q8. HPA Configuration

What `maxReplicas` is declared in `hpa.yaml`?

- `1`
- `2`
- **`3`** ✅
- `4`

**Answer: `3`**

> **Explanation**:
> In [hpa.yaml](./hpa.yaml), the `autoscaling/v2` `HorizontalPodAutoscaler` (`subscription-hpa`) declares `minReplicas: 1` and `maxReplicas: 3` targeting `averageUtilization: 20` on CPU.
