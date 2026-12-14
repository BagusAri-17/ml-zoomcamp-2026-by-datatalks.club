# Notes — Module 10: Kubernetes and Model Serving

## Course Overview
In this module, we explore **Kubernetes and Model Serving**, learning how to deploy, expose, monitor, and autoscale containerized machine learning APIs on a **Kubernetes (K8s)** cluster.

While Module 5 introduced single-container deployment with Docker and Module 9 covered serverless inference with AWS Lambda, production ML systems with steady traffic, strict latency SLAs, or multi-service architectures (such as a preprocessing gateway communicating with a dedicated model server) rely on **container orchestration**. Kubernetes automates container scheduling, self-healing, rolling updates, service discovery, load balancing, and horizontal autoscaling—locally using **Kind (Kubernetes in Docker)** and in the cloud using managed Kubernetes services like **Amazon EKS**, **GKE**, or **AKS**.

---

## Explanation of Each Topic

### 1. Model Serving Architecture
In production ML deployments, there are two common serving patterns covered in this module:

#### Pattern A: Two-Tier Architecture (Gateway + TensorFlow Serving)
The classic module architecture separates preprocessing from model inference:
```text
Client (HTTP/JSON) ──► Gateway Service (Flask/FastAPI) ──► gRPC / Protobuf ──► TensorFlow Serving (SavedModel)
```
- **Model Server (TensorFlow Serving)**: Specialized C++ server optimized for high-throughput, low-latency model execution over gRPC, loading Keras models exported in `SavedModel` format.
- **Gateway Service**: Lightweight Python web service that downloads/preprocesses input data (using Pillow/NumPy and protobuf helpers without importing full TensorFlow), sends tensors to TF Serving over gRPC, and returns human-readable JSON predictions.
- **Benefit**: Gateway and model server can scale independently (e.g., CPU-heavy preprocessing vs. GPU-accelerated model inference).

#### Pattern B: Single-Tier Containerized API (FastAPI / ONNX / Scikit-Learn)
In the modern 2026 workshop & homework track, lightweight models (Scikit-Learn pipelines or ONNX Runtime models) are served directly inside a FastAPI/Uvicorn container with a `/predict` endpoint and a `/health` readiness endpoint, packaged with Docker and orchestrated directly by Kubernetes.

---

### 2. Local Multi-Service Testing with Docker Compose
Before deploying to Kubernetes, multi-container architectures are tested locally with **Docker Compose** (`docker-compose.yaml`):
- Runs both the model server and gateway on a shared internal Docker network so containers discover each other by service name (e.g., `clothing-model:8500`).
- Useful for local integration testing, but lacks built-in multi-node clustering, self-healing, rolling deployments, and CPU-based autoscaling—which is why we move to Kubernetes.

---

### 3. Kubernetes Core Architecture & Primitives
A **Kubernetes cluster** consists of a **Control Plane** (API Server, Scheduler, Controller Manager, `etcd`) and one or more **Worker Nodes** (VMs or physical machines running `kubelet` and a container runtime):

```text
                        ┌───────────────────────────────────────┐
                        │           Kubernetes Cluster          │
                        │                                       │
Client ──► Ingress / ──►│  Service (ClusterIP / LoadBalancer)   │
           Port-Forward │         │              │              │
                        │         ▼              ▼              │
                        │   ┌──────────┐   ┌──────────┐         │
                        │   │  Pod 1   │   │  Pod 2   │ ◄── HPA │
                        │   │(Container│   │(Container│         │
                        │   │  :9696)  │   │  :9696)  │         │
                        │   └──────────┘   └──────────┘         │
                        │         ▲              ▲              │
                        │         └── Deployment ┘              │
                        └───────────────────────────────────────┘
```

#### Core Kubernetes Objects
- **Node**: A worker machine (VM, physical server, or Docker container in `kind`) that runs containerized workloads.
- **Pod**: The **smallest deployable computing unit** that Kubernetes creates and manages. A Pod wraps one or more tightly coupled containers sharing networking (IP/ports) and storage volumes.
- **Deployment**: A declarative controller that manages a desired number of identical Pod replicas (`replicas`), handles **rolling updates** without downtime, and automatically recreates failed Pods (**self-healing**).
- **Service**: Provides a stable virtual IP address and DNS name to route traffic across a dynamic set of Pods selected via **label selectors** (`selector: { app: subscription }`).
  - **`ClusterIP`** (default): Internal-only IP reachable inside the cluster (also used for the default `kubernetes` service and internal model servers). Accessed locally via `kubectl port-forward`.
  - **`NodePort`**: Exposes the service on a static port on every Node's IP.
  - **`LoadBalancer`**: Provisions an external cloud load balancer (e.g., AWS ELB/ALB) for public traffic.
  - **`ExternalName`**: Maps a service to an external DNS name.
- **HorizontalPodAutoscaler (HPA)**: Automatically scales the number of Pod replicas in a Deployment up or down based on observed metrics (such as CPU utilization).
- **Ingress**: Manages external HTTP/HTTPS routing (host/path rules, TLS termination) to internal Services.

---

### 4. Local Kubernetes with Kind (`kubectl` & `kind`)
**Kind (Kubernetes in Docker)** runs a full local Kubernetes cluster inside Docker containers—ideal for development and testing without cloud costs:

```bash
# Create a named local cluster
kind create cluster --name mlzoomcamp-2026

# Verify cluster connectivity
kubectl cluster-info --context kind-mlzoomcamp-2026
kubectl get services --context kind-mlzoomcamp-2026
```

#### Loading Local Docker Images into Kind
Kind nodes run inside their own containerd runtime and **cannot automatically see images built in the host Docker daemon**. You must explicitly load local images into the named cluster:
```bash
kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026
```
And in `deployment.yaml`, set `imagePullPolicy: IfNotPresent` so Kubernetes uses the loaded local image instead of attempting to pull it from Docker Hub.

---

### 5. Declarative Configuration: Deployment & Service Manifests

#### Deployment Manifest (`deployment.yaml`)
Defines the container image, resource requests/limits, exposed port, and health checks:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: subscription
spec:
  selector:
    matchLabels:
      app: subscription
  replicas: 1
  template:
    metadata:
      labels:
        app: subscription
    spec:
      containers:
        - name: subscription
          image: zoomcamp-model:2026-hw10
          imagePullPolicy: IfNotPresent
          resources:
            requests:
              memory: "64Mi"
              cpu: "100m"
            limits:
              memory: "256Mi"
              cpu: "500m"
          ports:
            - containerPort: 9696
          readinessProbe:
            httpGet:
              path: /health
              port: 9696
            initialDelaySeconds: 2
            periodSeconds: 5
```
- **Resource Requests (`requests`)**: Guaranteed CPU/memory reserved for the Pod (also required by HPA to calculate `%` CPU utilization).
- **Resource Limits (`limits`)**: Maximum CPU/memory the container is allowed to consume (prevents noisy-neighbor OOM crashes).
- **Readiness Probe (`readinessProbe`)**: Tells Kubernetes when the container has finished loading the ML model and is ready to receive traffic.

#### Service Manifest (`service.yaml`)
Exposes the Deployment internally on port `80`, forwarding traffic to container port `9696` on Pods matching `app: subscription`:
```yaml
apiVersion: v1
kind: Service
metadata:
  name: subscription
spec:
  type: ClusterIP
  selector:
    app: subscription
  ports:
    - port: 80
      targetPort: 9696
```

#### Deploying and Testing via Port-Forwarding
```bash
kubectl apply -f deployment.yaml --context kind-mlzoomcamp-2026
kubectl rollout status deployment/subscription --context kind-mlzoomcamp-2026

kubectl apply -f service.yaml --context kind-mlzoomcamp-2026
kubectl port-forward service/subscription 9696:80 --context kind-mlzoomcamp-2026
```

---

### 6. Horizontal Pod Autoscaling (HPA)
The `autoscaling/v2` **HorizontalPodAutoscaler** scales replicas automatically between `minReplicas` and `maxReplicas` when average CPU utilization crosses the target threshold:

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: subscription-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: subscription
  minReplicas: 1
  maxReplicas: 3
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 20
```

> [!NOTE]
> For HPA to read live CPU metrics, the cluster must have **metrics-server** installed. Without it, `kubectl get hpa` shows `<unknown>/20%` for `TARGETS` until metrics-server is deployed.

---

### 7. Deploying to Production (Amazon EKS)
The exact same Kubernetes manifests (`deployment.yaml`, `service.yaml`, `hpa.yaml`) work in the cloud with minimal changes:
1. Push container images to **Amazon ECR** (and update the `image:` field in `deployment.yaml` to the full ECR URI).
2. Provision a managed cluster using `eksctl` (or Terraform):
   ```bash
   eksctl create cluster -f eks-config.yaml
   ```
3. Switch `kubectl` context to the EKS cluster, apply the manifests, and change the external-facing Service type from `ClusterIP` to `LoadBalancer` (or configure an AWS Load Balancer Ingress).
4. **Always clean up cloud clusters** (`eksctl delete cluster`) when finished to avoid ongoing hourly EKS and EC2 charges.

---

### 8. Essential `kubectl` & `kind` Command Cheat Sheet

| Task | Command |
| --- | --- |
| Create Kind cluster | `kind create cluster --name <name>` |
| Load local Docker image | `kind load docker-image <image:tag> --name <name>` |
| Apply manifest | `kubectl apply -f <file.yaml>` |
| Check pods / services / hpa | `kubectl get pods` / `kubectl get services` / `kubectl get hpa` |
| Watch rollout status | `kubectl rollout status deployment/<name>` |
| Inspect resource details | `kubectl describe pod <pod-name>` |
| View container logs | `kubectl logs <pod-name>` |
| Forward service port locally | `kubectl port-forward service/<name> 9696:80` |
| Delete Kind cluster | `kind delete cluster --name <name>` |

---

## Summary (Module 10)
In Module 10, we learned how to deploy and scale machine learning APIs with Kubernetes:
1. **Serving Patterns**: Understood both two-tier serving (Gateway + TensorFlow Serving over gRPC) and single-tier containerized ML APIs (FastAPI + ONNX / Scikit-Learn).
2. **Kubernetes Primitives**: Mastered **Nodes**, **Pods** (smallest deployable unit), **Deployments** (replicas, rolling updates, readiness probes, resource requests/limits), and **Services** (`ClusterIP`, `NodePort`, `LoadBalancer`).
3. **Local Cluster with Kind**: Created a named local cluster, loaded local Docker images with `kind load docker-image`, deployed the API, and verified live inference through `kubectl port-forward`.
4. **Autoscaling**: Configured `autoscaling/v2` **HorizontalPodAutoscaler (HPA)** with explicit `minReplicas`/`maxReplicas` bounds and CPU utilization targets.
5. **Cloud Portability**: Learned how the same declarative YAML manifests transition seamlessly from local `kind` clusters to managed cloud Kubernetes platforms like Amazon EKS, GKE, or AKS.

---

## Glossary
- **Kubernetes (K8s)**: Open-source container orchestration platform for automating deployment, scaling, and management of containerized applications.
- **Kind (Kubernetes in Docker)**: Tool for running local Kubernetes clusters using Docker containers as cluster nodes.
- **`kubectl`**: Official command-line interface (CLI) for interacting with a Kubernetes cluster's API server.
- **Node**: A worker machine (VM, physical host, or container) in a Kubernetes cluster that runs Pods.
- **Pod**: The smallest deployable computing unit in Kubernetes, encapsulating one or more containers with shared networking and storage.
- **Deployment**: Declarative Kubernetes controller managing Pod replicas, rolling updates, rollbacks, and self-healing.
- **Service**: Stable network abstraction that routes traffic to a set of Pods matched by label selectors.
- **`ClusterIP`**: Default Kubernetes Service type exposing a service only on an internal cluster IP address.
- **`LoadBalancer`**: Kubernetes Service type that provisions an external cloud load balancer to route internet traffic to the service.
- **Readiness Probe**: Health check (`httpGet`, `tcpSocket`, or `exec`) used by Kubernetes to determine when a container is ready to accept network traffic.
- **Resource Requests & Limits**: CPU (`m` = millicores) and memory (`Mi`/`Gi`) reservations and upper caps assigned to containers for scheduling, stability, and autoscaling.
- **HorizontalPodAutoscaler (HPA)**: Kubernetes controller that automatically adjusts the number of Pod replicas based on observed CPU, memory, or custom metrics.
- **TensorFlow Serving**: High-performance serving system for TensorFlow `SavedModel` artifacts exposing gRPC and REST endpoints.
- **gRPC**: High-performance RPC framework using HTTP/2 and Protocol Buffers (Protobuf) for low-latency inter-service communication.
- **Amazon EKS (Elastic Kubernetes Service)**: Managed Kubernetes control plane service on AWS.
