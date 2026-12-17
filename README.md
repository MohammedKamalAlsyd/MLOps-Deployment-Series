# Machine Learning Deployment Series — Hands-On MLOps

> **By Mohamed Kamal** — A practical YouTube & GitHub series demonstrating **10–12 real-world production architectures** for deploying Machine Learning, Transformer, and LLM models in the cloud.

Instead of teaching MLOps backwards with weeks of theory, this series starts at **Deployment First**. Each folder is organized cleanly by **architecture name** (no rigid numbering, so new patterns drop right in) and includes runnable code, architecture diagrams, and step-by-step instructions.

---

## Deployment Patterns Roadmap

| Architecture | Core Stack | Folder | Status |
| :--- | :--- | :--- | :---: |
| **Kubernetes Transformer / LLM Serving** | HuggingFace (`Flan-T5` / `Qwen`) · FastAPI · Thin Docker · **S3 + InitContainer** · **Amazon EKS** · NLB | [`AWS EKS Deployment/`](./AWS%20EKS%20Deployment/) | ✅ Ready |
| **Serverless ML Inference** | **AWS Lambda** · API Gateway HTTP API · IAM Roles · Amazon S3 | [`aws-lambda-api-gateway/`](./aws-lambda-api-gateway/) | ✅ Ready |
| **Infrastructure as Code (Python)** | **Pulumi** → Automated S3 + IAM + Lambda + API Gateway in 1 command | [`pulumi-iac-serverless/`](./pulumi-iac-serverless/) | ✅ Ready |
| **Serverless Containers** | **AWS ECS Fargate** + Application Load Balancer | `aws-ecs-fargate/` | 🔜 Planned |
| **Managed ML Hosting** | **Amazon SageMaker** Real-Time Inference Endpoints | `aws-sagemaker-endpoint/` | 🔜 Planned |
| **Zero-Ops Container Hosting** | **AWS App Runner** / Google Cloud Run | `cloud-run-apprunner/` | 🔜 Planned |
| **High-Throughput LLM Engine** | **vLLM** on EKS GPU Nodes (PagedAttention + Continuous Batching) | `vllm-gpu-eks/` | 🔜 Planned |
| **ML-Native Packaging** | **BentoML** (Adaptive Batching + OCI Containers) | `bentoml-serving/` | 🔜 Planned |
| **Multi-Framework GPU Serving** | **NVIDIA Triton Inference Server** + ONNX Runtime | `triton-onnx-serving/` | 🔜 Planned |
| **Distributed Serving** | **Ray Serve** (Autoscaling & Multi-Model Pipelines) | `ray-serve-cluster/` | 🔜 Planned |
| **Progressive Delivery** | Kubernetes **HPA + Canary / Blue-Green Rollouts** | `k8s-canary-hpa/` | 🔜 Planned |
| **Automated MLOps CI/CD** | **GitHub Actions** → Build Thin Image, Push ECR, Deploy | `github-actions-mlops/` | 🔜 Planned |

---

## Repository Layout

```text
Deployment/
├── README.md                     # Series index & roadmap (this file)
├── .gitignore                    # Ignores video assets, large model weights, .venv & secrets
├── AWS EKS Deployment/           # Real HuggingFace Transformer / LLM on Amazon EKS (decoupled S3 weights)
├── aws-lambda-api-gateway/       # Stateless Serverless ML API with AWS Lambda + API Gateway
├── pulumi-iac-serverless/        # 1-Command Infrastructure as Code with Pulumi (Python)
└── iam/                          # Optional least-privilege AWS IAM practice policy
```

---

## Prerequisites

- **Python 3.11+** (`pip` or [`uv`](https://docs.astral.sh/uv/))
- **AWS CLI v2** configured (`aws configure` → verify with `aws sts get-caller-identity`)
- **Docker Desktop** (for containerized deployments)
- **`kubectl`** (for Kubernetes / Amazon EKS)
- **Pulumi CLI** (for IaC automation)

---

## Quick Start

```bash
git clone https://github.com/MohammedKamalAlsyd/MLOps-Deployment-Series.git
cd "MLOps-Deployment-Series/AWS EKS Deployment"
```

Follow the step-by-step guide inside [`AWS EKS Deployment/README.md`](./AWS%20EKS%20Deployment/README.md).
