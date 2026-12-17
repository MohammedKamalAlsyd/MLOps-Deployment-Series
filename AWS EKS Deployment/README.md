# Deploying a Real Transformer LLM on Amazon EKS (Zero Weights in Docker)

This guide deploys a real Hugging Face Transformer model (**`google/flan-t5-small`**, easily swappable to larger Seq2Seq or Causal LLMs) on **Amazon EKS** using a real-world production pattern:

**Decoupled Weights in Amazon S3 + Thin Code-Only Docker Image (ECR) + Kubernetes InitContainer → Multi-AZ EKS Pods → Public AWS NLB**

---

## Why We NEVER Bake Transformer / LLM Weights Into the Docker Image

Copying a `.pkl` or a multi-GB Transformer checkpoint into a `Dockerfile` is a classic production anti-pattern:
- **Massive Image Bloat:** Images jump from ~400 MB to 5–20 GB → slow `docker build`, slow `docker push` to ECR, and painfully slow Pod cold-starts.
- **Coupled Lifecycles:** Updating a fine-tuned model checkpoint forces rebuilding and redeploying the entire code container.
- **Poor LLM Scalability:** Doesn't scale when moving to 7B–70B models.

### Production Solutions for Transformer / LLM Weights on Kubernetes

| Pattern | How Weights Reach the Pod | Best For |
| :--- | :--- | :--- |
| **1. InitContainer + S3 Sync → `emptyDir`** *(Implemented Here)* | Lightweight `aws-cli` InitContainer syncs S3 weights into `/models` before FastAPI starts | Models up to ~2–4 GB; works out of the box on **any** EKS cluster with zero extra storage setup |
| **2. Mountpoint for Amazon S3 CSI / Amazon EFS (RWX PVC)** | All Pods mount the exact same shared S3/EFS volume simultaneously | Large LLMs (7B–70B+) & rapid horizontal scaling without duplicate downloads |
| **3. Dedicated LLM Engines (`vLLM` / `TGI` / `Triton`)** | GPU node group + PagedAttention + continuous batching loading from S3/PVC | High-throughput production LLM traffic |

---

## Architecture Overview (Start Red → Build Step-by-Step → End 100% Green)

### Target Blueprint (Step 0 — Before Starting)
![EKS Transformer Blueprint](./docs/step_00_blueprint_all_red.png)

### Final Live Production State (Step 5 — All Components Green)
![EKS Transformer Live Architecture](./docs/step_05_live_nlb_all_green.png)

### How Amazon EKS Works (VPC → Subnets → Control Plane → Pods)

1. **AWS VPC (`10.0.0.0/16`) + Internet Gateway (IGW):** Isolated private cloud network split across **2 Availability Zones** (`us-east-1a`, `us-east-1b`).
2. **Public Subnets (`10.0.1.0/24`, `10.0.2.0/24`):**
   - **AWS Network Load Balancer (NLB):** Public entry point on Port `80` distributing requests across ready Pods.
   - **NAT Gateway:** Gives Private Worker Nodes secure outbound internet/AWS access to pull ECR images and S3 weights without public IPs.
3. **Private Subnets (EKS Data Plane — Worker Nodes):**
   - Managed EC2 nodes run `kubelet`, `kube-proxy`, and `containerd`, with an **IAM Node Role** granting ECR Pull + `s3:GetObject`.
   - Inside each Pod, **`initContainer` (`model-loader`)** syncs `flan-t5-small` from S3 into `/models` (`emptyDir`), then **`transformer-api` (FastAPI)** mounts `/models` **read-only** on Port `8000`.
4. **Amazon EKS Control Plane (AWS-Managed):**
   - Runs **API Server**, **etcd**, **Scheduler**, and **Controllers** across AZs to maintain `replicas: 2`, monitor `startupProbe`/`readinessProbe` on `/health`, and auto-heal failed Pods.

---

## Folder Contents

```text
AWS EKS Deployment/
├── README.md                          # Step-by-step guide (this file)
├── download_and_upload_model.py       # Step 1: Download HuggingFace weights & upload to Amazon S3
├── app.py                             # FastAPI server (/health, GET & POST /generate) — supports Seq2Seq & Causal LLMs
├── requirements.txt                   # Thin runtime dependencies
├── Dockerfile                         # Step 2: Code-only thin container (ZERO model weights copied inside!)
├── k8s/
│   └── eks_deployment.yaml            # Steps 4–5: InitContainer + Transformer Deployment + Startup/Readiness Probes + NLB
└── docs/                              # Progressive architecture diagrams
```

---

## Step 1 — Upload Transformer Weights to Amazon S3 (Decoupled Storage)

```powershell
cd "AWS EKS Deployment"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

# 1. Create a globally unique S3 bucket
$MODEL_BUCKET = "mlops-transformer-weights-2026"
aws s3 mb "s3://$MODEL_BUCKET" --region us-east-1

# 2. Download `google/flan-t5-small` from HuggingFace & sync to Amazon S3
python download_and_upload_model.py --s3-bucket $MODEL_BUCKET
```

### Quick Local Verification (Before Docker)
```powershell
$env:MODEL_DIR = ".\local_model\flan-t5-small"
uvicorn app:app --reload --port 8000
```
Open:
- `http://127.0.0.1:8000/health` *(verify `"model_source": "mounted-volume:..."`)*
- `http://127.0.0.1:8000/generate?prompt=Summarize+why+Kubernetes+is+great+for+ML+deployment.`
- Swagger UI: `http://127.0.0.1:8000/docs`

Stop with `Ctrl+C`.

---

## Step 2 — Build Thin Docker Image (NO Weights Inside!) & Push to Amazon ECR

Notice [`Dockerfile`](./Dockerfile) copies **only `app.py`**—never the model folder. You can test the thin container locally by mounting your local weights at runtime via `-v`:

```powershell
# Build thin code-only image
docker build -t transformer-api:v1 .

# Test locally by mounting weights at runtime (just like Kubernetes does!)
docker run --rm -p 8000:8000 -v "${PWD}\local_model\flan-t5-small:/models:ro" transformer-api:v1
```

Once verified locally (`Ctrl+C` to stop), push the thin image to **Amazon ECR**:

```powershell
$AWS_REGION     = "us-east-1"
$AWS_ACCOUNT_ID = aws sts get-caller-identity --query Account --output text
$ECR_HOST       = "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
$ECR_URI        = "$ECR_HOST/transformer-api:v1"

aws ecr create-repository --repository-name transformer-api --region $AWS_REGION
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ECR_HOST
docker tag transformer-api:v1 $ECR_URI
docker push $ECR_URI
Write-Output "ECR Image URI: $ECR_URI"
```

---

## Step 3 — Verify VPC, Subnets, IAM & Amazon EKS Cluster

Ensure your EKS Cluster (with Managed Worker Nodes across 2 AZs or EKS Auto Mode) is active and grant Pod S3 read access:
- **Standard Managed Node Groups:** Attach `AmazonEC2ContainerRegistryReadOnly` + `AmazonS3ReadOnlyAccess` to your **EKS Node IAM Role**.
- **EKS Auto Mode (recommended):** EKS Auto Mode blocks EC2 IMDSv2 from inside Pods by default (hop limit = 1) and uses **EKS Pod Identity** (`pods.eks.amazonaws.com`):
  1. Create an IAM Role (e.g., `EKSModelLoaderS3Role`) trusting `pods.eks.amazonaws.com` (`sts:AssumeRole`, `sts:TagSession`) with `AmazonS3ReadOnlyAccess`.
  2. Attach it to the `default` ServiceAccount so `initContainers[0]` (`model-loader`) can pull weights from S3:
     ```powershell
     aws eks create-pod-identity-association `
       --cluster-name <YOUR-EKS-CLUSTER-NAME> `
       --namespace default `
       --service-account default `
       --role-arn arn:aws:iam::<AWS_ACCOUNT_ID>:role/EKSModelLoaderS3Role `
       --region us-east-1
     ```

Connect `kubectl`:
```powershell
aws eks update-kubeconfig --region us-east-1 --name <YOUR-EKS-CLUSTER-NAME>
kubectl get nodes
```

---

## Step 4 — Deploy InitContainer + Transformer Pods to Amazon EKS

1. Open [`k8s/eks_deployment.yaml`](./k8s/eks_deployment.yaml) and update:
   - `<YOUR_S3_BUCKET>` in `initContainers[0]` (`aws s3 sync s3://<YOUR_S3_BUCKET>/models/flan-t5-small /models`)
   - `<AWS_ACCOUNT_ID>` in `containers[0].image` (`$ECR_URI`)
2. Apply the manifest and watch `Init:0/1` → `PodInitializing` → `1/1 Running`:
   ```powershell
   kubectl apply -f k8s/eks_deployment.yaml
   kubectl get pods -w
   ```
3. Inspect the InitContainer logs to show viewers the weights syncing live from S3:
   ```powershell
   kubectl logs -l app=transformer-api -c model-loader
   ```

---

## Step 5 — Expose Public AWS NLB & Test Live Transformer Inference

Check your LoadBalancer external hostname:
```powershell
kubectl get svc transformer-svc -w
```

Once `EXTERNAL-IP` appears and the AWS NLB becomes **Active** (~2 minutes), test live in your browser or PowerShell:
- `http://<EXTERNAL-IP>/health`
- `http://<EXTERNAL-IP>/generate?prompt=Translate+English+to+French:+Machine+learning+in+production+is+awesome.`

> [!NOTE]
> `google/flan-t5-small` is an 80M-parameter **Seq2Seq** demo model meant to verify the EKS pipeline quickly on CPU. It expects task-prefixed prompts (e.g., `Summarize: ...`, `Translate English to French: ...`) and may echo open-ended questions like `"what is transformer architecture"`.

Or send a `POST /generate` request:
```powershell
Invoke-RestMethod -Method Post -Uri "http://<EXTERNAL-IP>/generate" `
  -ContentType "application/json" `
  -Body '{"prompt": "Translate to French: Machine learning in production is awesome.", "max_new_tokens": 48}'
```

---

## Swapping Models & Changing Task Types (`seq2seq` / `causal` / `auto`)

`app.py` reads `MODEL_TASK` (defaults to `auto`, which inspects the model's Hugging Face `config.json` to pick `seq2seq` or `causal` automatically, and applies chat templates for causal instruct models).

To switch from `google/flan-t5-small` to a smarter conversational model such as `Qwen/Qwen2.5-0.5B-Instruct`:

1. **Upload the new weights to S3:**
   ```powershell
   python download_and_upload_model.py --model-id Qwen/Qwen2.5-0.5B-Instruct --s3-bucket $MODEL_BUCKET --s3-prefix models/qwen2.5-0.5b
   ```
2. **Test locally:**
   ```powershell
   $env:MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
   $env:MODEL_TASK = "causal"   # or "auto"
   $env:MODEL_DIR = ".\local_model\qwen2.5-0.5b"
   uvicorn app:app --port 8000
   ```
3. **Update [`k8s/eks_deployment.yaml`](./k8s/eks_deployment.yaml):**
   - Update the `aws s3 sync` prefix in `initContainers[0]` to `models/qwen2.5-0.5b`.
   - Set `MODEL_ID` to `"Qwen/Qwen2.5-0.5B-Instruct"` and `MODEL_TASK` to `"causal"` (or `"auto"`).
   - Increase `resources.limits.memory` (e.g., `3Gi`–`4Gi` for `0.5B` models on CPU).

---

## Cleanup (Avoid Ongoing AWS Charges)

```powershell
kubectl delete -f k8s/eks_deployment.yaml
```
*(Remember to delete your EKS Cluster and NAT Gateway in AWS Console when done.)*
