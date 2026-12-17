"""
FastAPI Transformer / LLM Inference Service (Decoupled Weights — Ready for Amazon EKS)
======================================================================================
Notice: This container image contains ZERO model weights!
  - On Amazon EKS: a Kubernetes InitContainer syncs model weights from Amazon S3 into
    `/models` (shared emptyDir or EFS/S3 CSI volume), and this app mounts `/models` read-only.
  - On your laptop: point `MODEL_DIR=./local_model/flan-t5-small` OR leave `MODEL_DIR`
    unset to load `MODEL_ID` directly from HuggingFace Hub cache.

Public Endpoints:
  GET  /health    -> Startup & readiness probe (returns 503 until weights finish loading)
  GET  /generate  -> Browser-friendly inference test (?prompt=...)
  POST /generate  -> Production JSON inference endpoint (Swagger UI at /docs)
"""
from __future__ import annotations

import os
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "google/flan-t5-small").strip()
MODEL_DIR = os.getenv("MODEL_DIR", "").strip()
# "auto" (detect from model config), "seq2seq" (Flan-T5), or "causal" (Qwen/Llama)
MODEL_TASK = os.getenv("MODEL_TASK", "auto").strip().lower()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STATE: dict = {
    "ready": False,
    "tokenizer": None,
    "model": None,
    "model_task": MODEL_TASK,
    "model_source": "",
    "load_seconds": 0.0,
}


def _resolve_model_source() -> tuple[str, str]:
    """Prefer mounted local volume (from K8s InitContainer / S3), else HuggingFace Hub."""
    if MODEL_DIR and Path(MODEL_DIR).exists() and any(Path(MODEL_DIR).iterdir()):
        return MODEL_DIR, f"mounted-volume:{MODEL_DIR}"
    return MODEL_ID, f"huggingface-hub:{MODEL_ID}"


def _resolve_model_task(source_path: str) -> str:
    """Resolve 'auto' from HuggingFace config, or validate explicit 'seq2seq'/'causal'."""
    if MODEL_TASK in {"seq2seq", "causal"}:
        return MODEL_TASK
    if MODEL_TASK != "auto":
        raise ValueError(f"Unsupported MODEL_TASK '{MODEL_TASK}'. Use 'auto', 'seq2seq', or 'causal'.")
    config = AutoConfig.from_pretrained(source_path)
    return "seq2seq" if getattr(config, "is_encoder_decoder", False) else "causal"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t0 = time.perf_counter()
    source_path, source_label = _resolve_model_source()
    resolved_task = _resolve_model_task(source_path)
    tokenizer = AutoTokenizer.from_pretrained(source_path)

    if resolved_task == "causal":
        model = AutoModelForCausalLM.from_pretrained(source_path)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(source_path)

    model.to(DEVICE)
    model.eval()

    STATE["tokenizer"] = tokenizer
    STATE["model"] = model
    STATE["model_task"] = resolved_task
    STATE["model_source"] = source_label
    STATE["load_seconds"] = round(time.perf_counter() - t0, 2)
    STATE["ready"] = True
    yield
    STATE["ready"] = False


app = FastAPI(
    title="Transformer LLM Inference API (Amazon EKS)",
    description="Decoupled Transformer serving on Kubernetes — thin code-only Docker image + S3/InitContainer weights.",
    lifespan=lifespan,
)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        "Summarize in one sentence: Amazon EKS runs managed Kubernetes clusters across multiple availability zones for resilient ML inference.",
        min_length=1,
        max_length=2000,
    )
    max_new_tokens: int = Field(64, ge=8, le=256)


def _run_inference(prompt: str, max_new_tokens: int) -> dict:
    if not STATE["ready"]:
        raise HTTPException(status_code=503, detail="Model is still loading into memory.")

    t0 = time.perf_counter()
    tokenizer = STATE["tokenizer"]
    model = STATE["model"]
    task = STATE["model_task"]

    formatted_prompt = prompt
    if task == "causal" and getattr(tokenizer, "chat_template", None):
        formatted_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    generate_kwargs = {"max_new_tokens": max_new_tokens}
    if task == "causal" and tokenizer.pad_token_id is not None:
        generate_kwargs["pad_token_id"] = tokenizer.pad_token_id

    with torch.inference_mode():
        outputs = model.generate(**inputs, **generate_kwargs)

    if task == "causal":
        new_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    else:
        text = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "prompt": prompt,
        "generated_text": text,
        "latency_ms": latency_ms,
        "model_id": MODEL_ID,
        "model_task": task,
        "model_source": STATE["model_source"],
        "device": DEVICE,
        "served_by_pod": socket.gethostname(),
    }


@app.get("/health")
def health():
    if not STATE["ready"]:
        raise HTTPException(status_code=503, detail="Loading Transformer weights...")
    return {
        "status": "healthy",
        "model_id": MODEL_ID,
        "model_task": STATE["model_task"],
        "model_source": STATE["model_source"],
        "device": DEVICE,
        "load_seconds": STATE["load_seconds"],
        "pod": socket.gethostname(),
    }


@app.get("/generate")
def generate_get(
    prompt: str = "Translate English to Arabic: Machine learning deployment on Kubernetes is powerful.",
    max_new_tokens: int = 64,
):
    return _run_inference(prompt, max_new_tokens)


@app.post("/generate")
def generate_post(req: GenerateRequest):
    return _run_inference(req.prompt, req.max_new_tokens)
