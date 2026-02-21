# backend/server.py
import os
import time
from typing import Any, Dict, List, Optional

import mlflow
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

# =========================
# Config
# =========================
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://127.0.0.1:11434/api/chat")

# If AGENT_API_KEY is set, we enforce it via `X-API-Key` header.
API_KEY = os.getenv("AGENT_API_KEY", "")

# MLflow (local by default)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "physics-assistant")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

app = FastAPI()


# =========================
# Request model
# =========================
class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]
    model: str = Field(default="phi3:mini")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    num_predict: int = Field(default=128, ge=1, le=2048)

    # Keep non-streaming for now (simpler metrics + MLflow)
    stream: bool = False

    # Return metrics in API response?
    include_metrics: bool = True


# =========================
# Helpers
# =========================
def _ns_to_s(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)) and x:
        return x / 1e9
    return None


def extract_ollama_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ollama returns token/time fields typically as top-level keys.
    Durations are usually in nanoseconds.
    """
    total_ns = data.get("total_duration")
    load_ns = data.get("load_duration")
    prompt_eval_ns = data.get("prompt_eval_duration")
    eval_ns = data.get("eval_duration")

    prompt_tokens = data.get("prompt_eval_count")
    gen_tokens = data.get("eval_count")

    total_s = _ns_to_s(total_ns)
    load_s = _ns_to_s(load_ns)
    prompt_eval_s = _ns_to_s(prompt_eval_ns)
    eval_s = _ns_to_s(eval_ns)

    tps = None
    if isinstance(gen_tokens, (int, float)) and eval_s and eval_s > 0:
        tps = gen_tokens / eval_s

    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "total_seconds": total_s,
        "load_seconds": load_s,
        "prompt_eval_seconds": prompt_eval_s,
        "eval_seconds": eval_s,
        "tokens_per_second": tps,
    }


def ollama_healthcheck() -> bool:
    """
    Ollama base URL returns: 'Ollama is running' when alive.
    """
    try:
        base = OLLAMA_CHAT_URL.replace("/api/chat", "")
        r = requests.get(base, timeout=3)
        return (r.status_code == 200) and ("Ollama is running" in r.text)
    except Exception:
        return False


# =========================
# Endpoints
# =========================
@app.get("/health")
def health():
    return {
        "status_ok": True,
        "ollama_ok": ollama_healthcheck(),
        "ollama_url": OLLAMA_CHAT_URL,
        "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
        "mlflow_experiment": MLFLOW_EXPERIMENT,
    }


@app.post("/chat")
def chat(
    request: ChatRequest,
    x_api_key: str = Header(default=""),
    x_session_id: str = Header(default=""),  # optional, from frontend for grouping
):
    # --- Auth (optional) ---
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # We are NOT doing any regex scope filtering here.
    # Scope is enforced by your system prompt in `messages`.

    payload = {
        "model": request.model,
        "messages": request.messages,
        "stream": False,  # keep false for MLflow-friendly metrics
        "options": {
            "temperature": request.temperature,
            "top_p": request.top_p,
            "num_predict": request.num_predict,
        },
    }

    t0 = time.time()
    try:
        r = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=300)
        # If Ollama errors, capture body for debugging
        if r.status_code != 200:
            raise HTTPException(
                status_code=500,
                detail=f"Ollama HTTP {r.status_code}: {r.text[:500]}",
            )
        data = r.json()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama request failed: {e}")

    wall_seconds = time.time() - t0

    # --- Extract answer ---
    message = data.get("message") or {}
    answer = message.get("content", "") or ""

    # --- Metrics ---
    metrics = extract_ollama_metrics(data)

    # --- MLflow logging (one run per request) ---
    run_name = f"chat_{x_session_id}" if x_session_id else "chat"
    try:
        with mlflow.start_run(run_name=run_name):
            # Tags
            mlflow.set_tag("ollama_url", OLLAMA_CHAT_URL)
            if x_session_id:
                mlflow.set_tag("session_id", x_session_id)

            # Params
            mlflow.log_param("model", request.model)
            mlflow.log_param("temperature", request.temperature)
            mlflow.log_param("top_p", request.top_p)
            mlflow.log_param("num_predict", request.num_predict)

            # Metrics
            if metrics.get("prompt_tokens") is not None:
                mlflow.log_metric("prompt_tokens", float(metrics["prompt_tokens"]))
            if metrics.get("generated_tokens") is not None:
                mlflow.log_metric("generated_tokens", float(metrics["generated_tokens"]))
            if metrics.get("total_seconds") is not None:
                mlflow.log_metric("total_seconds", float(metrics["total_seconds"]))
            if metrics.get("eval_seconds") is not None:
                mlflow.log_metric("eval_seconds", float(metrics["eval_seconds"]))
            if metrics.get("tokens_per_second") is not None:
                mlflow.log_metric("tokens_per_second", float(metrics["tokens_per_second"]))

            mlflow.log_metric("wall_seconds", float(wall_seconds))
    except Exception:
        # If MLflow fails, don't break user response
        pass

    resp = {"answer": answer, "blocked": False}
    resp["metrics"] = metrics if request.include_metrics else None
    return resp