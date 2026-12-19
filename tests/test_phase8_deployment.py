"""Comprehensive automated test suite for Phase 8 Model Deployment and Inference Runtime."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
import time
import urllib.request

import pytest
import torch

from brainstine import (
    BrainstineConfig,
    BrainstineDeploymentServer,
    BrainstineInferenceEngine,
    BrainstineLM,
    BrainstineTokenizer,
    CheckpointCompatibilityError,
    InferenceEngineError,
    run_deployment_server,
    save_checkpoint,
    verify_checkpoint_integrity,
)


@pytest.fixture
def tmp_deployment_fixture(tmp_path: Path):
    """Create a tiny trained checkpoint, tokenizer, and config for deployment testing."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = BrainstineConfig.tiny_debug(vocab_size=260)
    model = BrainstineLM(config)
    tokenizer = BrainstineTokenizer(vocab_size=260, byte_fallback=True)

    # Save checkpoint
    pt_path = save_checkpoint(
        checkpoint_dir=ckpt_dir,
        model=model,
        step=10,
        epoch=1,
        metrics={"val_loss": 3.5},
        tokenizer_metadata={"vocab_size": 260, "byte_fallback": True},
        name="brainstine_test_deploy",
    )
    tok_path = ckpt_dir / "tokenizer.json"
    tokenizer.save(tok_path)

    return {
        "checkpoint_dir": ckpt_dir,
        "checkpoint_path": pt_path,
        "tokenizer_path": tok_path,
        "config": config,
        "model": model,
        "tokenizer": tokenizer,
    }


def test_valid_checkpoint_loading_and_integrity(tmp_deployment_fixture):
    ckpt_path = tmp_deployment_fixture["checkpoint_path"]
    report = verify_checkpoint_integrity(ckpt_path)
    assert report["valid"] is True
    assert report["step"] == 10
    assert report["vocab_size"] == 260

    engine = BrainstineInferenceEngine(
        checkpoint_path=ckpt_path,
        tokenizer_path=tmp_deployment_fixture["tokenizer_path"],
        device="cpu",
    )
    assert engine.is_ready is True
    assert engine.model.num_parameters > 0
    readiness = engine.get_readiness_report()
    assert readiness["status"] == "ready"
    assert readiness["model_loaded"] is True
    assert readiness["step"] == 10


def test_reject_invalid_or_missing_checkpoint(tmp_path):
    missing_path = tmp_path / "nonexistent.pt"
    with pytest.raises(FileNotFoundError):
        verify_checkpoint_integrity(missing_path)

    with pytest.raises(FileNotFoundError):
        BrainstineInferenceEngine(missing_path)

    # Corrupt checkpoint file
    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_text("not a pytorch tensor payload", encoding="utf-8")
    with pytest.raises(Exception):
        verify_checkpoint_integrity(corrupt_path)


def test_tokenizer_and_model_compatibility(tmp_deployment_fixture):
    ckpt_path = tmp_deployment_fixture["checkpoint_path"]
    engine = BrainstineInferenceEngine(ckpt_path, device="cpu")
    assert engine.tokenizer.vocab_size == 260
    assert engine.config.vocab_size == 260


def test_generate_response_and_parameters(tmp_deployment_fixture):
    ckpt_path = tmp_deployment_fixture["checkpoint_path"]
    engine = BrainstineInferenceEngine(ckpt_path, device="cpu")

    res = engine.generate(
        prompt="Hello Brainstine",
        max_new_tokens=8,
        temperature=0.7,
        top_k=20,
        top_p=0.9,
    )
    assert res["status"] == "success"
    assert "text" in res
    assert res["tokens_generated"] >= 0
    assert res["latency_ms"] >= 0.0


def test_empty_and_invalid_requests(tmp_deployment_fixture):
    engine = BrainstineInferenceEngine(tmp_deployment_fixture["checkpoint_path"], device="cpu")

    with pytest.raises(InferenceEngineError):
        engine.generate("")

    with pytest.raises(InferenceEngineError):
        engine.generate("   ")

    with pytest.raises(InferenceEngineError):
        engine.generate("test", max_new_tokens=0)

    with pytest.raises(InferenceEngineError):
        engine.generate("test", temperature=-1.0)


def test_long_inputs_and_prompt_limit(tmp_deployment_fixture):
    engine = BrainstineInferenceEngine(
        tmp_deployment_fixture["checkpoint_path"],
        device="cpu",
        max_prompt_chars=20,
    )
    with pytest.raises(InferenceEngineError):
        engine.generate("This prompt is way longer than twenty characters.")


def test_cpu_inference(tmp_deployment_fixture):
    engine = BrainstineInferenceEngine(tmp_deployment_fixture["checkpoint_path"], device="cpu")
    res = engine.generate("CPU test", max_new_tokens=4)
    assert res["status"] == "success"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_inference_smoke(tmp_deployment_fixture):
    engine = BrainstineInferenceEngine(tmp_deployment_fixture["checkpoint_path"], device="cuda")
    res = engine.generate("GPU smoke test", max_new_tokens=4)
    assert res["status"] == "success"


def test_server_readiness_and_endpoints(tmp_deployment_fixture):
    ckpt_path = tmp_deployment_fixture["checkpoint_path"]
    tok_path = tmp_deployment_fixture["tokenizer_path"]

    # Find free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = run_deployment_server(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        host="127.0.0.1",
        port=port,
        device="cpu",
    )

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.5)

    base_url = f"http://127.0.0.1:{port}"

    try:
        # Test /health
        req = urllib.request.urlopen(f"{base_url}/health", timeout=3)
        assert req.status == 200
        data = json.loads(req.read().decode("utf-8"))
        assert data["status"] == "healthy"

        # Test /readiness
        req = urllib.request.urlopen(f"{base_url}/readiness", timeout=3)
        assert req.status == 200
        data = json.loads(req.read().decode("utf-8"))
        assert data["status"] == "ready"
        assert data["model_loaded"] is True

        # Test /v1/models
        req = urllib.request.urlopen(f"{base_url}/v1/models", timeout=3)
        assert req.status == 200
        data = json.loads(req.read().decode("utf-8"))
        assert data["model_name"] == "brainstine-decoder-lm"

        # Test POST /v1/generate
        payload = json.dumps({"prompt": "Hello API", "max_new_tokens": 4}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            res_data = json.loads(resp.read().decode("utf-8"))
            assert res_data["status"] == "success"
            assert "text" in res_data

        # Test POST /v1/chat
        chat_payload = json.dumps({
            "messages": [{"role": "user", "content": "Explain AI"}],
            "max_new_tokens": 4,
        }).encode("utf-8")
        req_chat = urllib.request.Request(
            f"{base_url}/v1/chat",
            data=chat_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_chat, timeout=5) as resp:
            assert resp.status == 200
            chat_data = json.loads(resp.read().decode("utf-8"))
            assert chat_data["status"] == "success"
            assert "reply" in chat_data

        # Test invalid JSON / bad request
        bad_req = urllib.request.Request(
            f"{base_url}/v1/generate",
            data=b"",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=3)
        assert exc_info.value.code == 400

    finally:
        server.shutdown()
        server.server_close()


def test_server_restart_and_checkpoint_restoration(tmp_deployment_fixture):
    ckpt_path = tmp_deployment_fixture["checkpoint_path"]
    
    # Instance 1
    engine1 = BrainstineInferenceEngine(ckpt_path, device="cpu")
    rep1 = engine1.get_readiness_report()

    # Instance 2 (restart simulation)
    engine2 = BrainstineInferenceEngine(ckpt_path, device="cpu")
    rep2 = engine2.get_readiness_report()

    assert rep1["step"] == rep2["step"]
    assert rep1["parameter_count"] == rep2["parameter_count"]
    assert rep1["vocab_size"] == rep2["vocab_size"]
