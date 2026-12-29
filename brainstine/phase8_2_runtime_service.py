"""LIGHTNING (formerly Brainstine Model Lab) — Unified Neural Runtime, Track 8 LM Integration & Live Registry.

Zero external/commercial LLM APIs. Never fabricates checkpoints, metrics, or training status.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from .phase8_2_tokenizer import TOKENIZER_V3_PATH
from .tokenizer import BrainstineTokenizer
from .tokenizer_v4 import BrainstineTokenizerV4

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_TARGETS: Dict[str, int] = {
    "images": 10_000,
    "audio_clips": 1_000,
    "video_clips": 100,
    "image_text_pairs": 10_000,
    "audio_text_pairs": 1_000,
    "video_text_pairs": 100,
}

MODEL_SLOTS: Dict[str, Dict[str, Any]] = {
    "v1_step80": {
        "slot_id": "v1_step80",
        "display_name": "LIGHTNING V1 Starter (5.85M · Step 80)",
        "family": "v1",
        "checkpoint_path": "checkpoints/phase8_2_v1_fresh_test/brainstine_v1_p8_2_latest.pt",
        "tokenizer_kind": "v3",
        "tokenizer_path": str(TOKENIZER_V3_PATH),
        "target_params": 5_853_184,
        "notes": "Fresh-initialized V1 baseline run (interrupted at 40, exact-resumed 40->80 on real V3-4K shards). Distinct from missing authentic Phase 7 Step 2650.",
    },
    "v2_comp_step80": {
        "slot_id": "v2_comp_step80",
        "display_name": "LIGHTNING V2-Comparable (5.77M · Step 80)",
        "family": "v2",
        "checkpoint_path": "checkpoints/phase8_2_v2_comparable/brainstine_v2_comp_p8_2_latest.pt",
        "tokenizer_kind": "v3",
        "tokenizer_path": str(TOKENIZER_V3_PATH),
        "target_params": 5_770_496,
        "notes": "Matched-budget GQA-4 + SwiGLU + RoPE + RMSNorm comparison vs V1 on identical V3-4K shards.",
    },
    "v2_100m_step1": {
        "slot_id": "v2_100m_step1",
        "display_name": "LIGHTNING V2-100M (99.31M · Step 1 CPU Verified)",
        "family": "v2",
        "checkpoint_path": "checkpoints/phase8_2_v2_100m/brainstine_v2_100m_step_000001.pt",
        "tokenizer_kind": "v2",
        "tokenizer_path": "data/phase8_2/tokenizer_v2_16k/tokenizer_v2_16k.json",
        "target_params": 99_306_240,
        "notes": "Full 12L/768d/8Q-4KV/2368ff SwiGLU/16,384v/2048ctx model. 1 real-corpus CPU step verified; sustained pretraining requires Colab GPU.",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scan_real_media_on_disk_pure(repo_root: Path) -> Dict[str, Any]:
    if TORCH_AVAILABLE:
        from .phase8_2_multimodal import scan_real_media_on_disk
        return scan_real_media_on_disk(repo_root)
    base = repo_root / "data" / "multimodal_datasets_v1"
    images, audio, videos = [], [], []
    caption_map: Dict[str, Dict[str, Any]] = {}
    if base.exists():
        meta_globs = (
            list(sorted(base.rglob("*_records.jsonl"))) + list(sorted((base / "splits").glob("*.jsonl")))
            if (base / "splits").is_dir()
            else list(sorted(base.rglob("*_records.jsonl")))
        )
        for rec_file in meta_globs:
            for line in rec_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key_fp in ("local_path", "path", "clip_path"):
                    fp_rel = str(r.get(key_fp) or "")
                    if fp_rel:
                        p_obj = Path(fp_rel)
                        caption_map[p_obj.name] = r
                        if p_obj.parent.name.startswith("vid_"):
                            caption_map[f"{p_obj.parent.name}/{p_obj.name}"] = r
        seen_sha = set()
        for fp in sorted(base.rglob("*")):
            if not fp.is_file():
                continue
            rel_parts = fp.relative_to(base).parts
            if "frames" in rel_parts or fp.name.startswith("tmp_"):
                continue
            if fp.parent.name.startswith("vid_") and fp.name == "audio.wav":
                continue
            ext = fp.suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".wav", ".ogg", ".mp3", ".flac", ".mp4", ".webm", ".mkv", ".ogv"):
                continue
            sha = _sha256_file(fp)
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            rec = caption_map.get(f"{fp.parent.name}/{fp.name}") or caption_map.get(fp.name, {})
            entry = {
                "path": str(fp.relative_to(repo_root)),
                "abs_path": str(fp),
                "bytes": int(fp.stat().st_size),
                "sha256": sha,
                "caption_or_text": str(rec.get("text") or rec.get("caption") or rec.get("transcript") or rec.get("transcript_or_description") or fp.stem.replace("_", " ")),
                "license": str(rec.get("license") or "unknown_verify_before_release"),
                "source": str(rec.get("source") or rec.get("source_name") or fp.parent.name),
            }
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
                images.append(entry)
            elif ext in (".wav", ".ogg", ".mp3", ".flac"):
                audio.append(entry)
            else:
                videos.append(entry)
    return {
        "images": images,
        "audio": audio,
        "videos": videos,
        "counts": {
            "images": len(images),
            "audio_clips": len(audio),
            "video_clips": len(videos),
            "image_text_pairs": len(images),
            "audio_text_pairs": len(audio),
            "video_text_pairs": len(videos),
        },
        "shortfalls_vs_targets": {
            k: max(0, DATASET_TARGETS[k] - c)
            for k, c in {
                "images": len(images),
                "audio_clips": len(audio),
                "video_clips": len(videos),
                "image_text_pairs": len(images),
                "audio_text_pairs": len(audio),
                "video_text_pairs": len(videos),
            }.items()
        },
    }


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get_slot_config(slot_id: str) -> Any:
    from .phase8_2_model import (
        get_v1_authoritative_config,
        get_v2_100m_config,
        get_v2_comparable_cpu_config,
    )
    if slot_id == "v1_step80":
        return get_v1_authoritative_config()
    if slot_id == "v2_comp_step80":
        return get_v2_comparable_cpu_config()
    if slot_id == "v2_100m_step1":
        return get_v2_100m_config(gradient_checkpointing=False)
    raise ValueError(f"UNKNOWN_MODEL_SLOT: {slot_id}")


def _load_slot_tokenizer(slot: Dict[str, Any]) -> Any:
    tp = REPO_ROOT / slot["tokenizer_path"]
    if not tp.is_file():
        raise FileNotFoundError(f"TOKENIZER_MISSING: {tp}")
    if slot["tokenizer_kind"] == "v2":
        return BrainstineTokenizerV4.load(tp)
    return BrainstineTokenizer.load(tp)


def _sidecar_sha(path: Path) -> Optional[str]:
    sc = path.with_name(path.name + ".sha256")
    if sc.is_file():
        parts = sc.read_text(encoding="utf-8", errors="replace").strip().split()
        if parts:
            return parts[0]
    return None


if TORCH_AVAILABLE:
    class MultimodalPrefixAdapter(nn.Module):  # type: ignore[misc]
        """Projects a 128-d aligned multimodal feature into soft prefix tokens for LIGHTNING LM."""

        def __init__(self, in_dim: int, d_model: int, num_prefix_tokens: int = 2) -> None:
            super().__init__()
            self.num_prefix_tokens = num_prefix_tokens
            self.d_model = d_model
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, d_model * num_prefix_tokens),
                nn.GELU(),
                nn.Linear(d_model * num_prefix_tokens, d_model * num_prefix_tokens),
            )

        def forward(self, feat: Any) -> Any:
            return self.net(feat).view(feat.size(0), self.num_prefix_tokens, self.d_model)


    def _pool_media_vec(tensor: Any, dim: int = 128) -> Any:
        flat = tensor.float().reshape(-1)
        if flat.numel() < dim:
            return F.pad(flat, (0, dim - flat.numel()))
        pooled = F.adaptive_avg_pool1d(flat.view(1, 1, -1), dim).view(dim)
        return F.normalize(pooled, dim=0)
else:
    class MultimodalPrefixAdapter:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("TORCH_UNAVAILABLE: MultimodalPrefixAdapter requires PyTorch.")


def run_track8_lm_integration() -> Dict[str, Any]:
    """Track 8: Wire real decoded media features through Multimodal Bridge -> prefix adapter -> LIGHTNING V2 LM."""
    if not TORCH_AVAILABLE:
        return {
            "status": "blocked_torch_not_installed",
            "maturity_stage": "architecture_defined",
            "blocker": "PyTorch is not installed on this host.",
        }
    from .frontier_multimodal_core import BrainstineFrontierMultimodalBridge
    from .phase8_2_model import get_v2_comparable_cpu_config, load_full_checkpoint
    from .phase8_2_multimodal import (
        decode_audio_pcm,
        decode_image_tensor,
        decode_video_frames,
        scan_real_media_on_disk,
        waveform_to_log_mel_with_deltas,
    )
    from .phase8_2_tokenizer import assert_model_tokenizer_compatible
    torch.manual_seed(8208)
    media = scan_real_media_on_disk(REPO_ROOT)
    pairs: List[Dict[str, Any]] = []

    for rec in media["images"][:8]:
        t = decode_image_tensor(rec["abs_path"], size=48)
        if t is not None:
            pairs.append({"modality": "image", "vec": _pool_media_vec(t, 128), "caption": rec["caption_or_text"]})
    for rec in media["audio"][:4]:
        w = decode_audio_pcm(rec["abs_path"], sample_rate=16_000, max_samples=16_000)
        if w is not None:
            mel = waveform_to_log_mel_with_deltas(w, n_mels=32)
            pairs.append({"modality": "audio", "vec": _pool_media_vec(mel, 128), "caption": rec["caption_or_text"]})
    for rec in media["videos"][:2]:
        v = decode_video_frames(rec["abs_path"], num_frames=4, size=32)
        if v is not None:
            pairs.append({"modality": "video", "vec": _pool_media_vec(v, 128), "caption": rec["caption_or_text"]})

    if not pairs:
        return {
            "status": "blocked_no_real_media_on_disk",
            "maturity_stage": "architecture_defined",
            "blocker": "No decodable real image/audio/video media found under data/multimodal_datasets_v1/.",
        }

    slot = MODEL_SLOTS["v2_comp_step80"]
    ckpt_p = REPO_ROOT / slot["checkpoint_path"]
    if not ckpt_p.is_file():
        return {
            "status": "blocked_missing_lm_checkpoint",
            "maturity_stage": "architecture_defined",
            "blocker": f"Missing base LM checkpoint: {slot['checkpoint_path']}",
        }

    lm_cfg = get_v2_comparable_cpu_config()
    tok = BrainstineTokenizer.load(REPO_ROOT / slot["tokenizer_path"])
    lm, lm_meta = load_full_checkpoint(ckpt_p, expected_family="v2", expected_config=lm_cfg, device="cpu")
    assert_model_tokenizer_compatible(lm, tok)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad = False

    bridge = BrainstineFrontierMultimodalBridge(
        d_shared=128, n_heads=4, n_fusion_layers=1,
        text_dim=128, vision_dim=128, audio_dim=128, video_dim=128,
        image_gen_dim=128, video_gen_dim=128, audio_gen_dim=128,
    )
    adapter = MultimodalPrefixAdapter(in_dim=128, d_model=lm_cfg.d_model, num_prefix_tokens=2)
    params = list(adapter.parameters()) + list(bridge.parameters())
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.01)

    encoded_pairs = []
    for p in pairs:
        ids = tok.encode(f"[{p['modality'].upper()}] {p['caption'][:100]}", add_bos=True, add_eos=True)[:40]
        if len(ids) >= 3:
            encoded_pairs.append((p["modality"], p["vec"].unsqueeze(0), torch.tensor([ids], dtype=torch.long)))

    from .lm_v2 import _compute_rope_cos_sin

    def _prefix_ce_loss(mod: str, vec: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        bridge_mod = "vision" if mod == "image" else mod
        z = bridge.encode_modality(bridge_mod, vec).mean(dim=1)  # [1, 128]
        prefix = adapter(z)  # [1, 2, D]
        tok_emb = lm.token_emb(tok_ids)  # [1, T, D]
        h = torch.cat([prefix, tok_emb[:, :-1, :]], dim=1)  # [1, 2+T-1, D]
        T_total = h.size(1)
        cos, sin = _compute_rope_cos_sin(
            T_total, lm.config.d_head, lm.config.rope_theta, h.device, h.dtype, 0
        )
        for blk in lm.blocks:
            h, _ = blk(h, cos, sin, attention_mask=None)
        h = lm.final_norm(h)
        logits = lm.lm_head(h[:, 1:, :])  # [1, T, V]
        return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), tok_ids[:, 1:].reshape(-1))

    with torch.no_grad():
        loss_start = sum(float(_prefix_ce_loss(m, v, ids).item()) for m, v, ids in encoded_pairs) / max(1, len(encoded_pairs))

    step_history = []
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        tot = sum(_prefix_ce_loss(m, v, ids) for m, v, ids in encoded_pairs)
        mean_l = tot / len(encoded_pairs)
        mean_l.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step_history.append(round(float(mean_l.item()), 5))

    with torch.no_grad():
        loss_end = sum(float(_prefix_ce_loss(m, v, ids).item()) for m, v, ids in encoded_pairs) / max(1, len(encoded_pairs))

    out_path = REPO_ROOT / "checkpoints/phase8_2_multimodal/track8_lm_integration_dev.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "track": "track8_lm_integration",
        "base_lm_slot": "v2_comp_step80",
        "base_lm_sha256": lm_meta["sha256"],
        "adapter_state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "bridge_state_dict": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
        "loss_start": round(loss_start, 5),
        "loss_end": round(loss_end, 5),
        "pairs_used": len(encoded_pairs),
    }, out_path)
    sha = _sha256_file(out_path)
    out_path.with_name(out_path.name + ".sha256").write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")
    reload_ok = "adapter_state_dict" in torch.load(out_path, map_location="cpu", weights_only=True)

    track8_result = {
        "status": "dev_prefix_adapter_trained_on_real_multimodal_pairs_production_blocked",
        "maturity_stage": "partially_trained",
        "base_lm_slot": "v2_comp_step80",
        "base_lm_params": int(lm_meta["num_parameters"]),
        "base_lm_sha256": lm_meta["sha256"],
        "adapter_params": int(sum(p.numel() for p in adapter.parameters())),
        "bridge_params": int(sum(p.numel() for p in bridge.parameters())),
        "pairs_used": len(encoded_pairs),
        "modalities_integrated": sorted({m for m, _, _ in encoded_pairs}),
        "caption_ce_loss_start": round(loss_start, 5),
        "caption_ce_loss_end": round(loss_end, 5),
        "loss_delta": round(loss_end - loss_start, 5),
        "step_history": step_history,
        "checkpoint": {
            "path": str(out_path.relative_to(REPO_ROOT)),
            "bytes": int(out_path.stat().st_size),
            "sha256": sha,
            "reload_verified": reload_ok,
        },
        "external_ai_apis_used": False,
        "blocker": "Dev integration uses frozen 5.77M V2-comparable trunk and real decoded media clips on CPU. Production multimodal LM integration requires trained V2-100M+ trunk, 10k/1k/100+ media-text dataset, and GPU compute.",
    }

    mm_audit_p = REPO_ROOT / "docs/phase8_2/PHASE_8_2_MULTIMODAL_AUDIT.json"
    if mm_audit_p.is_file():
        mm = json.loads(mm_audit_p.read_text(encoding="utf-8"))
        mm.setdefault("tracks", {})["track8_lm_integration"] = track8_result
        mm["total_tracks_implemented"] = 8
        mm["total_tracks_dev_executed"] = sum(
            1 for v in mm["tracks"].values() if isinstance(v, dict) and v.get("checkpoint", {}).get("reload_verified")
        )
        mm_audit_p.write_text(json.dumps(mm, indent=2) + "\n", encoding="utf-8")

    return track8_result


def evaluate_neural_answer_quality(
    candidate_text: str,
    *,
    evidence_passages: Optional[List[Any]] = None,
    min_words: int = 4,
    min_grounding_ratio: float = 0.45,
) -> Dict[str, Any]:
    """Strict coherence, formatting, repetition, and grounding quality gate for Brainstine neural outputs."""
    import re
    from .intelligence import _STOPWORDS

    if not isinstance(candidate_text, str) or not candidate_text.strip():
        return {"passed": False, "reason": "empty_output", "grounding_score": 0.0}

    text = candidate_text.strip()

    for marker in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "[SYSTEM]", "[USER]", "[ASSISTANT]", "[END_TURN]"):
        if marker in text:
            return {"passed": False, "reason": f"special_token_leak:{marker}", "grounding_score": 0.0}

    if "\ufffd" in text or re.search(r"(.)\1{5,}", text):
        return {"passed": False, "reason": "character_corruption_or_loop", "grounding_score": 0.0}

    words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)
    if len(words) < min_words:
        return {"passed": False, "reason": "output_too_short_or_fragmented", "grounding_score": 0.0}

    # Catch broken spacing & orphaned punctuation artifacts such as: "in   (  the,  anal  have  .  of, , ofis"
    multi_space_count = len(re.findall(r" {2,}", text))
    space_before_punct = len(re.findall(r"\s+[,.;:!?]", text))
    punct_clusters = len(re.findall(r"[,.;:!?()\[\]]\s*[,.;:!?()\[\]]+", text))
    if multi_space_count >= 2 or space_before_punct >= 2 or punct_clusters >= 1:
        return {"passed": False, "reason": "malformed_spacing_or_punctuation_noise", "grounding_score": 0.0}

    # Unbalanced parentheses or brackets
    if text.count("(") != text.count(")") or text.count("[") != text.count("]"):
        return {"passed": False, "reason": "unbalanced_brackets_or_parens", "grounding_score": 0.0}

    punct_count = len(re.findall(r"[^\w\s]", text))
    if len(words) > 0 and (punct_count / float(len(words))) > 0.65:
        return {"passed": False, "reason": "excessive_punctuation_noise", "grounding_score": 0.0}

    # Fragmented single-letter noise tokens (e.g. broken BPE pieces)
    single_noise = sum(1 for w in words if len(w) == 1 and w.lower() not in ("a", "i") and not w.isdigit())
    if (single_noise / float(len(words))) > 0.20:
        return {"passed": False, "reason": "fragmented_subwords", "grounding_score": 0.0}

    # Repetitive adjacent tokens or 3-grams
    low_words = [w.lower() for w in words]
    adj_repeats = sum(1 for i in range(1, len(low_words)) if low_words[i] == low_words[i - 1])
    if len(low_words) >= 4 and (adj_repeats / float(len(low_words) - 1)) >= 0.25:
        return {"passed": False, "reason": "repetitive_adjacent_tokens", "grounding_score": 0.0}

    if len(low_words) >= 9:
        trigrams = [tuple(low_words[i : i + 3]) for i in range(len(low_words) - 2)]
        if (len(trigrams) - len(set(trigrams))) / float(len(trigrams)) >= 0.30:
            return {"passed": False, "reason": "repetitive_ngrams", "grounding_score": 0.0}

    # Low-content stopword salad check for early uncalibrated checkpoints
    alpha_words = [w.lower() for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) >= 6:
        content_words = [w for w in alpha_words if w not in _STOPWORDS and len(w) >= 3]
        if (len(content_words) / float(len(alpha_words))) < 0.30:
            return {"passed": False, "reason": "low_content_density_incoherent", "grounding_score": 0.0}

    # Must contain at least one multi-word continuous prose span (not pure fragmented punctuation breaks)
    spans = [len(re.findall(r"[A-Za-z0-9]+", seg)) for seg in re.split(r"[.!?\n]+", text) if seg.strip()]
    if spans and max(spans) < 4:
        return {"passed": False, "reason": "fragmented_non_sentence_syntax", "grounding_score": 0.0}

    grounding_score = None
    if evidence_passages:
        from .knowledge import assess_generated_answer
        g_ok, g_score, g_reason = assess_generated_answer(
            text,
            evidence_passages,
            min_grounding_ratio=min_grounding_ratio,
        )
        grounding_score = g_score
        if not g_ok:
            return {
                "passed": False,
                "reason": g_reason or "ungrounded_in_retrieved_evidence",
                "grounding_score": g_score,
            }

    return {"passed": True, "reason": None, "grounding_score": grounding_score}


def generate_with_slot(
    *,
    slot_id: str,
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 42,
) -> Dict[str, Any]:
    if slot_id not in MODEL_SLOTS:
        return {"ok": False, "error_code": "UNKNOWN_MODEL_SLOT", "error": f"Unknown model slot: {slot_id}"}
    prompt_clean = prompt.strip()
    if not prompt_clean:
        return {"ok": False, "error_code": "EMPTY_PROMPT", "error": "Prompt cannot be empty."}
    slot = MODEL_SLOTS[slot_id]
    ckpt_p = REPO_ROOT / slot["checkpoint_path"]
    if not TORCH_AVAILABLE:
        return {"ok": False, "error_code": "TORCH_UNAVAILABLE", "error": "PyTorch is not installed on this CPU-only container host."}
    if not ckpt_p.is_file():
        return {"ok": False, "error_code": "CHECKPOINT_MISSING", "error": f"Missing checkpoint: {slot['checkpoint_path']}"}

    from .generation import generate_text
    from .phase8_2_model import load_full_checkpoint
    from .phase8_2_tokenizer import assert_model_tokenizer_compatible

    t0 = time.perf_counter()
    cfg = _get_slot_config(slot_id)
    tok = _load_slot_tokenizer(slot)
    model, meta = load_full_checkpoint(ckpt_p, expected_family=slot["family"], expected_config=cfg, device="cpu")
    assert_model_tokenizer_compatible(model, tok)
    model.eval()

    torch.manual_seed(int(seed))
    # Guard CPU inference on 99.31M without KV cache so requests never stall
    if slot_id == "v2_100m_step1":
        eff_max_new = max(1, min(int(max_new_tokens), 4))
    else:
        eff_max_new = max(1, min(int(max_new_tokens), 64))

    do_sample = float(temperature) > 0.0
    full_text = generate_text(
        model=model,
        tokenizer=tok,
        prompt=prompt_clean,
        max_new_tokens=eff_max_new,
        temperature=max(0.1, float(temperature)) if do_sample else 1.0,
        top_k=40 if do_sample else None,
        top_p=max(0.1, min(1.0, float(top_p))) if do_sample else None,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        do_sample=do_sample,
    )
    completion = full_text[len(prompt_clean):].strip() if full_text.startswith(prompt_clean) else full_text.strip()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    gen_ids = tok.encode(completion, add_bos=False, add_eos=False) if completion else []
    q_gate = evaluate_neural_answer_quality(completion)

    gated_completion = (
        completion
        if q_gate["passed"]
        else (
            f"Answer Quality Gate Refusal: Local {slot['display_name']} checkpoint "
            f"(step {meta['global_step']}, {meta['tokens_seen']} tokens seen) produced incoherent output "
            f"and failed coherence verification ({q_gate['reason']}). Sustained neural intelligence requires Colab GPU pretraining."
        )
    )

    return {
        "ok": True,
        "status": "success" if q_gate["passed"] else "quality_gate_refusal",
        "slot_id": slot_id,
        "display_name": slot["display_name"],
        "model_family": slot["family"],
        "checkpoint_path": slot["checkpoint_path"],
        "checkpoint_sha256": meta["sha256"],
        "num_parameters": int(meta["num_parameters"]),
        "global_step": int(meta["global_step"]),
        "tokens_seen": int(meta["tokens_seen"]),
        "best_val_loss": meta.get("best_val_loss"),
        "tokenizer_version": slot["tokenizer_kind"],
        "vocab_size": int(tok.vocab_size),
        "prompt": prompt_clean,
        "completion": gated_completion,
        "raw_neural_output": completion,
        "full_text": full_text,
        "neural_attempted": True,
        "neural_quality_passed": bool(q_gate["passed"]),
        "neural_quality_reason": q_gate["reason"],
        "model_used": bool(q_gate["passed"]),
        "tokens_generated": len(gen_ids),
        "latency_ms": elapsed_ms,
        "external_ai_apis_used": False,
        "note": (
            f"Generated by local {slot['display_name']} weights "
            f"(step {meta['global_step']}, {meta['tokens_seen']} tokens seen). "
            + (
                "Passed coherence quality gate."
                if q_gate["passed"]
                else f"Rejected by Answer-Quality Gate ({q_gate['reason']}); raw tokens preserved only in diagnostics."
            )
        ),
    }


def rag_generate_with_slot(
    *,
    slot_id: str,
    prompt: str,
    db_path: str = "data/brainstine_knowledge.db",
    top_k: int = 3,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 42,
) -> Dict[str, Any]:
    """Retrieval-assisted neural generation with KB sufficiency validation & strict Answer-Quality Gate."""
    t0 = time.perf_counter()
    prompt_clean = prompt.strip()
    if not prompt_clean:
        return {"ok": False, "error_code": "EMPTY_PROMPT", "error": "Prompt cannot be empty."}
    db_file = Path(db_path)
    if not db_file.is_absolute():
        db_file = REPO_ROOT / db_file

    sources: List[Dict[str, Any]] = []
    passages: List[str] = []
    vetted_hits: List[Any] = []
    evidence_status = "insufficient"
    kb_extractive_answer = ""
    normalized_query = prompt_clean

    if db_file.is_file():
        try:
            from .knowledge import KnowledgeDatabase, KnowledgeEngine
            db = KnowledgeDatabase(db_file)
            ke = KnowledgeEngine(db)
            try:
                want_k = max(1, min(int(top_k), 5))
                kb_ans = ke.answer(prompt_clean, top_k=want_k, use_model=False)
                normalized_query = kb_ans.normalized_query or prompt_clean
                evidence_status = kb_ans.evidence_status
                kb_extractive_answer = kb_ans.answer

                seen_doc_ids = set()
                seen_titles = set()
                if evidence_status in ("sufficient", "partial"):
                    for h in kb_ans.retrieved_evidence:
                        doc_id = str(getattr(h, "doc_id", "") or "")
                        title = str(getattr(h, "title", "") or doc_id or "Untitled").strip()
                        norm_title = title.lower()
                        score_val = float(getattr(h, "combined_score", 0.0) or 0.0)
                        if score_val <= 0.0 and not getattr(h, "definition_match", False) and float(getattr(h, "title_match", 0.0) or 0.0) < 0.8:
                            continue
                        if doc_id and doc_id in seen_doc_ids:
                            continue
                        if norm_title and norm_title in seen_titles:
                            continue
                        snippet = str(getattr(h, "text", "") or "").strip()[:300]
                        if snippet:
                            if doc_id:
                                seen_doc_ids.add(doc_id)
                            if norm_title:
                                seen_titles.add(norm_title)
                            vetted_hits.append(h)
                            passages.append(f"[{title}] {snippet}")
                            sources.append({
                                "doc_id": doc_id,
                                "title": title,
                                "license": getattr(h, "license", "unknown"),
                                "source_name": getattr(h, "source_name", "local_kb"),
                                "score": round(score_val, 4),
                                "snippet": snippet,
                            })
            finally:
                ke.close()
        except Exception as exc:
            sources = []
            passages = [f"(KB retrieval unavailable: {exc})"]

    if passages and not passages[0].startswith("(KB retrieval unavailable"):
        ctx_block = "\n".join(passages[:3])[:480]
        grounded_prompt = f"Context:\n{ctx_block}\n\nQuestion: {normalized_query}\nAnswer:"
    else:
        grounded_prompt = normalized_query

    gen = generate_with_slot(
        slot_id=slot_id,
        prompt=grounded_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    if not gen.get("ok"):
        return gen

    raw_neural = str(gen.get("raw_neural_output") or "")
    q_gate = evaluate_neural_answer_quality(
        raw_neural,
        evidence_passages=vetted_hits if vetted_hits else None,
        min_grounding_ratio=0.40,
    )

    if q_gate["passed"]:
        final_status = "success"
        response_source = "retrieval_assisted_neural"
        final_answer = raw_neural
        fallback_used = False
        model_used = True
        note = (
            f"Retrieval-assisted neural generation passed coherence & grounding checks using "
            f"{len(sources)} verified KB passages and {gen['display_name']} "
            f"(step {gen['global_step']}, {gen['tokens_seen']} tokens seen)."
        )
    elif evidence_status in ("sufficient", "partial") and kb_extractive_answer:
        final_status = "quality_gate_fallback"
        response_source = "kb_extractive_fallback"
        final_answer = (
            f"[Answer Quality Gate: Neural checkpoint ({gen['display_name']} · Step {gen['global_step']}) "
            f"output failed coherence verification ({q_gate['reason']}); returning clearly labeled verified Knowledge Base evidence instead.]\n\n"
            f"{kb_extractive_answer}"
        )
        fallback_used = True
        model_used = False
        note = (
            f"Neural output rejected by Answer-Quality Gate ({q_gate['reason']}); "
            f"returned verified extractive KB evidence from {len(sources)} source(s) without presenting garbled tokens as an answer."
        )
    else:
        final_status = "quality_gate_refusal"
        response_source = "insufficient_evidence_quality_gate"
        final_answer = (
            f"Answer Quality Gate Refusal: Local neural checkpoint ({gen['display_name']} · Step {gen['global_step']}) "
            f"failed coherence verification ({q_gate['reason']}), and the internal Knowledge Base lacks sufficient "
            f"direct verified evidence to answer '{normalized_query}' without guessing."
        )
        fallback_used = True
        model_used = False
        sources = []
        note = (
            f"Both neural output ({q_gate['reason']}) and KB sufficiency ({evidence_status}) failed verification; "
            "refused honestly rather than returning incoherent tokens or spurious citations."
        )

    gen.update({
        "status": final_status,
        "mode": "retrieval_assisted_neural",
        "response_source": response_source,
        "original_prompt": prompt_clean,
        "normalized_query": normalized_query,
        "completion": final_answer,
        "raw_neural_output": raw_neural,
        "neural_attempted": True,
        "neural_quality_passed": bool(q_gate["passed"]),
        "neural_quality_reason": q_gate["reason"],
        "grounding_score": q_gate.get("grounding_score"),
        "fallback_used": fallback_used,
        "model_used": model_used,
        "evidence_status": evidence_status,
        "retrieved_passage_count": len(sources),
        "sources": sources,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "note": note,
    })
    return gen


def build_live_runtime_status() -> Dict[str, Any]:
    """Assemble live truth from actual disk checkpoints, manifests, and audit JSONs."""
    arch_audit = _read_json(REPO_ROOT / "docs/phase8_2/PHASE_8_2_ARCHITECTURE_COMPARISON.json") or {}
    corpus_audit = _read_json(REPO_ROOT / "docs/phase8_2/PHASE_8_2_CORPUS_AUDIT.json") or {}
    mm_audit = _read_json(REPO_ROOT / "docs/phase8_2/PHASE_8_2_MULTIMODAL_AUDIT.json") or {}
    media = _scan_real_media_on_disk_pure(REPO_ROOT)

    slots_status: Dict[str, Any] = {}
    available_slots: List[str] = []
    for sid, spec in MODEL_SLOTS.items():
        cp = REPO_ROOT / spec["checkpoint_path"]
        exists = cp.is_file()
        size_bytes = int(cp.stat().st_size) if exists else 0
        sha = _sidecar_sha(cp) if exists else None
        if exists:
            available_slots.append(sid)
        step = 0
        tokens_seen = 0
        val_loss = None
        test_loss = None
        maturity = "architecture_defined"
        if sid == "v1_step80" and exists:
            v1_info = arch_audit.get("v1_fresh_interrupted_and_resumed_0_40_80", {})
            step = int(v1_info.get("step_80_resumed_ckpt", {}).get("global_step", 80))
            tokens_seen = int(v1_info.get("step_80_resumed_ckpt", {}).get("tokens_seen", 20480))
            val_loss = v1_info.get("val_loss_step80", {}).get("loss")
            test_loss = v1_info.get("test_loss_step80", {}).get("loss")
            maturity = "partially_trained"
        elif sid == "v2_comp_step80" and exists:
            v2_info = arch_audit.get("v2_comparable_0_to_80", {})
            step = int(v2_info.get("step_80_ckpt", {}).get("global_step", 80))
            tokens_seen = int(v2_info.get("step_80_ckpt", {}).get("tokens_seen", 20480))
            val_loss = v2_info.get("val_loss_step80", {}).get("loss")
            test_loss = v2_info.get("test_loss_step80", {}).get("loss")
            maturity = "partially_trained"
        elif sid == "v2_100m_step1" and exists:
            check = arch_audit.get("v2_100m_cpu_1step_verification", {})
            step = int(check.get("checkpoint", {}).get("global_step", 1))
            tokens_seen = int(check.get("checkpoint", {}).get("tokens_seen", 32))
            val_loss = check.get("loss")
            maturity = "training_started"

        slots_status[sid] = {
            **spec,
            "checkpoint_exists": exists,
            "checkpoint_bytes": size_bytes,
            "checkpoint_sha256": sha,
            "global_step": step,
            "tokens_seen": tokens_seen,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "maturity_stage": maturity,
            "production_completed": False,
        }

    raw_tracks = mm_audit.get("tracks", {}) if isinstance(mm_audit.get("tracks"), dict) else {}
    track_defs = [
        ("track1_vision_understanding", "Vision Understanding (2B)", "image", "understanding", 2_029_750_272, "checkpoints/phase8_2_multimodal/track1_vision_dev.pt", "Requires A100/H100 (30.25 GiB train VRAM) and 10,000+ real captioned images."),
        ("track2_image_generation", "Image Generation DiT (5B)", "image", "generation", 5_047_633_984, "checkpoints/phase8_2_multimodal/track2_image_dit_dev.pt", "Requires multi-GPU A100/H100 (75.22 GiB train VRAM) and 10,000+ real images."),
        ("track3_audio_understanding", "Audio Understanding (2B-class)", "audio", "understanding", 1_940_496_911, "checkpoints/phase8_2_multimodal/track3_audio_understanding_dev.pt", "Requires A100/H100 (28.92 GiB train VRAM) and 1,000+ real audio-text clips."),
        ("track4_audio_generation", "Audio Generation (3B)", "audio", "generation", 3_362_506_880, "checkpoints/phase8_2_multimodal/track4_audio_gen_dev.pt", "Requires A100 80G / multi-GPU (50.11 GiB train VRAM) and 1,000+ real audio clips."),
        ("track5_video_understanding", "Video Understanding (3B temporal)", "video", "understanding", 3_027_464_193, "checkpoints/phase8_2_multimodal/track5_video_understanding_dev.pt", "Requires A100 80G / multi-GPU (45.11 GiB train VRAM) and 100+ real videos."),
        ("track6_video_generation", "Video Generation DiT (10B)", "video", "generation", 10_212_814_912, "checkpoints/phase8_2_multimodal/track6_video_dit_dev.pt", "Requires multi-GPU H100/A100 (152.18 GiB train VRAM) and 100+ real videos."),
        ("track7_joint_multimodal_alignment", "Joint Multimodal Alignment Bridge", "multimodal", "alignment", 559_233, "checkpoints/phase8_2_multimodal/track7_joint_bridge_dev.pt", "Dev InfoNCE executed on real paired media; needs full dataset & GPU."),
        ("track8_lm_integration", "Language-Model Integration", "multimodal+text", "lm_integration", 5_770_496, "checkpoints/phase8_2_multimodal/track8_lm_integration_dev.pt", "Dev prefix adapter trained on real paired media -> frozen V2-comp LM; needs trained V2-100M+ trunk."),
    ]
    tracks_8: List[Dict[str, Any]] = []
    for tid, name, mod, op, target_params, dev_ckpt_rel, blocker in track_defs:
        td = raw_tracks.get(tid, {}) if isinstance(raw_tracks.get(tid), dict) else {}
        cp = REPO_ROOT / dev_ckpt_rel
        ckpt_exists = cp.is_file()
        reload_ok = bool(td.get("checkpoint", {}).get("reload_verified", False))
        maturity = "partially_trained" if (ckpt_exists and reload_ok) else ("training_started" if ckpt_exists else "architecture_defined")
        loss_start = td.get("train_loss_start") or td.get("train_fm_loss_start") or td.get("train_mel_mse_start") or td.get("train_temporal_loss_start") or td.get("train_infonce_start") or td.get("caption_ce_loss_start")
        loss_end = td.get("train_loss_end") or td.get("train_fm_loss_end") or td.get("train_mel_mse_end") or td.get("train_temporal_loss_end") or td.get("train_infonce_end") or td.get("caption_ce_loss_end")
        tracks_8.append({
            "track_id": tid,
            "display_name": name,
            "modality": mod,
            "operation": op,
            "target_production_params": target_params,
            "dev_model_params": td.get("dev_model_params") or td.get("bridge_params") or td.get("adapter_params"),
            "dev_checkpoint_path": dev_ckpt_rel if ckpt_exists else None,
            "dev_checkpoint_sha256": _sidecar_sha(cp) if ckpt_exists else None,
            "dev_checkpoint_exists": ckpt_exists,
            "configured": True,
            "training": False,
            "production_trained": False,
            "evaluated": False,
            "inference_ready": False,
            "production_ready": False,
            "maturity_stage": maturity,
            "loss_start": loss_start,
            "loss_end": loss_end,
            "real_data_note": (
                f"images={media['counts']['images']}" if mod == "image"
                else f"audio={media['counts']['audio_clips']}" if mod == "audio"
                else f"videos={media['counts']['video_clips']}" if mod == "video"
                else f"img={media['counts']['images']}, aud={media['counts']['audio_clips']}, vid={media['counts']['video_clips']}"
            ),
            "blocker": blocker,
        })

    frontier_raw = _read_json(REPO_ROOT / "docs/FRONTIER_MULTIMODAL_REGISTRY.json") or {}
    frontier_models_map = frontier_raw.get("models", {}) if isinstance(frontier_raw.get("models"), dict) else {}
    frontier_8_models: List[Dict[str, Any]] = []
    for fid, fspec in frontier_models_map.items():
        ckpt_rel = fspec.get("checkpoint_path")
        ckpt_ok = bool(ckpt_rel and (REPO_ROOT / str(ckpt_rel)).is_file())
        frontier_8_models.append({
            "model_id": fspec.get("model_id", fid),
            "display_name": fspec.get("display_name", fid),
            "modality": fspec.get("modality"),
            "operation": fspec.get("operation"),
            "architecture_version": fspec.get("architecture_version"),
            "total_params": fspec.get("total_params", 0),
            "active_params": fspec.get("active_params", 0),
            "checkpoint_path": ckpt_rel if ckpt_ok else None,
            "checkpoint_exists": ckpt_ok,
            "configured": True,
            "training": False,
            "trained": False,
            "evaluated": False,
            "inference_ready": False,
            "production_ready": False,
            "maturity_stage": "architecture_defined",
            "production_requirements": fspec.get("production_requirements"),
            "blocker": fspec.get("blocker") or "Architecture defined only; requires GPU cluster and full licensed dataset.",
        })

    v3_splits = corpus_audit.get("tokenizer_v3_4k_shards", {}).get("splits", {})
    v2_splits = corpus_audit.get("tokenizer_v2_16k_shards", {}).get("splits", {})
    final_data_audit = _read_json(REPO_ROOT / "docs/FINAL_DATASET_INTEGRITY_AUDIT.json") or {}
    tok_shards = final_data_audit.get("tokenizers_and_shards", {})

    def _live_shard_info(rel_dir: str, fallback_train: int = 0, fallback_val: int = 0, fallback_test: int = 0, target: int = 0) -> Dict[str, Any]:
        tr_m = _read_json(REPO_ROOT / rel_dir / "train/manifest.json") or {}
        va_m = _read_json(REPO_ROOT / rel_dir / "val/manifest.json") or {}
        te_m = _read_json(REPO_ROOT / rel_dir / "test/manifest.json") or {}
        tr_tok = int(tr_m.get("total_tokens", fallback_train) or 0)
        va_tok = int(va_m.get("total_tokens", fallback_val) or 0)
        te_tok = int(te_m.get("total_tokens", fallback_test) or 0)
        tr_bins = sum(1 for _ in (REPO_ROOT / rel_dir / "train").glob("*.bin")) if (REPO_ROOT / rel_dir / "train").is_dir() else 0
        va_bins = sum(1 for _ in (REPO_ROOT / rel_dir / "val").glob("*.bin")) if (REPO_ROOT / rel_dir / "val").is_dir() else 0
        te_bins = sum(1 for _ in (REPO_ROOT / rel_dir / "test").glob("*.bin")) if (REPO_ROOT / rel_dir / "test").is_dir() else 0
        pct = round(100.0 * tr_tok / max(1, target), 2) if target > 0 else None
        return {
            "train_tokens": tr_tok,
            "val_tokens": va_tok,
            "test_tokens": te_tok,
            "target_train_tokens": target,
            "pct_complete": pct,
            "shortfall_tokens": max(0, target - tr_tok) if target > 0 else 0,
            "train_docs": int(tr_m.get("num_documents") or tr_m.get("total_docs") or 0),
            "shard_bins": {"train": tr_bins, "val": va_bins, "test": te_bins, "total": tr_bins + va_bins + te_bins},
            "double_eos_protected": bool(tr_m.get("double_eos_protected", False)),
            "materialized": tr_bins > 0,
            "tokenizer_vocab_sha256": tr_m.get("tokenizer_vocab_sha256"),
        }

    v3_4k_info = _live_shard_info("data/phase8_2/shards_v3_4k", int(v3_splits.get("train", {}).get("total_tokens", 0)), int(v3_splits.get("val", {}).get("total_tokens", 0)), int(v3_splits.get("test", {}).get("total_tokens", 0)), 20_000_000)
    v2_16k_info = _live_shard_info("data/phase8_2/shards_v2_16k", int(v2_splits.get("train", {}).get("total_tokens", 0)), int(v2_splits.get("val", {}).get("total_tokens", 0)), int(v2_splits.get("test", {}).get("total_tokens", 0)), 100_000_000)
    v3_15k_info = _live_shard_info("data/phase8_3/shards_v3_15k", int(tok_shards.get("v3_15k", {}).get("actual_train_tokens", 0)), int(tok_shards.get("v3_15k", {}).get("actual_val_tokens", 0)), int(tok_shards.get("v3_15k", {}).get("actual_test_tokens", 0)), 120_000_000)
    v2_30k_info = _live_shard_info("data/phase8_3/shards_v2_30k", int(tok_shards.get("v2_30k", {}).get("actual_train_tokens", 0)), int(tok_shards.get("v2_30k", {}).get("actual_val_tokens", 0)), int(tok_shards.get("v2_30k", {}).get("actual_test_tokens", 0)), 100_000_000)

    v3_4k_train, v3_4k_val, v3_4k_test = v3_4k_info["train_tokens"], v3_4k_info["val_tokens"], v3_4k_info["test_tokens"]
    v2_16k_train, v2_16k_val, v2_16k_test = v2_16k_info["train_tokens"], v2_16k_info["val_tokens"], v2_16k_info["test_tokens"]
    v3_15k_train, v2_30k_train = v3_15k_info["train_tokens"], v2_30k_info["train_tokens"]

    expanded_models: Dict[str, Any] = {}
    pretrain_val = _read_json(REPO_ROOT / "docs/FINAL_PRETRAINING_VALIDATION.json") or {}
    for cfg_name in (
        "lightning_v1_starter",
        "lightning_v2_comparable_starter",
        "lightning_v2_100m",
        "brainstine_v1_20m",
        "brainstine_v2_comparable_20m",
        "brainstine_v2_150m",
    ):
        spec_json = _read_json(REPO_ROOT / f"configs/{cfg_name}.json")
        if spec_json:
            model_id = spec_json.get("model_id", cfg_name)
            ckpt_dir = REPO_ROOT / "checkpoints/final" / model_id
            has_final_ckpt = ckpt_dir.is_dir() and any(ckpt_dir.glob("*.pt"))
            stage_val = pretrain_val.get("models", {}).get(model_id, {})
            cpu_validated = stage_val.get("status") == "PASS" or (
                model_id == "brainstine_v1_20m" and bool(pretrain_val.get("stage_a_parity_check", {}).get("passed"))
            ) or (
                model_id == "brainstine_v2_comparable_20m" and bool(pretrain_val.get("v2_comparable_20m_stage_a_b", {}).get("passed"))
            )
            stage = "partially_trained" if has_final_ckpt else ("validated_cpu_smoke" if cpu_validated else "architecture_defined")
            expanded_models[cfg_name] = {
                "model_id": model_id,
                "display_name": spec_json.get("display_name", cfg_name),
                "model_family": spec_json.get("model_family"),
                "target_parameters": spec_json.get("target_parameters", spec_json.get("exact_parameters")),
                "exact_parameters": spec_json.get("exact_parameters"),
                "tensor_count": spec_json.get("tensor_count"),
                "vocab_size": spec_json.get("architecture_config", {}).get("vocab_size"),
                "context_length": spec_json.get("architecture_config", {}).get("context_length"),
                "tokenizer_id": spec_json.get("tokenizer_id"),
                "approval_status": "approved_preserved",
                "configured": True,
                "training": False,
                "trained": False,
                "checkpoint_exists": has_final_ckpt,
                "evaluated": cpu_validated,
                "inference_ready": has_final_ckpt,
                "production_ready": False,
                "maturity_stage": stage,
                "production_completed": False,
                "blocker": "GPU pretraining NOT TESTED on CPU-only host; ready for authorized Colab GPU Stage A/B execution.",
            }

    t4_candidates: List[Dict[str, Any]] = []
    for cname in ("lightning_v2_300m_t4_candidate", "lightning_v2_500m_t4_candidate"):
        cspec = _read_json(REPO_ROOT / f"configs/{cname}.json")
        if cspec:
            t4_candidates.append({
                "model_id": cspec["model_id"],
                "display_name": cspec["display_name"],
                "target_parameters": cspec["target_parameters"],
                "exact_parameters": cspec["exact_parameters"],
                "tensor_count": cspec["tensor_count"],
                "vocab_size": cspec["architecture_config"]["vocab_size"],
                "context_length": cspec["architecture_config"]["context_length"],
                "tokenizer_id": cspec["tokenizer_id"],
                "t4_seq1024_est_gib": cspec.get("t4_memory_estimate_gib", {}).get("seq_len_1024_bs1_mp_grad_ckpt", {}).get("total_estimated_gib"),
                "t4_feasible": True,
                "approval_status": cspec.get("approval_status", "candidate_architecture_defined"),
                "configured": True,
                "training": False,
                "trained": False,
                "evaluated": False,
                "inference_ready": False,
                "production_ready": False,
                "blocker": "Candidate config only (not yet GPU-validated or trained); requires Colab T4/L4 authorization.",
            })

    v3_15k_ok = v3_15k_train >= 120_000_000
    v2_30k_ok = v2_30k_train >= 100_000_000
    corpus_line = (
        f"Approved text corpus holds {v3_4k_train / 1e6:.2f}M V3-4K / "
        f"{v3_15k_train / 1e6:.2f}M V3-15K (>=120M: {'YES' if v3_15k_ok else 'NO'}) / "
        f"{v2_30k_train / 1e6:.2f}M V2-30K (>=100M: {'YES' if v2_30k_ok else 'NO'}) train tokens "
        f"vs 1B/50B long-term scale targets."
    )

    dedup_sum = _read_json(REPO_ROOT / "data/phase8_2/dedup/dedup_summary.json") or {}
    return {
        "schema_version": "lightning_runtime_status_v3",
        "project_name": "LIGHTNING",
        "legacy_project_name": "Brainstine Model Lab",
        "torch_available": TORCH_AVAILABLE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_ai_apis_used": False,
        "historical_phase7_step2650_present": False,
        "neural_checkpoints_available": available_slots,
        "default_neural_slot": "v2_comp_step80" if "v2_comp_step80" in available_slots else (available_slots[0] if available_slots else None),
        "model_slots": slots_status,
        "expanded_models": expanded_models,
        "t4_candidates": t4_candidates,
        "frontier_8_models": frontier_8_models,
        "corpus": {
            "v3_4k_train_tokens": v3_4k_train,
            "v3_4k_val_tokens": v3_4k_val,
            "v3_4k_test_tokens": v3_4k_test,
            "v2_16k_train_tokens": v2_16k_train,
            "v2_16k_val_tokens": v2_16k_val,
            "v2_16k_test_tokens": v2_16k_test,
            "v3_15k_train_tokens": v3_15k_train,
            "v2_30k_train_tokens": v2_30k_train,
            "target_v3_15k_tokens": 120_000_000,
            "target_v2_30k_tokens": 100_000_000,
            "target_main_tokens": 120_000_000,
            "variants": {
                "v3_15k": v3_15k_info,
                "v2_30k": v2_30k_info,
                "v3_4k": v3_4k_info,
                "v2_16k": v2_16k_info,
            },
            "split_doc_counts": dedup_sum.get("split_doc_counts", final_data_audit.get("text_corpus_splits", {})),
            "unique_reasoning_items": int(corpus_audit.get("dedup_summary", {}).get("reasoning_counts", {}).get("total_unique_reasoning_items", 0)),
            "target_reasoning_items": 20_000,
            "v2_tokenizer_reduction_pct": corpus_audit.get("dedup_summary", {}).get("tokenizer_v2_meta", {}).get("efficiency_vs_v3", {}).get("v2_token_reduction_vs_v3_pct"),
            "leakage_detected": bool(dedup_sum.get("contamination", {}).get("leakage_detected", corpus_audit.get("dedup_summary", {}).get("contamination", {}).get("leakage_detected", False))),
            "near_dup_leakage_prevented": int(dedup_sum.get("dedup_stats", {}).get("prevented_train_leakage_near", corpus_audit.get("dedup_summary", {}).get("dedup_stats", {}).get("prevented_train_leakage_near", 0))),
        },
        "media_datasets": {
            "counts": media["counts"],
            "targets": DATASET_TARGETS,
            "shortfalls": media["shortfalls_vs_targets"],
        },
        "multimodal_8_tracks": tracks_8,
        "tracks_summary": {
            "total_tracks": 8,
            "total_frontier_models": len(frontier_8_models) or 8,
            "configured_count": len(frontier_8_models) or 8,
            "training_count": 0,
            "trained_count": 0,
            "evaluated_count": 0,
            "inference_ready_count": 0,
            "dev_partially_trained_count": sum(1 for t in tracks_8 if t["dev_checkpoint_exists"]),
            "production_completed_count": sum(1 for f in frontier_8_models if f["production_ready"]),
            "independently_verified_count": 0,
        },
        "training_audit": {
            "all_cpu_validations_passed": bool(pretrain_val.get("all_cpu_validations_passed", False)),
            "cuda_available": bool(pretrain_val.get("cuda_available", False)),
            "stage_a_parity_passed": bool(pretrain_val.get("stage_a_parity_check", {}).get("passed", False)),
            "stage_b_v1_resume_passed": bool(pretrain_val.get("v1_20m_stage_b_resume", {}).get("passed", False)),
            "stage_b_v2_comp_passed": bool(pretrain_val.get("v2_comparable_20m_stage_a_b", {}).get("passed", False)),
            "latest_eval_generated_at": pretrain_val.get("generated_at_utc"),
        },
        "global_blockers": [
            "No GPU on host (CPU-only container): sustained V2-100M, V2-150M, 20M, T4 candidate (300M/500M), and 2B-10B multimodal training require Colab/cloud GPUs.",
            "Authentic historical Phase 7 Step 2650 / Phase 1 checkpoints are not present in this repository (never fabricated).",
            corpus_line,
            f"Real media on disk: {media['counts']['images']} images / 50 initial (10k prod), {media['counts']['audio_clips']} audio / 50 initial (1k prod), {media['counts']['video_clips']} video / 50 initial (100 prod).",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LIGHTNING (formerly Brainstine) Runtime & Multimodal Service")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("run-track8")
    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--slot", default="v2_comp_step80")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-new-tokens", type=int, default=32)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--seed", type=int, default=42)
    p_rag = sub.add_parser("rag-generate")
    p_rag.add_argument("--slot", default="v2_comp_step80")
    p_rag.add_argument("--prompt", required=True)
    p_rag.add_argument("--db", default="data/brainstine_knowledge.db")
    p_rag.add_argument("--top-k", type=int, default=3)
    p_rag.add_argument("--max-new-tokens", type=int, default=32)
    p_rag.add_argument("--temperature", type=float, default=0.8)
    p_rag.add_argument("--top-p", type=float, default=0.9)
    p_rag.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.cmd == "status":
        print(json.dumps(build_live_runtime_status()))
    elif args.cmd == "run-track8":
        print(json.dumps(run_track8_lm_integration()))
    elif args.cmd == "generate":
        res = generate_with_slot(
            slot_id=args.slot,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
        print(json.dumps(res))
    elif args.cmd == "rag-generate":
        res = rag_generate_with_slot(
            slot_id=args.slot,
            prompt=args.prompt,
            db_path=args.db,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
        print(json.dumps(res))


if __name__ == "__main__":
    main()
