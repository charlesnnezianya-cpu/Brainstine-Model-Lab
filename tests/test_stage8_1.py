"""Stage 8.1 Regression & Integration Tests.

Pure-Python checks (dataset path resolution, Oxford-IIIT Pet matching, JPG/JPEG/PNG
validation, WAV validation, speaker-separated split isolation, checkpoint state
audit, Part 1/Part 2 CLI+notebook alignment) execute unconditionally. PyTorch tests
run whenever `torch` is installed (e.g., on Colab / ML environments).
"""

from __future__ import annotations

import ast
import binascii
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
import zlib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

from brainstine.stage8_1 import (
    AudioRecord,
    CheckpointCompatibilityError,
    Stage81Config,
    Stage81DatasetError,
    audit_checkpoint_compatibility,
    build_safe_dataloader,
    build_speaker_separated_audio_splits,
    build_stage8_1_audio_model,
    build_stage8_1_vision_model,
    detect_encoder_kind_from_state_keys,
    discover_audio_dataset,
    discover_oxford_pet_dataset,
    extract_model_state_dict,
    extract_speaker_id,
    load_stage7_checkpoint_strict,
    prepare_stage8_1_part1,
    resolve_oxford_pet_paths,
    run_stage8_1_pipeline,
    sha256_file,
    validate_image_file,
    validate_wav_file,
    verify_audio_split_isolation,
)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", binascii.crc32(tag + data) & 0xFFFFFFFF)


def _write_valid_png(path: Path, width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (40, 120, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if HAS_PIL:
        Image.new("RGB", (width, height), rgb).save(path, format="PNG")
        return
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    idat = zlib.compress(row * height)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def _write_valid_jpeg(path: Path, width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (180, 60, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if HAS_PIL:
        Image.new("RGB", (width, height), rgb).save(path, format="JPEG")
        return
    # Minimal valid SOI + APP0 + SOF0 (8-bit, height, width, 3 components) + SOS + EOI for pure-Python parser
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0_body = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", 2 + len(sof0_body)) + sof0_body
    sos = b"\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00\x00"
    path.write_bytes(b"\xff\xd8" + app0 + sof0 + sos + b"\xff\xd9")


def _write_valid_wav(path: Path, *, sample_rate: int = 16_000, duration_sec: float = 0.25, freq_hz: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(sample_rate * duration_sec)
    samples = [
        int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
        for i in range(nframes)
    ]
    raw = struct.pack("<" + "h" * len(samples), *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def _build_fixture_oxford_pet(pet_root: Path, *, include_decoy_annotations_images: bool = True) -> None:
    images_dir = pet_root / "images"
    ann_dir = pet_root / "annotations"
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    if include_decoy_annotations_images:
        # Simulate the broken path (`oxford_pet/annotations/images`) so tests prove we ignore it!
        decoy = ann_dir / "images"
        decoy.mkdir(parents=True, exist_ok=True)
        (decoy / "decoy_0.jpg").write_bytes(b"not_used")

    # Also drop a trimaps folder inside annotations
    (ann_dir / "trimaps").mkdir(parents=True, exist_ok=True)
    (ann_dir / "trimaps" / "Abyssinian_1.png").write_bytes(b"mask")

    trainval_lines = ["#Image CLASS-ID SPECIES BREED-ID"]
    test_lines = ["#Image CLASS-ID SPECIES BREED-ID"]

    specs = [
        ("Abyssinian", 1, 1, 1),
        ("Beagle", 2, 2, 1),
        ("Persian", 3, 1, 2),
    ]
    for breed, cid, sp, bid in specs:
        # Mix JPG, JPEG, and PNG formats + AppleDouble junk file
        _write_valid_jpeg(images_dir / f"{breed}_1.jpg", width=16, height=16)
        _write_valid_jpeg(images_dir / f"{breed}_2.jpeg", width=16, height=16)
        _write_valid_png(images_dir / f"{breed}_3.png", width=16, height=16)
        _write_valid_jpeg(images_dir / f"{breed}_4.jpg", width=16, height=16)
        (images_dir / f"._{breed}_1.jpg").write_bytes(b"appledouble")
        trainval_lines.append(f"{breed}_1 {cid} {sp} {bid}")
        trainval_lines.append(f"{breed}_2 {cid} {sp} {bid}")
        trainval_lines.append(f"{breed}_3 {cid} {sp} {bid}")
        test_lines.append(f"{breed}_4 {cid} {sp} {bid}")

    # Inject one corrupt image that matches an annotation ID to ensure graceful rejection
    (images_dir / "Abyssinian_999.jpg").write_bytes(b"corrupt_not_an_image")
    trainval_lines.append("Abyssinian_999 1 1 1")

    (ann_dir / "trainval.txt").write_text("\n".join(trainval_lines) + "\n", encoding="utf-8")
    (ann_dir / "test.txt").write_text("\n".join(test_lines) + "\n", encoding="utf-8")


def _build_fixture_audio_dataset(audio_root: Path) -> None:
    speakers = ["spkA", "spkB", "spkC", "spkD", "spkE", "spkF"]
    labels = ["yes", "no", "up"]
    for s_idx, spk in enumerate(speakers):
        for l_idx, lbl in enumerate(labels):
            wav_p = audio_root / lbl / f"{spk}_nohash_{s_idx}_{l_idx}.wav"
            _write_valid_wav(wav_p, freq_hz=300.0 + 110.0 * l_idx + 10.0 * s_idx)

    # Also add corrupt & silent WAVs + background noise dir that must never leak or pass validation
    (audio_root / "yes" / "bad_nohash_0.wav").write_bytes(b"not_a_wav")
    with wave.open(str(audio_root / "no" / "silent_nohash_0.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(b"\x00\x00" * 4000)
    _write_valid_wav(audio_root / "_background_noise_" / "noise.wav")


class Stage81PurePythonTests(unittest.TestCase):
    def test_oxford_pet_avoids_annotations_images_decoy_and_matches_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pet_root = Path(td) / "oxford_pet"
            _build_fixture_oxford_pet(pet_root, include_decoy_annotations_images=True)

            resolved = resolve_oxford_pet_paths(pet_root)
            self.assertEqual(resolved["images_dir"].resolve(), (pet_root / "images").resolve())
            self.assertNotIn("annotations", {p.lower() for p in resolved["images_dir"].parts})

            ds = discover_oxford_pet_dataset(pet_root, seed=42, val_fraction=0.34)
            self.assertEqual(ds["num_classes"], 3)
            self.assertEqual(sorted(ds["class_to_idx"].values()), [0, 1, 2])
            # 3 trainval * 3 classes = 9 valid trainval; 1 unreadable Abyssinian_999 skipped; 3 test
            self.assertEqual(ds["stats"]["unreadable_count"], 1)
            self.assertEqual(ds["stats"]["train_count"] + ds["stats"]["val_count"], 9)
            self.assertEqual(ds["stats"]["test_count"], 3)
            self.assertGreater(ds["stats"]["train_count"], 0)
            self.assertGreater(ds["stats"]["val_count"], 0)

    def test_missing_or_empty_vision_dataset_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                discover_oxford_pet_dataset(missing)

            only_decoy = Path(td) / "pet_decoy"
            (only_decoy / "annotations" / "images").mkdir(parents=True)
            (only_decoy / "annotations" / "trainval.txt").write_text("Abyssinian_1 1 1 1\n", encoding="utf-8")
            _write_valid_jpeg(only_decoy / "annotations" / "images" / "Abyssinian_1.jpg")
            with self.assertRaises(FileNotFoundError):
                discover_oxford_pet_dataset(only_decoy)

    def test_validate_image_file_rejects_corrupt_and_small(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "corrupt.jpg"
            p_bad.write_bytes(b"corrupt_bytes_1234567890")
            ok, reason, _ = validate_image_file(p_bad)
            self.assertFalse(ok)
            self.assertTrue(reason)

            p_png = Path(td) / "good.png"
            _write_valid_png(p_png, width=12, height=12)
            ok_png, _, dims = validate_image_file(p_png)
            self.assertTrue(ok_png)
            self.assertEqual(dims, (12, 12))

    def test_wav_validation_and_speaker_separated_audio_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            audio_root = Path(td) / "speech_commands"
            _build_fixture_audio_dataset(audio_root)

            bad_ok, bad_reason, _ = validate_wav_file(audio_root / "yes" / "bad_nohash_0.wav")
            self.assertFalse(bad_ok)
            self.assertIn("wav", bad_reason)

            sil_ok, sil_reason, _ = validate_wav_file(audio_root / "no" / "silent_nohash_0.wav")
            self.assertFalse(sil_ok)
            self.assertIn("silent", sil_reason)

            ds = discover_audio_dataset(audio_root, seed=42)
            splits = ds["splits"]
            self.assertEqual(ds["num_classes"], 3)
            self.assertGreaterEqual(ds["stats"]["invalid_wav_count"], 2)

            tr_spk = {r.speaker_id for r in splits["train"]}
            va_spk = {r.speaker_id for r in splits["val"]}
            te_spk = {r.speaker_id for r in splits["test"]}
            self.assertEqual(len(tr_spk & va_spk), 0)
            self.assertEqual(len(tr_spk & te_spk), 0)
            self.assertEqual(len(va_spk & te_spk), 0)
            self.assertEqual(extract_speaker_id(Path("a/b/abc123_nohash_2.wav")), "abc123")

    def test_fsdd_layout_and_speaker_separated_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fsdd_root = Path(td) / "fsdd"
            speakers = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
            for s_idx, spk in enumerate(speakers):
                for digit in range(4):
                    _write_valid_wav(
                        fsdd_root / "recordings" / f"{digit}_{spk}_{s_idx}.wav",
                        sample_rate=8_000,
                        duration_sec=0.2,
                        freq_hz=250.0 + 90.0 * digit,
                    )
            ds = discover_audio_dataset(fsdd_root, seed=42)
            self.assertEqual(ds["num_classes"], 4)
            self.assertEqual(sorted(ds["class_to_idx"].keys()), ["0", "1", "2", "3"])
            splits = ds["splits"]
            tr_spk = {r.speaker_id for r in splits["train"]}
            va_spk = {r.speaker_id for r in splits["val"]}
            te_spk = {r.speaker_id for r in splits["test"]}
            self.assertEqual(len(tr_spk & va_spk), 0)
            self.assertEqual(len(tr_spk & te_spk), 0)
            self.assertEqual(len(va_spk & te_spk), 0)
            self.assertEqual(len(tr_spk) + len(va_spk) + len(te_spk), 6)

    def test_audio_leakage_and_insufficient_speakers_rejected(self) -> None:
        few_records = [
            AudioRecord("c1", "a.wav", "spk1", "yes", 0, 16000, 0.5),
            AudioRecord("c2", "b.wav", "spk2", "no", 1, 16000, 0.5),
        ]
        with self.assertRaises(Stage81DatasetError):
            build_speaker_separated_audio_splits(few_records)

        r1 = AudioRecord("c1", "/tmp/a.wav", "spk_shared", "yes", 0, 16000, 0.5, "train")
        r2 = AudioRecord("c2", "/tmp/b.wav", "spk_shared", "no", 1, 16000, 0.5, "val")
        r3 = AudioRecord("c3", "/tmp/c.wav", "spk_other", "up", 2, 16000, 0.5, "test")
        with self.assertRaises(Stage81DatasetError):
            verify_audio_split_isolation([r1], [r2], [r3])

    def test_checkpoint_extraction_and_compatibility_audit(self) -> None:
        payload = {"model_state": {"a.weight": [1, 2], "b.bias": [1]}}
        key, sd = extract_model_state_dict(payload)
        self.assertEqual(key, "model_state")
        self.assertEqual(set(sd.keys()), {"a.weight", "b.bias"})

        audit_bad = audit_checkpoint_compatibility(
            {"a.weight": (4, 4), "c.weight": (2, 2)},
            {"a.weight": (8, 4), "b.bias": (2,)},
        )
        self.assertFalse(audit_bad["compatible"])
        self.assertEqual(audit_bad["missing_keys"], ["c.weight"])
        self.assertEqual(audit_bad["unexpected_keys"], ["b.bias"])
        self.assertEqual(audit_bad["shape_mismatches"][0]["key"], "a.weight")

        self.assertEqual(
            detect_encoder_kind_from_state_keys(["patch_embed.weight", "proj_head.weight"]),
            "frontier_vision",
        )
        self.assertEqual(
            detect_encoder_kind_from_state_keys(["in_proj.weight", "blocks.0.dw_conv.weight"]),
            "frontier_audio",
        )

    def test_stage8_1_output_dir_protects_stage7(self) -> None:
        cfg_bad = Stage81Config(
            run_name="",
            output_dir="artifacts/major_execution_v2/multimodal_checkpoints",
        )
        with self.assertRaises(ValueError):
            cfg_bad.resolve_output_run_dir()

    def test_part1_and_part2_cli_and_notebook_alignment(self) -> None:
        cli_src = (ROOT / "scripts" / "run_stage8_1.py").read_text(encoding="utf-8")
        ast.parse(cli_src)
        self.assertIn("prepare_stage8_1_part1", cli_src)
        self.assertIn("run_stage8_1_part2", cli_src)

        nb = json.loads((ROOT / "notebooks" / "brainstine_stage8_1_multimodal_colab.ipynb").read_text(encoding="utf-8"))
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 2)
        for src in code_cells:
            ast.parse(src)
        self.assertIn("STAGE8_1_CFG", code_cells[0])
        self.assertIn("part1_state = prepare_stage8_1_part1(STAGE8_1_CFG)", code_cells[0])
        self.assertIn("run_stage8_1_part2(part1_state)", code_cells[1])
        self.assertNotIn("annotations/images", "\n".join(code_cells))

    def test_cli_part1_only_execution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            pet_root = base / "oxford_pet"
            audio_root = base / "speech_commands"
            _build_fixture_oxford_pet(pet_root)
            _build_fixture_audio_dataset(audio_root)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_stage8_1.py"),
                    "--oxford-pet-dir",
                    str(pet_root),
                    "--audio-dir",
                    str(audio_root),
                    "--output-dir",
                    str(base / "stage8_1_out"),
                    "--no-stage7-ckpts",
                    "--part1-only",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["phase"], "part1_ready")
            self.assertTrue(payload["vision_paths"]["images_dir"].endswith("/images"))
            self.assertEqual(payload["vision_num_classes"], 3)
            self.assertEqual(payload["audio_num_classes"], 3)


@unittest.skipUnless(HAS_TORCH and HAS_PIL, "Requires PyTorch and Pillow")
class Stage81TorchTests(unittest.TestCase):
    def test_empty_dataset_rejected_before_dataloader(self) -> None:
        with self.assertRaises(Stage81DatasetError):
            build_safe_dataloader([], batch_size=4, split_name="empty_check")

    def test_strict_stage7_restore_preserves_tensors_and_catches_mismatch(self) -> None:
        from brainstine.frontier_vision import FrontierVisionConfig, FrontierVisionEncoder

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "stage7_vis.pt"
            orig = FrontierVisionEncoder(FrontierVisionConfig.tiny_debug())
            torch.save({"model_state": orig.state_dict()}, ckpt_p)

            restored_model, info = build_stage8_1_vision_model(
                num_classes=3,
                stage7_ckpt_path=ckpt_p,
            )
            self.assertTrue(info["all_tensors_exact_match"])
            for k, v in orig.state_dict().items():
                self.assertTrue(torch.equal(v, restored_model.backbone.state_dict()[k]))

            # Wrong architecture shape must fail strictly rather than silently dropping weights
            wrong_model = FrontierVisionEncoder(FrontierVisionConfig(image_size=56, patch_size=14, d_model=128, n_layers=2, n_heads=4, d_ff=256, embed_dim=128))
            with self.assertRaises(CheckpointCompatibilityError):
                load_stage7_checkpoint_strict(ckpt_p, wrong_model)

    def test_end_to_end_cpu_stage8_1_training_save_and_strict_reload(self) -> None:
        from brainstine.frontier_audio import FrontierAudioEncoder, FrontierAudioEncoderConfig
        from brainstine.frontier_vision import FrontierVisionConfig, FrontierVisionEncoder

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            pet_root = base / "oxford_pet"
            audio_root = base / "speech_commands"
            _build_fixture_oxford_pet(pet_root)
            _build_fixture_audio_dataset(audio_root)

            stage7_dir = base / "stage7_ckpts"
            stage7_dir.mkdir()
            s7_vis = FrontierVisionEncoder(FrontierVisionConfig.tiny_debug())
            s7_aud = FrontierAudioEncoder(FrontierAudioEncoderConfig.tiny_debug())
            vis_ckpt = stage7_dir / "frontier_vision_dev.pt"
            aud_ckpt = stage7_dir / "audio_encoders_dev.pt"
            torch.save({"model_state": s7_vis.state_dict()}, vis_ckpt)
            torch.save({"frontier_audio_encoder": s7_aud.state_dict()}, aud_ckpt)
            vis_sha_before = sha256_file(vis_ckpt)
            aud_sha_before = sha256_file(aud_ckpt)

            cfg = Stage81Config(
                run_name="test_run",
                seed=42,
                cpu_only=True,
                oxford_pet_dir=str(pet_root),
                audio_dir=str(audio_root),
                stage7_vision_ckpt=str(vis_ckpt),
                stage7_audio_ckpt=str(aud_ckpt),
                output_dir=str(base / "stage8_1_outputs"),
                vision_epochs=2,
                vision_batch_size=4,
                audio_epochs=2,
                audio_batch_size=4,
            )
            results = run_stage8_1_pipeline(cfg)

            self.assertEqual(sha256_file(vis_ckpt), vis_sha_before)
            self.assertEqual(sha256_file(aud_ckpt), aud_sha_before)
            self.assertTrue(results["vision"]["reload_verification"]["strict_reload_passed"])
            self.assertTrue(results["vision"]["reload_verification"]["predictions_identical"])
            self.assertTrue(results["audio"]["reload_verification"]["strict_reload_passed"])
            self.assertTrue(results["audio"]["reload_verification"]["predictions_identical"])

            run_dir = Path(results["run_dir"])
            self.assertTrue((run_dir / "class_mappings.json").is_file())
            self.assertTrue((run_dir / "stage8_1_results.json").is_file())
            self.assertTrue((run_dir / "vision" / "stage8_1_vision_final.pt").is_file())
            self.assertTrue((run_dir / "audio" / "stage8_1_audio_final.pt").is_file())


if __name__ == "__main__":
    unittest.main()
