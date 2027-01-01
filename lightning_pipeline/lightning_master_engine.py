
import os
import re
import json
import time
import hashlib
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse


class LightningMasterEngine:

    def __init__(self, workspace, targets):
        self.workspace = Path(workspace)
        self.targets = dict(targets)

        self.download_dir = self.workspace / "downloads" / "verified"
        self.partial_dir = self.workspace / "downloads" / "partial"
        self.monitor_dir = self.workspace / "monitoring"
        self.manifest_dir = self.workspace / "manifests"
        self.log_dir = self.workspace / "logs"
        self.recovery_dir = self.workspace / "recovery"

        for directory in [
            self.download_dir,
            self.partial_dir,
            self.monitor_dir,
            self.manifest_dir,
            self.log_dir,
            self.recovery_dir
        ]:
            directory.mkdir(parents=True, exist_ok=True)

        self.state_file = self.manifest_dir / "pipeline_state.json"

    def now(self):
        return datetime.now(timezone.utc).isoformat()

    def load_state(self):
        if not self.state_file.exists():
            return {
                "status": "INITIALIZED",
                "releases": {},
                "families": {},
                "training_jobs": {},
                "last_release": None
            }

        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def save_state(self, state):
        state["updated_at"] = self.now()

        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(state, indent=2),
            encoding="utf-8"
        )
        os.replace(temporary, self.state_file)

    def log(self, message, level="INFO"):
        record = {
            "timestamp": self.now(),
            "level": level,
            "message": str(message)
        }

        path = self.log_dir / (
            "lightning_" + datetime.now(timezone.utc).strftime("%Y%m%d") + ".jsonl"
        )

        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def sha256(self, file_path):
        digest = hashlib.sha256()

        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(block)

        return digest.hexdigest()

    def verify_file(self, file_path, expected_sha256):
        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        actual = self.sha256(file_path)

        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                "SHA256 mismatch: " + str(file_path)
            )

        return {
            "verified": True,
            "file": str(file_path),
            "sha256": actual,
            "bytes": file_path.stat().st_size
        }

    def safe_filename(self, filename):
        name = Path(filename).name

        if not name or name in {".", ".."}:
            raise ValueError("Unsafe archive filename.")

        return name

    def fetch_text(self, url):
        if urlparse(url).scheme != "https":
            raise ValueError("Only HTTPS release sources are accepted.")

        request = urllib.request.Request(
            url,
            headers={"User-Agent": "LIGHTNING-Research-Pipeline/1.0"}
        )

        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read().decode("utf-8")

    def parse_sha256sums(self, text):
        results = {}

        for line in text.splitlines():
            line = line.strip()

            if not line:
                continue

            match = re.match(
                r"^([a-fA-F0-9]{64})\\s+[* ]?(.+)$",
                line
            )

            if match:
                digest = match.group(1).lower()
                filename = self.safe_filename(match.group(2).strip())
                results[filename] = digest

        if not results:
            raise ValueError("No valid SHA256 entries found.")

        return results

    def download_verified(self, url, filename, expected_sha256,
                          timeout=120):

        filename = self.safe_filename(filename)

        if urlparse(url).scheme != "https":
            raise ValueError("Archive URL must use HTTPS.")

        final_path = self.download_dir / filename
        partial_path = self.partial_dir / (filename + ".part")

        if final_path.exists():
            try:
                result = self.verify_file(final_path, expected_sha256)
                self.log("Previously verified archive reused: " + filename)
                return result
            except Exception:
                raise RuntimeError(
                    "Existing verified archive failed checksum. "
                    "Preserving it for investigation."
                )

        existing_bytes = (
            partial_path.stat().st_size if partial_path.exists() else 0
        )

        headers = {
            "User-Agent": "LIGHTNING-Research-Pipeline/1.0"
        }

        if existing_bytes:
            headers["Range"] = f"bytes={existing_bytes}-"

        request = urllib.request.Request(url, headers=headers)

        self.log("Starting/resuming download: " + filename)

        with urllib.request.urlopen(request, timeout=timeout) as response:

            status = getattr(response, "status", None)

            if existing_bytes and status == 206:
                mode = "ab"
            else:
                # Server did not honor Range; restart partial download.
                mode = "wb"
                existing_bytes = 0

            with partial_path.open(mode) as output:
                while True:
                    block = response.read(8 * 1024 * 1024)

                    if not block:
                        break

                    output.write(block)
                    output.flush()

        result = self.verify_file(partial_path, expected_sha256)

        os.replace(partial_path, final_path)

        result["file"] = str(final_path)

        self.log("Archive checksum verified: " + filename)

        return result

    def discover_release(self, manifest_url):
        text = self.fetch_text(manifest_url)
        files = self.parse_sha256sums(text)

        release_id = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()[:20]

        return {
            "release_id": release_id,
            "manifest_url": manifest_url,
            "manifest_sha256": hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest(),
            "files": files,
            "discovered_at": self.now()
        }

    def record_release(self, release):
        state = self.load_state()

        release_id = release["release_id"]

        if release_id in state["releases"]:
            self.log("Release already recorded: " + release_id)
            return False

        state["releases"][release_id] = release
        state["last_release"] = release_id

        self.save_state(state)

        self.log("New release recorded: " + release_id)
        return True

    def readiness(self, family, verified_train_tokens,
                  validation_ok, tokenizer_ok,
                  shard_integrity_ok, leakage_ok):

        if family not in self.targets:
            raise ValueError("Unknown model family.")

        checks = {
            "validation": bool(validation_ok),
            "tokenizer": bool(tokenizer_ok),
            "shards": bool(shard_integrity_ok),
            "leakage": bool(leakage_ok)
        }

        ready = (
            all(checks.values())
            and verified_train_tokens >= self.targets[family]
        )

        return {
            "family": family,
            "verified_training_tokens": int(verified_train_tokens),
            "target": self.targets[family],
            "checks": checks,
            "training_ready": ready
        }

    def status(self):
        state = self.load_state()
        state.setdefault("releases", [])
        state.setdefault("last_release", None)

        return {
            "engine": "LIGHTNING Continuous Learning Pipeline",
            "workspace": str(self.workspace),
            "targets": self.targets,
            "releases_recorded": len(state.get("releases", [])),
            "last_release": state.get("last_release"),
            "automatic_training_enabled": False,
            "status": "FOUNDATION_ONLY"
        }


if __name__ == "__main__":
    import json

    root = Path(__file__).resolve().parent.parent

    engine = LightningMasterEngine(
        root,
        {
            "V1": 200_000_000,
            "V2": 800_000_000,
            "V3": 1_000_000_000
        }
    )

    print(json.dumps(engine.status(), indent=2))
