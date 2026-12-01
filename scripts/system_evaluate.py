"""Offline-first, repeatable end-to-end acceptance runner.

The runner records operational evidence only. It does not claim clinical accuracy.
Live OpenRouter evaluation is deliberately separated behind an explicit flag.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime" / "system_evaluation"
ENV_SECRET = re.compile(r"(?i)(OPENROUTER_API_KEY|API_KEY|TOKEN|SECRET)(\s*[=:]\s*)([^\s,;]+)")
BEARER = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~-]+")
SENSITIVE_LINE = re.compile(r"(?i)(prompt|corpus|patient|query|question|answer|evidence|document text)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def redact(text: str, secrets: list[str] | None = None) -> str:
    for secret in secrets or []:
        if secret and len(secret) >= 8:
            text = text.replace(secret, "[REDACTED]")
    text = ENV_SECRET.sub(r"\1\2[REDACTED]", text)
    text = BEARER.sub(r"\1[REDACTED]", text)
    return "\n".join("[REDACTED SENSITIVE OUTPUT]" if SENSITIVE_LINE.search(line) else line
                     for line in text.splitlines())


def sanitize_junit(path: Path, secrets: list[str] | None = None) -> None:
    """Keep JUnit structure while dropping captured output and filtering messages."""
    if not path.is_file():
        return
    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError):
        path.write_text("JUnit report could not be safely parsed; details omitted.\n", encoding="utf-8")
        return
    root = tree.getroot()
    for node in root.iter():
        for child in list(node):
            if child.tag.rsplit("}", 1)[-1] in {"system-out", "system-err"}:
                node.remove(child)
        if node.text:
            node.text = redact(node.text, secrets)
        for key, value in tuple(node.attrib.items()):
            node.attrib[key] = redact(value, secrets)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def classify_pytest(output: str, returncode: int) -> tuple[str, dict[str, int]]:
    counts = {name: 0 for name in ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")}
    matches = re.findall(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)", output)
    for amount, label in matches:
        label = "errors" if label == "error" else label
        counts[label] += int(amount)
    if returncode != 0 or counts["failed"] or counts["errors"]:
        return "PARTIAL", counts
    if not counts["passed"] and not counts["skipped"]:
        return "BLOCKED", counts
    if counts["skipped"] or counts["xfailed"] or counts["xpassed"]:
        return "PARTIAL", counts
    return "PASS", counts


def _git_state() -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True,
                                  timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--short")
    return {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
            "working_tree": "clean" if status == "" else "dirty" if status is not None else "unknown",
            "changed_path_count": len(status.splitlines()) if status is not None else None}


def _inventory() -> dict:
    packages = ("pytest", "gradio", "torch", "torchvision", "playwright", "chromadb", "ragas")
    dependencies = {}
    for package in packages:
        try:
            spec = importlib.util.find_spec(package)
            dependencies[package] = bool(spec)
        except (ImportError, ValueError):
            dependencies[package] = False
    registry_path = ROOT / "config" / "models.json"
    registry = {"path": "config/models.json", "exists": registry_path.is_file(), "entries": []}
    if registry_path.is_file():
        try:
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            for row in data.get("models", []):
                artifact = ROOT / row["checkpoint_path"]
                registry["entries"].append({
                    "module": row.get("module"), "version": row.get("version"),
                    "active": bool(row.get("active")), "artifact_exists": artifact.is_file(),
                    "expected_sha256": row.get("sha256"),
                    "actual_sha256": sha256(artifact) if artifact.is_file() else None,
                    "checksum_matches": sha256(artifact) == row.get("sha256") if artifact.is_file() else False,
                })
        except (OSError, ValueError, TypeError, KeyError):
            registry["error"] = "registry_invalid_or_unreadable"
    return {"python": platform.python_version(), "platform": platform.platform(),
            "python_executable": sys.executable, "dependencies_available": dependencies,
            "registry": registry,
            "rag_config_exists": (ROOT / "config/rag.local.json").is_file(),
            "rag_corpus_consent_exists": (ROOT / "data/rag/local_indexing_consent.json").is_file()}


def _run_command(name: str, command: list[str], *, env: dict[str, str], timeout: int,
                 log_path: Path, secrets: list[str]) -> dict:
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True,
                                timeout=timeout, check=False)
        output = result.stdout + ("\n" if result.stdout and result.stderr else "") + result.stderr
        sanitized = redact(output, secrets)
        log_path.write_text(sanitized[-200_000:], encoding="utf-8")
        for junit_path in log_path.parent.glob("*junit*.xml"):
            sanitize_junit(junit_path, secrets)
        if name == "regression":
            status, counts = classify_pytest(output, result.returncode)
        else:
            status, counts = ("PASS" if result.returncode == 0 else "PARTIAL"), {}
        return {"name": name, "status": status, "exit_code": result.returncode,
                "duration_seconds": round(time.monotonic() - started, 3),
                "counts": counts, "log": str(log_path.relative_to(ROOT))}
    except subprocess.TimeoutExpired as exc:
        partial = (exc.stdout or b"") + (exc.stderr or b"")
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        log_path.write_text(redact(partial, secrets)[-200_000:], encoding="utf-8")
        for junit_path in log_path.parent.glob("*junit*.xml"):
            sanitize_junit(junit_path, secrets)
        return {"name": name, "status": "BLOCKED", "reason": "timeout",
                "duration_seconds": round(time.monotonic() - started, 3),
                "log": str(log_path.relative_to(ROOT))}
    except OSError as exc:
        log_path.write_text(type(exc).__name__, encoding="utf-8")
        return {"name": name, "status": "BLOCKED", "reason": "process_start_failed",
                "log": str(log_path.relative_to(ROOT))}


def _stage_not_run(name: str, reason: str) -> dict:
    return {"name": name, "status": "NOT_RUN", "reason": reason}


def _overall(stages: list[dict]) -> str:
    states = [stage["status"] for stage in stages]
    if "BLOCKED" in states:
        return "BLOCKED"
    if "PARTIAL" in states:
        return "PARTIAL"
    return "PASS" if all(state in {"PASS", "NOT_RUN"} for state in states) else "PARTIAL"


def _markdown(report: dict) -> str:
    lines = ["# System acceptance report", "", f"- Status: **{report['status']}**",
             f"- Started (UTC): `{report['started_at']}`", f"- Git: `{report['git']['branch']}` / `{report['git']['head']}`",
             f"- Working tree: **{report['git']['working_tree']}** ({report['git']['changed_path_count']} changed paths)",
             "", "## Stages", "", "| Stage | Status | Details |", "| --- | --- | --- |"]
    for stage in report["stages"]:
        details = stage.get("reason", "")
        if "counts" in stage:
            details = ", ".join(f"{key}: {value}" for key, value in stage["counts"].items() if value)
        elif "exit_code" in stage:
            details = f"exit {stage['exit_code']}; {stage.get('duration_seconds', 0)}s"
        lines.append(f"| {stage['name']} | **{stage['status']}** | {details or '—'} |")
    lines += ["", "## Human acceptance", "", "- [ ] Reviewer confirmed expected user workflows in the running app.",
              "- [ ] Reviewer checked research disclaimer and absence of diagnostic claims.",
              "- [ ] Reviewer confirmed no patient identifiers or secrets appear in evidence.",
              "- [ ] Reviewer reviewed RAG citations and human-review labels where applicable.",
              "", "This report records software and operational evidence. It does not establish clinical accuracy.", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict:
    started = datetime.now(UTC)
    run_dir = RUNTIME / started.strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    secrets = [value for key, value in os.environ.items() if "KEY" in key.upper() or "TOKEN" in key.upper()]
    inventory, git = _inventory(), _git_state()
    active_artifacts = [row for row in inventory["registry"].get("entries", []) if row.get("active")]
    registry_ok = (inventory["registry"].get("exists") and not inventory["registry"].get("error")
                   and bool(active_artifacts)
                   and all(row.get("artifact_exists") and row.get("checksum_matches") for row in active_artifacts))
    stages = [{"name": "preflight", "status": "PASS" if registry_ok else "BLOCKED",
               "reason": None if registry_ok else "active_model_registry_or_artifact_invalid",
               "git": git, "python": inventory["python"],
               "registry_entries": len(inventory["registry"].get("entries", [])),
               "active_artifacts_valid": registry_ok}]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    # Keep the full regression suite offline even when an explicit live stage is selected.
    env.pop("RAG_LIVE_TESTS", None)
    # Real model inference runs only in the dedicated --real-cv stage below.
    for key in ("WP_CV4_REAL", "WP2_SMOKE_CHECKPOINT", "WP2_SMOKE_IMAGE", "WP2_SMOKE_DEVICE"):
        env.pop(key, None)
    pytest = [sys.executable, "-m", "pytest", "-q", "-ra", "--tb=no",
              "--basetemp", str(run_dir / "pytest-tmp"), "--junitxml", str(run_dir / "junit.xml"), "tests"]
    stages.append(_run_command("regression", pytest, env=env, timeout=args.timeout,
                               log_path=run_dir / "regression.log", secrets=secrets))

    if args.real_cv:
        cv_env = env.copy()
        cv_env.update(WP_CV4_REAL="1", WP2_SMOKE_CHECKPOINT=str(ROOT / "model_store/segformer/real_only/best.pt"),
                      WP2_SMOKE_IMAGE=str(ROOT / "model_store/wp2-verification/dermoscopy.jpg"), WP2_SMOKE_DEVICE="cpu",
                      LESION_MODEL_REGISTRY=str(ROOT / "config/models.json"), LESION_SEGFORMER_DEVICE="cpu",
                      LESION_DETECTION_DEVICE="cpu")
        cv = [sys.executable, "-m", "pytest", "-q", "-ra", "--tb=no", "--basetemp",
              str(run_dir / "cv-pytest-tmp"), "--junitxml", str(run_dir / "cv-junit.xml"),
              "tests/test_e123_integration.py", "tests/test_wp2_application.py"]
        stages.append(_run_command("real_cv", cv, env=cv_env, timeout=args.timeout,
                                   log_path=run_dir / "real-cv.log", secrets=secrets))
    else:
        stages.append(_stage_not_run("real_cv", "requires --real-cv; loads local checkpoints and may use substantial CPU/RAM"))

    if args.openrouter_diagnostic:
        cmd = [sys.executable, "-m", "app.rag.cloud.diagnostics", "--live"]
        stages.append(_run_command("openrouter_diagnostic", cmd, env=env, timeout=args.timeout,
                                   log_path=run_dir / "openrouter-diagnostic.log", secrets=secrets))
    else:
        stages.append(_stage_not_run("openrouter_diagnostic", "requires --openrouter-diagnostic; sends one synthetic embedding request"))

    if args.openrouter_corpus:
        rag = [sys.executable, "scripts/rag_evaluate.py", "--judge-labels", "--repeats", str(args.repeats),
               "--output-dir", str(run_dir / "rag-evaluation")]
        stages.append(_run_command("openrouter_corpus", rag, env=env, timeout=args.timeout,
                                   log_path=run_dir / "openrouter-corpus.log", secrets=secrets))
    else:
        stages.append(_stage_not_run("openrouter_corpus", "requires --openrouter-corpus; sends consented corpus and questions to OpenRouter and may incur cost"))

    stages.append(_stage_not_run("human_review", "complete the checklist in report.md"))
    status = _overall(stages)
    finished = datetime.now(UTC)
    report = {"schema_version": 1, "status": status,
              "started_at": started.isoformat(), "finished_at": finished.isoformat(),
              "duration_seconds": round((finished - started).total_seconds(), 3),
              "git": git, "environment": inventory, "stages": stages,
              "evidence_directory": str(run_dir.relative_to(ROOT))}
    (run_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "files": {path.name: sha256(path) for path in run_dir.iterdir() if path.is_file()},
        "generated_at": finished.isoformat()}, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-cv", action="store_true", help="Run actual local checkpoint inference tests")
    parser.add_argument("--openrouter-diagnostic", action="store_true", help="Send one synthetic embedding diagnostic request")
    parser.add_argument("--openrouter-corpus", action="store_true", help="Run corpus RAG evaluation and LLM judge; may incur API cost")
    parser.add_argument("--repeats", type=int, default=1, help="Retrieval repeats for opted-in corpus evaluation (default: 1)")
    parser.add_argument("--timeout", type=int, default=1800, help="Timeout per test/evaluation subprocess in seconds")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.repeats > 10:
        parser.error("--repeats must be between 1 and 10")
    if args.timeout < 1 or args.timeout > 86400:
        parser.error("--timeout must be between 1 and 86400")
    report = run(args)
    print(f"Acceptance {report['status']}: {report['evidence_directory']}")
    for stage in report["stages"]:
        print(f"{stage['name']}: {stage['status']}")
    return 0 if report["status"] in {"PASS", "PARTIAL"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
