from argparse import Namespace

from scripts import system_evaluate


def test_classify_pytest_keeps_skips_separate_from_passes():
    status, counts = system_evaluate.classify_pytest("10 passed, 2 skipped in 1.2s", 0)
    assert status == "PARTIAL"
    assert counts["passed"] == 10
    assert counts["skipped"] == 2


def test_classify_pytest_failure_and_empty_run():
    assert system_evaluate.classify_pytest("1 failed, 9 passed", 1)[0] == "PARTIAL"
    assert system_evaluate.classify_pytest("", 0)[0] == "BLOCKED"


def test_log_redaction_removes_secrets_and_sensitive_lines():
    result = system_evaluate.redact(
        "OPENROUTER_API_KEY=sk-secret-value\nBearer abc.def\nquestion: private text\nordinary error",
        ["sk-secret-value"],
    )
    assert "sk-secret-value" not in result
    assert "abc.def" not in result
    assert "private text" not in result
    assert "ordinary error" in result


def test_junit_sanitizer_removes_captured_output(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        '<testsuites><testsuite><testcase name="safe"><system-out>patient: private</system-out>'
        '<failure message="ordinary failure">OPENROUTER_API_KEY=secret-value</failure>'
        '</testcase></testsuite></testsuites>', encoding="utf-8",
    )
    system_evaluate.sanitize_junit(report, ["secret-value"])
    content = report.read_text(encoding="utf-8")
    assert "system-out" not in content
    assert "private" not in content
    assert "secret-value" not in content
    assert "ordinary failure" in content


def test_default_run_does_not_schedule_live_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(system_evaluate, "RUNTIME", tmp_path)
    commands = []

    def fake_run(name, command, **kwargs):
        commands.append((name, command))
        return {"name": name, "status": "PASS", "exit_code": 0, "counts": {"passed": 3}}

    monkeypatch.setattr(system_evaluate, "_run_command", fake_run)
    args = Namespace(real_cv=False, openrouter_diagnostic=False, openrouter_corpus=False,
                     repeats=1, timeout=60)
    report = system_evaluate.run(args)
    assert [name for name, _ in commands] == ["regression"]
    assert [row["status"] for row in report["stages"] if row["status"] == "NOT_RUN"] == [
        "NOT_RUN", "NOT_RUN", "NOT_RUN", "NOT_RUN"]
    assert report["status"] == "PASS"
    evidence = next(path for path in tmp_path.iterdir() if path.is_dir())
    assert (evidence / "summary.json").is_file()
    assert (evidence / "report.md").is_file()
    assert (evidence / "manifest.json").is_file()


def test_live_stages_require_independent_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(system_evaluate, "RUNTIME", tmp_path)
    commands = []

    def fake_run(name, command, **kwargs):
        commands.append((name, command))
        return {"name": name, "status": "PASS", "exit_code": 0}

    monkeypatch.setattr(system_evaluate, "_run_command", fake_run)
    args = Namespace(real_cv=True, openrouter_diagnostic=True, openrouter_corpus=True,
                     repeats=2, timeout=60)
    system_evaluate.run(args)
    names = [name for name, _ in commands]
    assert names == ["regression", "real_cv", "openrouter_diagnostic", "openrouter_corpus"]
    corpus_command = dict(commands)["openrouter_corpus"]
    assert "--judge-labels" in corpus_command
    assert "2" in corpus_command
