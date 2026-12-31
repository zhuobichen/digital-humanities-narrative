"""Exercise CLI and ASGI entry points without credentials or network."""
from datetime import datetime
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest
from typer.testing import CliRunner

from src.base.character_dict import DICT_MAP
from src.models import TimeInfo


@pytest.fixture
def entry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TASKS_DB_PATH", ":memory:")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    import ai_cli
    from src.api import main
    store = main.TaskStore(str(tmp_path / "tasks.db"))
    monkeypatch.setattr(main, "tasks_db", store)
    monkeypatch.setattr(ai_cli, "time", SimpleNamespace(sleep=lambda _: None, strftime=lambda _: "fixed"))
    try:
        yield ai_cli, main
    finally:
        store.close()


@pytest.mark.parametrize("data,flags", [
    (b" \n", []), (b"abcdef", ["--book", "typo"]),
    (b"abcdef", ["--output", "../result"]), (b"\xff", []),
])
def test_cli_rejects_invalid_input_before_analysis(entry, data, flags):
    cli, _ = entry
    Path("book.txt").write_bytes(data)
    with pytest.MonkeyPatch.context() as mp:
        pipeline = Mock()
        mp.setattr(cli, "run_analysis", pipeline)
        result = CliRunner().invoke(cli.app, ["analyze", "book.txt", *flags])
        assert result.exit_code in (1, 2) and isinstance(result.exception, SystemExit)
        pipeline.assert_not_called()


def test_cli_preserves_short_lines_and_report_pairs(entry, monkeypatch):
    cli, _ = entry
    Path("book.txt").write_text("刘备。\n\n张飞。", encoding="utf-8")
    instance = Mock()
    instance.run.return_value = SimpleNamespace(
        network_analysis=None, destiny_predictions={}, story="report", model_dump_json=lambda **kw: '{"ok":1}')
    monkeypatch.setattr(cli, "NarrativePipeline", lambda **kw: instance)
    monkeypatch.setattr(cli, "render_network_table", lambda *_: None)
    folder = Path("outputs")
    folder.mkdir()
    old = folder / "book_fixed.json"
    old.write_text("old", encoding="utf-8")
    for _ in range(2):
        result = CliRunner().invoke(cli.app, ["analyze", "book.txt", "--book", "SANGUO"])
        assert result.exit_code == 0, result.exception
        instance.run.assert_called_with(["刘备。", "张飞。"], book="sanguo", verbose=False)
    assert old.read_text() == "old"
    reports = list(folder.glob("*.html"))
    assert len(reports) == 2
    for report in reports:
        assert json.loads(report.with_suffix(".json").read_text()) == {"ok": 1}


def test_api_stores_datetime_and_forwards_book(entry, monkeypatch):
    _, api = entry
    pipeline = Mock()
    pipeline.run.return_value = TimeInfo(type="absolute", text="date", timestamp=datetime(2025, 1, 2))
    monkeypatch.setattr(api, "NarrativePipeline", lambda **kw: pipeline)
    with TestClient(api.app) as client:
        response = client.post("/api/v1/tasks/upload", data={"book": "longzu"},
                               files={"file": ("case.txt", "路明非。\n楚子航。".encode())})
        task = response.json()["task_id"]
        status = client.get(f"/api/v1/tasks/{task}/status").json()
        assert status["status"] == "completed", status
        assert client.get(f"/api/v1/tasks/{task}/results").json()["timestamp"] == "2025-01-02T00:00:00"
        pipeline.run.assert_called_once_with(["路明非。", "楚子航。"], book="longzu", verbose=False)


@pytest.mark.parametrize("book,data", [("typo", b"abcdef"), ("longzu", b" \n")])
def test_api_refuses_unusable_inputs_before_scheduling(entry, monkeypatch, book, data):
    _, api = entry
    callback = Mock()
    monkeypatch.setattr(api, "run_analysis_task", callback)
    with TestClient(api.app) as client:
        res = client.post("/api/v1/tasks/upload", data={"book": book}, files={"file": ("x.txt", data)})
        assert res.status_code == 400
        callback.assert_not_called()


def test_frontend_and_backend_book_lists_match():
    home = Path(__file__).resolve().parents[1] / "frontend/src/pages/Home.tsx"
    values = re.findall(r'<option value="([^"]+)"', home.read_text(encoding="utf-8"))
    assert sorted(values) == sorted(DICT_MAP)


def test_updates_from_two_connections_survive_reopening(entry, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    _, api = entry
    path = str(tmp_path / "workers.db")
    stores = [api.TaskStore(path), api.TaskStore(path)]
    try:
        stores[0].create({"task_id": "t"})
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(stores[i % 2].update, "t", **{f"field{i}": i}) for i in range(40)]
            for job in jobs:
                job.result(timeout=10)
        with pytest.raises(TypeError):
            stores[0].update("t", broken=object())
        stores[1].update("t", finished=True)
    finally:
        for store in stores:
            store.close()
    restored = api.TaskStore(path)
    try:
        expected = {f"field{i}": i for i in range(40)}
        assert restored.get("t") == {"task_id": "t", "finished": True, **expected}
    finally:
        restored.close()
