from __future__ import annotations

import tempfile
import copy
import json
import threading
import time
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import pandas as pd

from llm_pipeline.client import LLMClient
from llm_pipeline.runner import AnalysisCancelled
from llm_pipeline.config import FewShotExample, PromptConfig
from web_service import (
    blank_project, check_connection, connection_error_message, estimate_run, export_project, import_project, input_overview,
    list_runs, list_saved_projects, load_draft_state, load_run, load_saved_project,
    preview_prompt, preview_upload, result_frame, retry_failed_rows, run_project,
    save_draft_state, save_project, validate_project, generate_task_from_sample,
    judge_sample, calculate_metrics, save_assessment, load_assessment,
    generate_judge_from_sample,
    save_judge_combined, resumable_run, resumable_rows, clear_run_workspace,
)


class WebServiceTest(unittest.TestCase):
    def test_local_csv_path_streams_and_reopens_without_input_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            source = Path(temporary) / "large.csv"
            source.write_text("text\nhello\nworld\nagain\n", encoding="utf-8")
            project = blank_project()
            project.name = "Большой CSV"
            project.filename = source.name
            project.data = source
            project.model.input.input_fields = ["text"]
            project.model.chunk_size = 2
            progress = []
            with patch("web_service.PROJECTS_DIR", root):
                result = run_project(project, progress=lambda done, total: progress.append(done))
                self.assertEqual(progress[-1], 3)
                self.assertEqual(result.output_bytes, b"")
                self.assertEqual(len(result_frame(result)), 3)
                project_id = save_project(project, result, root=root)
                restored, previous = load_saved_project(project_id, root)
                self.assertIsInstance(restored.data, Path)
                self.assertTrue(previous.output_path.is_file())
                judged, _, _ = judge_sample(restored, previous, "", 2)
                self.assertEqual(len(judged), 2)
                self.assertIn("judge_accuracy_score", judged.columns)
                self.assertIn("text", judged.columns)
                combined = pd.read_csv(save_judge_combined(project_id, previous, judged, root))
                self.assertEqual(len(combined), 3)
                self.assertEqual(combined["judge_status"].notna().sum(), 2)

    def test_saving_large_draft_keeps_a_valid_source_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            source = Path(temporary) / "input.csv"
            source.write_text("text\nhello\nworld\n", encoding="utf-8")
            project = blank_project()
            project.name = "Черновик CSV"
            project.filename = source.name
            project.data = source
            project.model.input.input_fields = ["text"]
            project.model.chunk_size = 2
            project.model.output.results_file = "results.csv"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.MAX_UPLOAD_BYTES", 1):
                project_id = save_draft_state(project, {}, source.name, source, root=root)
                restored, _, _ = load_draft_state(project_id, root)
                self.assertIsInstance(restored.data, Path)
                result = run_project(restored)
                save_project(restored, result, project_id, root)
                self.assertEqual(restored.data, source.resolve())
                self.assertTrue(restored.data.is_file())
                self.assertFalse((root / project_id / "input.csv").exists())

    def test_huge_row_csv_uses_bounded_preview_and_estimated_overview(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "large.csv"
            row = b"a" * (1024 * 1024) + b"\n"
            with source.open("wb") as handle:
                handle.write(b"text\n")
                for _ in range(51):
                    handle.write(row)
            self.assertGreater(source.stat().st_size, 50 * 1024 * 1024)
            preview = preview_upload(source, source.name, n=5_000)
            overview = input_overview(source, source.name)
            self.assertEqual(len(preview), 20)
            self.assertEqual(list(preview.columns), ["text"])
            self.assertFalse(overview["rows_exact"])
            self.assertEqual(overview["sampled_rows"], 20)
            self.assertLessEqual(overview["recommended_chunk_rows"], 32)
            self.assertGreaterEqual(overview["rows"], 45)
            self.assertLessEqual(overview["rows"], 60)

    def test_progress_reports_completed_rows_for_packed_analysis_and_judge(self):
        self.project.model.pack_size = 2
        self.project.model.max_retries = 0
        analysis_progress = []
        result = run_project(self.project, progress=lambda done, total:
                             analysis_progress.append((done, total)))
        self.assertEqual(analysis_progress[-1], (2, 2))
        judge_progress = []
        judged, _, _ = judge_sample(self.project, result, "", 2,
                                    progress=lambda done, total:
                                    judge_progress.append((done, total)))
        self.assertEqual(judge_progress[-1], (2, 2))
        self.assertEqual(len(judged), 2)

    def test_generated_judge_uses_result_sample(self):
        result = run_project(self.project)
        self.project.model.provider = "openai"
        payload = {"criteria": [{"name": "accuracy", "prompt": "Точен ли ответ?"}],
                   "verdict_prompt": "Оцени итог", "verdict_options": ["хорошо", "плохо"]}
        with patch("openai.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
            generated = generate_judge_from_sample("Проверь точность", self.project,
                                                   result, "temporary-test-key")
            body = client.return_value.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        self.assertEqual(generated.criteria[0].prompt, "Точен ли ответ?")
        self.assertIn("sample_rows", body)

    def test_ai_task_uses_selected_columns_and_five_rows(self):
        project = blank_project()
        project.filename = "data.csv"
        project.data = ("text,private\n" + "".join(f"row{i},hidden{i}\n" for i in range(7))).encode()
        project.model.provider = "openai"
        payload = {"header": "Оцени содержание: {inputs}",
                   "columns": [{"name": "topic", "type": "text", "source": "llm",
                                "prompt": "Назови тему."}], "examples": []}
        with patch("openai.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
            generated = generate_task_from_sample("Какая тема?", project.data, project.filename,
                                                  0, ["text"], project.model, "temporary-test-key", 5)
            message = client.return_value.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        self.assertEqual(generated.columns[0].name, "topic")
        self.assertEqual(len(json.loads(message)["sample_rows"]), 5)
        self.assertNotIn("hidden", message)

    def test_separate_judge_metrics_and_reports(self):
        result = run_project(self.project)
        judged, judge_stats, histogram = judge_sample(self.project, result, "", 1)
        self.assertEqual(judge_stats["requested_rows"], 1)
        self.assertEqual(len(judged), 1)
        self.assertEqual(list(histogram.index), [1, 2, 3, 4, 5])
        summary, distribution = calculate_metrics(
            self.project, result, {"вывод": "text"}, {"вывод": ["fuzzy_mean"]})
        self.assertIn("fuzzy_mean", summary.columns)
        self.assertEqual(len(distribution), 2)
        _, exact_distribution = calculate_metrics(
            self.project, result, {"вывод": "text"}, {"вывод": ["exact_match"]})
        self.assertEqual(set(exact_distribution["measure"]), {"Точное совпадение"})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            project_id = save_project(self.project, result, root=root)
            save_assessment(project_id, "judge", result.output_bytes, judged, judge_stats, root)
            restored = load_assessment(project_id, "judge", result.output_bytes, root)
            self.assertEqual(len(restored[0]), 1)
            self.assertIsNone(load_assessment(project_id, "judge", b"different", root))
            complete = pd.read_excel(save_judge_combined(project_id, result, judged, root))
            self.assertEqual(len(complete), 2)
            self.assertEqual(complete["judge_status"].notna().sum(), 1)

    def test_connection_error_explains_blocked_socket_without_leaking_details(self):
        api_error = type("APIConnectionError", (Exception,), {})("secret-token")
        api_error.__cause__ = PermissionError("WinError 10013; secret-token")
        message = connection_error_message(api_error)
        self.assertIn("WinError 10013", message)
        self.assertNotIn("secret-token", message)

    def test_connection_check_sends_only_ping(self):
        project = blank_project()
        project.model.provider = "openai"
        with self.assertRaisesRegex(ValueError, "API-ключ"):
            check_connection(project, "")
        with patch("openai.OpenAI") as client:
            check_connection(project, "temporary-test-key")
            args = client.return_value.chat.completions.create.call_args.kwargs
            self.assertEqual(args["messages"], [{"role": "user", "content": "ping"}])
            self.assertEqual(args["max_tokens"], 5)

    def setUp(self):
        self.project = blank_project()
        self.project.name = "Мой проект"
        self.project.filename = "calls.csv"
        self.project.data = (
            "id,text\n"
            "1,Клиент спрашивает о заказе\n"
            "2,Оператор отвечает клиенту\n"
        ).encode("utf-8")
        self.project.model.provider = "mock"
        self.project.model.workers = 1
        self.project.model.input.input_fields = ["text"]
        self.project.prompt.header = 'Верни JSON {"ok": true}. Вход: {inputs}'

    def test_run_uses_custom_prompt_and_removes_work_files(self):
        self.project.prompt = PromptConfig.model_validate({
            "header": self.project.prompt.header,
            "columns": [
                {"name": "short_answer", "type": "text", "prompt": "Ответь одним предложением."},
                {"name": "sentiment", "type": "category", "options": ["да", "нет"],
                 "prompt": "Есть ли позитивный тон?"},
            ],
            "examples": [{"inputs": {"text": "Спасибо"},
                          "outputs": {"short_answer": "Благодарность", "sentiment": "да"}}],
        })
        self.project.judge.enabled = True
        with tempfile.TemporaryDirectory() as temporary:
            result = run_project(self.project, temp_parent=Path(temporary))
            self.assertEqual(list(Path(temporary).iterdir()), [])
        output = pd.read_excel(BytesIO(result.output_bytes))
        self.assertEqual(result.costs["rows"], 2)
        self.assertEqual(result.costs["ok"], 2)
        self.assertIn("short_answer", output.columns)
        self.assertIn("sentiment", output.columns)
        self.assertIn("judge_overall_verdict", output.columns)

    def test_bundle_round_trip_omits_api_key(self):
        self.project.model.api_key = "secret-test-key"
        archive_bytes = export_project(self.project)
        with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
            self.assertNotIn("secret-test-key", archive.read("model.yaml").decode())
            self.assertEqual(archive.read("input.csv"), self.project.data)
        restored = import_project(archive_bytes)
        self.assertEqual(restored.name, self.project.name)
        self.assertEqual(restored.data, self.project.data)
        self.assertEqual(restored.prompt.header, self.project.prompt.header)
        self.assertIsNone(restored.model.api_key)

    def test_chunked_csv_and_bundle(self):
        self.project.model.chunk_size = 1
        result = run_project(self.project)
        self.assertEqual(result.mode, "chunk")
        self.assertEqual(len(pd.read_csv(BytesIO(result.output_bytes))), 2)
        self.assertEqual(result.summary["ok"], 2)
        restored = import_project(export_project(self.project, result))
        self.assertEqual(restored.model.chunk_size, 1)

    def test_semicolon_cp1251_csv(self):
        self.project.data = "id;text\n1;Здравствуйте, нужен заказ\n".encode("cp1251")
        self.assertEqual(list(preview_upload(self.project.data, "calls.csv").columns), ["id", "text"])
        output = pd.read_excel(BytesIO(run_project(self.project).output_bytes))
        self.assertEqual(output["text"].iloc[0], "Здравствуйте, нужен заказ")

    def test_single_column_csv_is_not_split_into_characters(self):
        self.project.data = b"text\nhello\nworld\n"
        preview = preview_upload(self.project.data, self.project.filename)
        self.assertEqual(list(preview.columns), ["text"])
        self.assertEqual(len(preview), 2)
        self.assertEqual(run_project(self.project).costs["ok"], 2)

    def test_validation_rejects_missing_column_and_bad_example(self):
        self.project.model.input.input_fields = ["missing"]
        with self.assertRaisesRegex(ValueError, "отсутствуют"):
            validate_project(self.project)
        self.project.model.input.input_fields = ["text"]
        self.project.prompt.examples = [FewShotExample(inputs={"text": "x"}, outputs={})]
        with self.assertRaisesRegex(ValueError, "Пример 1"):
            validate_project(self.project)

    def test_real_provider_requires_user_key(self):
        self.project.model.provider = "openai"
        with self.assertRaisesRegex(ValueError, "API-ключ"):
            run_project(self.project)

    def test_saved_projects_survive_reload_with_result_and_no_key(self):
        self.project.model.api_key = "secret-test-key"
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            root = Path(temporary) / "projects"
            project_id = save_project(self.project, root=root)
            self.assertEqual(len(list_saved_projects(root)), 1)
            self.assertFalse(list_saved_projects(root)[0]["has_result"])
            self.assertNotIn(b"secret-test-key", (root / project_id / "model.yaml").read_bytes())
            restored, previous_result = load_saved_project(project_id, root)
            self.assertIsNone(previous_result)
            self.assertEqual(restored.data, self.project.data)

            result = run_project(self.project)
            self.project.name = "Переименованный проект"
            self.assertEqual(save_project(self.project, result, project_id, root), project_id)
            self.assertEqual(len(list_saved_projects(root)), 1)
            self.assertTrue(list_saved_projects(root)[0]["has_result"])
            restored, previous_result = load_saved_project(project_id, root)
            self.assertEqual(restored.name, "Переименованный проект")
            self.assertEqual(previous_result.output_bytes, result.output_bytes)
            self.assertEqual(previous_result.costs, result.costs)
            self.assertEqual(previous_result.source_filename, self.project.filename)
            self.assertTrue(previous_result.completed_at)
            self.assertIsNone(restored.model.api_key)

    def test_invalid_saved_project_id_stays_inside_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "идентификатор"):
                load_saved_project("../outside", Path(temporary))

    def test_autosaved_incomplete_draft_has_no_key(self):
        self.project.model.api_key = "do-not-save-key"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            project_id = save_draft_state(
                self.project, {"cfg_name_0": "Черновик", "cfg_field_name_0_0": "",
                               "api_key": "do-not-save-key"},
                self.project.filename, self.project.data, revision=0, root=root,
            )
            listed = list_saved_projects(root)[0]
            self.assertTrue(listed["is_draft"])
            self.assertEqual(listed["filename"], self.project.filename)
            self.assertFalse(listed["has_saved_version"])
            restored, widgets, revision = load_draft_state(project_id, root)
            self.assertEqual(restored.data, self.project.data)
            self.assertEqual(widgets["cfg_field_name_0_0"], "")
            self.assertEqual(revision, 0)
            self.assertNotIn(b"do-not-save-key", (root / project_id / "draft.json").read_bytes())

    def test_history_and_retry_failed_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            first = run_project(self.project)
            old = result_frame(first)
            old.loc[0, "_status"] = "error"
            old["_error"] = old["_error"].astype(object)
            old.loc[0, "_error"] = "timeout"
            from llm_pipeline import io_utils, metrics
            output_cfg = self.project.model.output.model_copy(update={
                "dir": temporary, "results_file": "failed.xlsx",
            })
            failed_path = io_utils.save_results(old, output_cfg)
            first.output_bytes = Path(failed_path).read_bytes()
            first.costs = metrics.cost_summary(old)
            project_id = save_project(self.project, first, root=root)
            self.assertEqual(len(list_runs(project_id, root)), 1)

            merged = retry_failed_rows(self.project, first)
            self.assertEqual(merged.costs["ok"], 2)
            self.assertEqual(merged.summary["retried_rows"], 1)
            save_project(self.project, merged, project_id, root)
            self.assertEqual(len(list_runs(project_id, root)), 2)
            old_project, old_result = load_run(project_id, list_runs(project_id, root)[1]["id"], root)
            self.assertEqual(old_project.data, self.project.data)
            self.assertEqual(old_result.costs["errors"], 1)
            self.assertEqual(load_saved_project(project_id, root)[1].costs["ok"], 2)

    def test_retry_failed_rows_in_chunk_mode(self):
        from llm_pipeline import metrics
        self.project.model.chunk_size = 1
        self.project.model.output.results_file = "results.csv"
        initial = run_project(self.project)
        output = result_frame(initial)
        output["_error"] = output["_error"].astype(object)
        output.loc[1, "_status"] = "error"
        output.loc[1, "_error"] = "timeout"
        initial.output_bytes = output.to_csv(index=False).encode("utf-8-sig")
        initial.costs = metrics.cost_summary(output)
        retried = retry_failed_rows(self.project, initial)
        self.assertEqual(retried.mode, "chunk")
        self.assertEqual(retried.costs["ok"], 2)
        self.assertEqual(len(result_frame(retried)), 2)

    def test_data_overview_and_prompt_estimate(self):
        overview = input_overview(self.project.data, self.project.filename)
        self.assertEqual(overview["rows"], 2)
        messages = preview_prompt(self.project)
        self.assertIn("Клиент спрашивает", messages[0]["content"])
        self.assertEqual(estimate_run(self.project, 2)["requests"], 2)

    def test_interrupted_chunk_run_resumes_with_cumulative_summary(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.data = ("text\n" + "\n".join(f"row-{i}" for i in range(6)) + "\n").encode()
        project.model.input.input_fields = ["text"]
        project.model.chunk_size = 2
        project.model.workers = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            project_id = "a" * 32
            workspace = root / ".active-runs" / project_id
            save_project(project, project_id=project_id, root=root)

            def interrupt(done, total):
                if done >= 3:
                    raise RuntimeError("simulated interruption")

            with self.assertRaisesRegex(RuntimeError, "simulated interruption"), \
                 patch("web_service.PROJECTS_DIR", root):
                run_project(project, progress=interrupt, resume_dir=workspace)
            self.assertTrue(resumable_run(project, project_id, root))
            resumed_progress = []
            with patch("web_service.PROJECTS_DIR", root):
                result = run_project(project,
                                     progress=lambda done, total: resumed_progress.append(done),
                                     resume_dir=workspace)
            self.assertEqual(result.summary["rows"], 6)
            self.assertEqual(result.summary["ok"], 6)
            self.assertGreaterEqual(resumed_progress[0], 2)
            output = result_frame(result)
            self.assertEqual(len(output), 6)
            self.assertEqual(output["_id"].astype(str).nunique(), 6)
            clear_run_workspace(project_id, root)
            self.assertFalse(workspace.exists())

    def test_cooperative_stop_preserves_checkpoint_and_resume_skips_ready_rows(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.data = ("text\n" + "\n".join(f"row-{i}" for i in range(40)) + "\n").encode()
        project.model.input.input_fields = ["text"]
        project.model.workers = 4
        stop = threading.Event()
        calls = []
        original_complete = LLMClient.complete

        def counted_complete(client, *args, **kwargs):
            calls.append(1)
            time.sleep(0.01)
            return original_complete(client, *args, **kwargs)

        def progress(done, _total):
            if done >= 5:
                stop.set()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            project_id = "e" * 32
            workspace = root / ".active-runs" / project_id
            save_project(project, project_id=project_id, root=root)
            with patch("web_service.PROJECTS_DIR", root), \
                 patch.object(LLMClient, "complete", counted_complete):
                with self.assertRaises(AnalysisCancelled):
                    run_project(
                        project, progress=progress, cancelled=stop.is_set,
                        resume_dir=workspace,
                    )
                ready = resumable_rows(project, project_id, root)
                self.assertGreaterEqual(ready, 5)
                self.assertLess(ready, 40)
                self.assertEqual(len(calls), ready)
                resumed = run_project(project, resume_dir=workspace)

            self.assertEqual(len(calls), 40)
            self.assertEqual(resumed.costs["ok"], 40)
            self.assertEqual(len(result_frame(resumed)), 40)

    def test_completed_full_run_extends_limit_without_repeating_prefix(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.data = ("text\n" + "\n".join(f"row-{i}" for i in range(50)) + "\n").encode()
        project.model.input.input_fields = ["text"]
        project.model.input.limit = 15
        project.model.workers = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            workspace = root / ".active-runs" / ("c" * 32)
            original_complete = LLMClient.complete
            model_calls = []
            def counted_complete(client, *args, **kwargs):
                model_calls.append(1)
                return original_complete(client, *args, **kwargs)
            with patch("web_service.PROJECTS_DIR", root), \
                 patch.object(LLMClient, "complete", counted_complete):
                first = run_project(project, resume_dir=workspace)
                self.assertEqual(len(model_calls), 15)
                clear_run_workspace("c" * 32, root)
                expanded = copy.deepcopy(project)
                expanded.model.input.limit = 50
                progress = []
                model_calls.clear()
                result = run_project(
                    expanded, resume_dir=workspace,
                    previous_project=project, previous_result=first,
                    progress=lambda done, total: progress.append((done, total)))
            self.assertEqual(len(model_calls), 35)
            self.assertEqual(progress[0], (15, 50))
            self.assertEqual(progress[-1], (50, 50))
            self.assertEqual(len(result_frame(result)), 50)
            checkpoint = workspace / "checkpoint.jsonl"
            self.assertEqual(len(checkpoint.read_text(encoding="utf-8").splitlines()), 50)

    def test_completed_chunk_run_extends_partial_chunk_without_duplicates(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.data = ("text\n" + "\n".join(f"row-{i}" for i in range(50)) + "\n").encode()
        project.model.input.input_fields = ["text"]
        project.model.input.limit = 15
        project.model.chunk_size = 20
        project.model.workers = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            project_id = "d" * 32
            workspace = root / ".active-runs" / project_id
            with patch("web_service.PROJECTS_DIR", root):
                first = run_project(project, resume_dir=workspace)
                clear_run_workspace(project_id, root)
                expanded = copy.deepcopy(project)
                expanded.model.input.limit = 50
                progress = []
                result = run_project(
                    expanded, resume_dir=workspace,
                    previous_project=project, previous_result=first,
                    progress=lambda done, total: progress.append((done, total)))
            self.assertEqual(progress[0], (15, 50))
            self.assertEqual(progress[-1], (50, 50))
            frame = result_frame(result)
            self.assertEqual(len(frame), 50)
            self.assertEqual(frame["_id"].astype(str).nunique(), 50)
            self.assertEqual(len((workspace / "checkpoint.jsonl").read_text(
                encoding="utf-8").splitlines()), 50)

    def test_large_uploaded_chunk_result_becomes_disk_backed_and_reopens(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.data = b"text\nhello\nworld\n"
        project.model.input.input_fields = ["text"]
        project.model.chunk_size = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.DISK_RESULT_BYTES", 1):
                result = run_project(project)
                self.assertEqual(result.output_bytes, b"")
                self.assertTrue(result.output_path.is_file())
                project_id = save_project(project, result, root=root)
                restored, restored_result = load_saved_project(project_id, root)
            self.assertIsInstance(restored.data, Path)
            self.assertTrue(restored_result.output_path.is_file())
            self.assertEqual(len(result_frame(restored_result)), 2)

    def test_retry_failed_rows_for_disk_backed_csv(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.data = b"text\nhello\nworld\nagain\n"
        project.model.input.input_fields = ["text"]
        project.model.chunk_size = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.DISK_RESULT_BYTES", 1):
                initial = run_project(project)
                frame = result_frame(initial)
                frame["_error"] = frame["_error"].astype(object)
                frame.loc[1, "_status"] = "error"
                frame.loc[1, "_error"] = "timeout"
                frame.to_csv(initial.output_path, index=False, encoding="utf-8-sig")
                from llm_pipeline import metrics
                initial.costs = metrics.cost_summary(frame)
                retried = retry_failed_rows(project, initial)
            self.assertTrue(retried.output_path.is_file())
            repaired = result_frame(retried)
            self.assertEqual(set(repaired["_status"]), {"ok"})
            self.assertEqual(retried.summary["retried_rows"], 1)

    def test_disk_backed_metrics_are_streamed_into_compact_histogram(self):
        project = blank_project()
        project.filename = "rows.csv"
        project.model.input.input_fields = ["text"]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results.csv"
            count = 20_000
            pd.DataFrame({
                "_status": ["ok"] * count,
                "вывод": ["хорошо" if i % 2 else "плохо" for i in range(count)],
                "text": ["хорошо"] * count,
            }).to_csv(output, index=False)
            from web_service import RunResult
            result = RunResult("chunk", "results.csv", b"", pd.DataFrame(),
                               {"rows": count, "ok": count, "errors": 0},
                               {"rows": count, "ok": count, "errors": 0},
                               pd.DataFrame(), {}, output)
            summary, distribution = calculate_metrics(
                project, result, {"вывод": "text"}, {"вывод": ["fuzzy_mean"]})
        self.assertEqual(int(summary.iloc[0]["n"]), count)
        self.assertLessEqual(len(distribution), 10)
        self.assertEqual(int(distribution["count"].sum()), count)


if __name__ == "__main__":
    unittest.main()
