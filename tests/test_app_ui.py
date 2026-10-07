from __future__ import annotations

import unittest
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from io import BytesIO
from streamlit.testing.v1 import AppTest

from web_service import (
    blank_project, import_project, list_saved_projects, load_saved_project, save_project,
    load_draft_state, save_draft_state, save_assessment, load_assessment,
    save_judge_combined, run_project, resumable_rows,
)
from llm_pipeline.client import LLMClient
from llm_pipeline.config import JudgeConfig, PromptConfig


ROOT = Path(__file__).resolve().parents[1]


def wait_for_analysis(app: AppTest, timeout: float = 10.0) -> AppTest:
    """Drive AppTest reruns until the background analysis is finalized."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not app.session_state.get("analysis_job_id"):
            return app
        time.sleep(0.05)
        app.run()
    raise AssertionError("background analysis did not finish in time")


class StreamlitFlowTest(unittest.TestCase):
    def test_duplicate_workflow_status_is_not_rendered(self):
        with patch("web_service.list_saved_projects", return_value=[]):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any('class="workflow"' in item.value for item in app.markdown))

    def test_open_project_distinguishes_draft_file_from_saved_result(self):
        saved = blank_project()
        saved.name = "Оценка отзывов"
        saved.filename = "calls.csv"
        saved.data = b"text\nhello\nworld\n"
        saved.model.input.input_fields = ["text"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            result = run_project(saved)
            project_id = save_project(saved, result, root=root)
            save_draft_state(saved, {"cfg_name_0": saved.name}, "reviews.csv",
                             b"text\none\ntwo\nthree\n", project_id, 0, root)
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.load_draft_state", side_effect=lambda project_id: load_draft_state(project_id, root)), \
                 patch("web_service.load_saved_project", side_effect=lambda project_id: load_saved_project(project_id, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
                next(b for b in app.button if b.label == "Открыть сохранённый проект").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any("Открыт черновик с файлом «reviews.csv»" in item.value
                                    and "calls.csv" in item.value for item in app.success))
                self.assertTrue(any("reviews.csv" in item.value and "Черновик" in item.value
                                    for item in app.markdown))
                self.assertEqual(app.session_state["last_result"].source_filename, "calls.csv")

    def test_run_explains_when_selected_file_has_fewer_rows_than_limit(self):
        project = blank_project()
        project.name = "tst3"
        project.filename = "calls.csv"
        project.data = ("text\n" + "hello\n" * 40).encode()
        project.model.input.input_fields = ["text"]
        project.model.input.limit = 7_000
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any("tst3" in item.value and "calls.csv" in item.value
                                    for item in app.markdown))
                self.assertTrue(any("В файле «calls.csv» только 40 строк" in item.value
                                    for item in app.warning))

    def test_limit_and_csv_batch_controls_are_visible_and_independent(self):
        project = blank_project()
        project.filename = "many.csv"
        project.data = ("text\n" + "hello\n" * 100).encode()
        project.model.input.input_fields = ["text"]
        project.model.input.limit = 40
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                self.assertEqual(app.number_input(key="cfg_limit_0").value, 40)
                self.assertTrue(any("только 40 из 100 строк" in item.value for item in app.warning))
                app.number_input(key="cfg_limit_0").set_value(0).run()
                app.number_input(key="cfg_chunk_0").set_value(5_000).run()
                self.assertEqual(app.number_input(key="cfg_limit_0").value, 0)
                self.assertEqual(app.number_input(key="cfg_chunk_0").value, 5_000)

    def test_ai_judge_proposal_fills_widgets_after_rerun(self):
        project = blank_project()
        project.filename = "data.csv"
        project.data = b"text\nhello\nworld\n"
        project.model.input.input_fields = ["text"]
        proposed = JudgeConfig.model_validate({
            **project.judge.model_dump(),
            "criteria": [{"name": "accuracy", "prompt": "Проверь факты"},
                         {"name": "clarity", "prompt": "Проверь ясность"}],
            "verdict_prompt": "Насколько хорош результат?",
            "verdict_options": ["хорошо", "плохо"],
        })
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.save_project", side_effect=lambda project, result=None, project_id=None:
                       save_project(project, result, project_id, root)), \
                 patch("web_service.generate_judge_from_sample", return_value=proposed):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                next(b for b in app.button if b.label == "Запустить анализ").click().run()
                wait_for_analysis(app)
                next(s for s in app.selectbox if s.label == "Начать с готовой проверки").set_value(
                    "Настроить с ИИ").run()
                self.assertEqual(app.session_state["active_tab"], "Судья")
                app.text_area(key="cfg_judge_goal_0").set_value("Проверь качество").run()
                next(b for b in app.button if b.label == "Предложить критерии с ИИ").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.number_input(key="cfg_criterion_count_0").value, 2)
                self.assertEqual(app.text_input(key="cfg_criterion_prompt_0_1").value,
                                 "Проверь ясность")
                self.assertEqual(app.text_area(key="cfg_judge_verdict_prompt_0").value,
                                 "Насколько хорош результат?")

    def test_local_csv_uses_default_five_thousand_row_chunks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            source = Path(temporary) / "local.csv"
            source.write_text("text\nhello\nworld\n", encoding="utf-8")
            project = blank_project()
            project.filename = source.name
            project.data = source
            project.model.input.input_fields = ["text"]
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.save_project", side_effect=lambda project, result=None, project_id=None:
                       save_project(project, result, project_id, root)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                self.assertEqual(app.number_input(key="cfg_chunk_0").value, 5000)
                next(b for b in app.button if b.label == "Запустить анализ").click().run()
                wait_for_analysis(app)
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.session_state["active_tab"], "Запуск")
                self.assertEqual(app.session_state["last_result"].mode, "chunk")
                self.assertTrue(app.session_state["last_result"].output_path.is_file())

    def test_model_connection_uses_current_model_settings(self):
        project = blank_project()
        project.filename = "data.csv"
        project.data = b"text\nhello\n"
        project.model.input.input_fields = ["text"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.check_connection") as check:
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                app.selectbox(key="cfg_provider_0").set_value("openai").run()
                app.text_input(key="cfg_model_0").set_value("test-model").run()
                app.text_input(key="cfg_base_url_0").set_value("https://example.invalid/v1").run()
                app.text_input(key="api_key").set_value("temporary-test-key").run()
                next(b for b in app.button if b.label == "Проверить подключение к модели").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(check.called)
                model, key = check.call_args.args
                self.assertEqual(model.model, "test-model")
                self.assertEqual(model.base_url, "https://example.invalid/v1")
                self.assertEqual(key, "temporary-test-key")

    def test_ai_task_fills_editable_fields_and_examples(self):
        project = blank_project()
        project.name = "Подготовка задачи"
        project.filename = "data.csv"
        project.data = b"id,text\n1,hello\n2,world\n"
        project.model.input.input_fields = ["text"]
        generated = PromptConfig.model_validate({
            "header": "Определи настроение: {inputs}",
            "columns": [{"name": "mood", "type": "category", "source": "llm",
                         "prompt": "Назови настроение", "options": ["хорошо", "плохо"]}],
            "examples": [{"inputs": {"text": "hello"}, "outputs": {"mood": "хорошо"}}],
        })
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.generate_task_from_sample", return_value=generated) as generator:
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                app.selectbox(key="cfg_provider_0").set_value("openai").run()
                app.text_input(key="api_key").set_value("dummy-key").run()
                next(s for s in app.selectbox if s.label == "Начать с готовой задачи").set_value("Задача с ИИ").run()
                app.text_area(key="cfg_ai_goal_0").set_value("Определить настроение").run()
                next(b for b in app.button if b.label == "Создать задачу с ИИ").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(generator.called)
                self.assertEqual(app.text_input(key="cfg_field_name_0_0").value, "mood")
                self.assertEqual(app.text_area(key="cfg_header_0").value, generated.header)
                self.assertEqual(app.number_input(key="cfg_example_count_0").value, 1)

    def test_separate_judge_and_metrics_flow(self):
        project = blank_project()
        project.name = "Проверка интерфейса"
        project.filename = "data.csv"
        project.data = b"id,text\n1,hello\n2,world\n"
        project.model.input.input_fields = ["text"]
        project.model.workers = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.save_project", side_effect=lambda project, result=None, project_id=None:
                       save_project(project, result, project_id, root)), \
                 patch("web_service.save_assessment", side_effect=lambda project_id, kind, output_bytes, rows, summary:
                       save_assessment(project_id, kind, output_bytes, rows, summary, root)), \
                 patch("web_service.save_judge_combined", side_effect=lambda project_id, result, rows:
                       save_judge_combined(project_id, result, rows, root)), \
                 patch("web_service.load_assessment", side_effect=lambda project_id, kind, output_bytes:
                       load_assessment(project_id, kind, output_bytes, root)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                self.assertEqual(len(app.tabs), 6)
                next(b for b in app.button if b.label == "Запустить анализ").click().run()
                wait_for_analysis(app)
                self.assertEqual(len(app.exception), 0)
                next(s for s in app.selectbox if s.label == "Начать с готовой проверки").set_value(
                    "Точность и обоснованность").run()
                next(b for b in app.button if b.label == "Применить шаблон судьи").click().run()
                self.assertEqual(app.number_input(key="cfg_criterion_count_0").value, 2)
                judge_buttons = [b for b in app.button if b.label.startswith("Проверить ") and b.label.endswith(" судьёй")]
                self.assertTrue(judge_buttons,
                                msg=f"buttons={[b.label for b in app.button]}, errors={[e.value for e in app.error]}, warnings={[w.value for w in app.warning]}")
                judge_buttons[0].click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.session_state["active_tab"], "Судья")
                self.assertEqual(len(app.session_state["judge_assessment"][1]), 2)
                next(s for s in app.selectbox if s.key == "cfg_gt_0_0").set_value("text").run()
                next(b for b in app.button if b.label == "Рассчитать метрики").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertIn("fuzzy_mean", app.session_state["metrics_assessment"][2]["table"][0])

    def test_incomplete_draft_survives_new_session_and_archive_expires(self):
        project = blank_project()
        project.name = "Черновик"
        project.filename = "data.csv"
        project.data = b"text\nhello\n"
        project.model.input.input_fields = ["text"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.load_draft_state", side_effect=lambda project_id: load_draft_state(project_id, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                app.text_area(key="cfg_header_0").set_value("Новая задача: {inputs}").run()
                project_id = app.session_state["project_id"]
                self.assertTrue(list_saved_projects(root)[0]["is_draft"])
                other = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
                next(b for b in other.button if b.label == "Открыть сохранённый проект").click().run()
                self.assertEqual(other.session_state["project_id"], project_id)
                revision = other.session_state["revision"]
                self.assertEqual(other.text_area(key=f"cfg_header_{revision}").value, "Новая задача: {inputs}")
                next(b for b in other.button if b.label == "Подготовить ZIP проекта").click().run()
                other.text_area(key=f"cfg_header_{revision}").set_value("Изменено: {inputs}").run()
                self.assertFalse(any(b.label == "Скачать проект без результатов" for b in other.get("button")))
                next(s for s in other.selectbox if s.label == "Начать с готовой задачи").set_value("Тема обращения").run()
                next(b for b in other.button if b.label == "Применить задачу").click().run()
                self.assertEqual(other.text_input(key=f"cfg_field_name_{revision}_0").value, "Тема")

    def test_saved_project_is_available_in_new_streamlit_session(self):
        project = blank_project()
        project.name = "Постоянный проект"
        project.filename = "data.csv"
        project.data = b"id,text\n1,hello\n"
        project.model.provider = "mock"
        project.model.input.input_fields = ["text"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.load_draft_state", side_effect=lambda project_id: load_draft_state(project_id, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.load_saved_project", side_effect=lambda project_id: load_saved_project(project_id, root)), \
                 patch("web_service.save_project", side_effect=lambda project, result=None, project_id=None:
                       save_project(project, result, project_id, root)):
                first = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
                first.session_state["draft"] = project
                first.session_state["revision"] = 0
                first.run()
                next(b for b in first.button if b.label == "Сохранить проект локально").click().run()
                self.assertEqual(len(first.exception), 0)
                self.assertEqual(len(list_saved_projects(root)), 1)

                second = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
                next(b for b in second.button if b.label == "Открыть сохранённый проект").click().run()
                self.assertEqual(len(second.exception), 0)
                self.assertEqual(second.session_state["draft"].name, "Постоянный проект")
                self.assertEqual(second.session_state["draft"].data, project.data)
                next(b for b in second.button if b.label == "Запустить анализ").click().run()
                wait_for_analysis(second)
                self.assertEqual(len(second.exception), 0)
                third = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
                next(b for b in third.button if b.label == "Открыть сохранённый проект").click().run()
                self.assertEqual(len(third.exception), 0)
                self.assertEqual(third.session_state["last_result"].costs["ok"], 1)
                self.assertIsNotNone(third.session_state["result_archive"])
                next(b for b in third.button if b.label == "Сохранить проект локально").click().run()
                self.assertEqual(load_saved_project(third.session_state["project_id"], root)[1].costs["ok"], 1)

    def test_running_analysis_can_be_stopped_and_left_resumable(self):
        project = blank_project()
        project.name = "Остановка"
        project.filename = "data.csv"
        project.data = ("text\n" + "\n".join(f"row-{i}" for i in range(100)) + "\n").encode()
        project.model.input.input_fields = ["text"]
        project.model.workers = 1
        original_complete = LLMClient.complete

        def slow_complete(client, *args, **kwargs):
            time.sleep(0.03)
            return original_complete(client, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "projects"
            with patch("web_service.PROJECTS_DIR", root), \
                 patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                       save_draft_state(base, widgets, filename, data, project_id, revision, root)), \
                 patch("web_service.list_saved_projects", side_effect=lambda: list_saved_projects(root)), \
                 patch("web_service.save_project", side_effect=lambda project, result=None, project_id=None:
                       save_project(project, result, project_id, root)), \
                 patch.object(LLMClient, "complete", slow_complete):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
                app.session_state["draft"] = project
                app.session_state["revision"] = 0
                app.run()
                next(b for b in app.button if b.label == "Запустить анализ").click().run()
                self.assertTrue(any(b.label == "Остановить анализ" for b in app.button))
                time.sleep(0.15)
                next(b for b in app.button if b.label == "Остановить анализ").click().run()
                wait_for_analysis(app)

                project_id = app.session_state["project_id"]
                ready = resumable_rows(project, project_id, root)
                self.assertGreater(ready, 0)
                self.assertLess(ready, 100)
                self.assertFalse(app.session_state.get("analysis_job_id"))
                self.assertTrue(any("Найден совместимый незавершённый запуск" in item.value
                                    for item in app.info))

    def test_custom_project_can_run_and_offer_downloads(self):
        project = blank_project()
        project.name = "Тестовая таблица"
        project.filename = "data.csv"
        project.data = b"id,text\n1,hello\n2,world\n"
        project.model.provider = "mock"
        project.model.workers = 1
        project.model.input.input_fields = ["text"]

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "projects"
        autosave_patch = patch("web_service.save_draft_state", side_effect=lambda base, widgets, filename, data, project_id=None, revision=0:
                              save_draft_state(base, widgets, filename, data, project_id, revision, root))
        autosave_patch.start()
        self.addCleanup(autosave_patch.stop)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
        app.session_state["draft"] = project
        app.session_state["revision"] = 0
        app.run()
        self.assertEqual(len(app.exception), 0)
        app.text_input(key="cfg_field_name_0_0").set_value("custom_answer").run()
        app.text_area(key="cfg_field_prompt_0_0").set_value("Ответь коротко.").run()
        self.assertEqual(len(app.exception), 0)
        save_button = next(b for b in app.button if b.label == "Подготовить ZIP проекта")
        save_button.click().run()
        saved = import_project(app.session_state["project_archive"][1])
        self.assertEqual(saved.model.model, project.model.model)
        self.assertEqual(saved.prompt.columns[0].name, "custom_answer")
        run_button = next(b for b in app.button if b.label == "Запустить анализ")
        with patch("web_service.save_project", side_effect=lambda project, result=None, project_id=None:
                   save_project(project, result, project_id, root)):
            run_button.click().run()
            wait_for_analysis(app)
        persisted, persisted_result = load_saved_project(app.session_state["project_id"], root)
        self.assertEqual(persisted.prompt.columns[0].name, "custom_answer")
        self.assertEqual(persisted_result.costs["ok"], 2)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["last_result"].costs["ok"], 2)
        result = app.session_state["last_result"]
        self.assertIn("custom_answer", pd.read_excel(BytesIO(result.output_bytes)).columns)
        self.assertIsNotNone(app.session_state["result_archive"])


if __name__ == "__main__":
    unittest.main()
