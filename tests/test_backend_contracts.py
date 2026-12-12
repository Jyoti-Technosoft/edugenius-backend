import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _install_stubs():
    if "numpy" not in sys.modules:
        sys.modules["numpy"] = types.ModuleType("numpy")

    if "fastembed" not in sys.modules:
        fe = types.ModuleType("fastembed")
        fe.TextEmbedding = MagicMock()
        sys.modules["fastembed"] = fe

    if "gradio_client" not in sys.modules:
        gc = types.ModuleType("gradio_client")
        gc.Client = MagicMock()
        gc.handle_file = MagicMock()
        sys.modules["gradio_client"] = gc

    if "qdrant_client" not in sys.modules:
        qd = types.ModuleType("qdrant_client")
        qm = types.ModuleType("qdrant_client.models")
        qm.Distance = types.SimpleNamespace(COSINE="Cosine")
        qm.PayloadSchemaType = types.SimpleNamespace(KEYWORD="keyword", BOOL="bool")
        qm.VectorParams = lambda size, distance: types.SimpleNamespace(size=size, distance=distance)
        qm.Filter = lambda **kw: types.SimpleNamespace(**kw)
        qm.FieldCondition = lambda **kw: types.SimpleNamespace(**kw)
        qm.MatchValue = lambda value: types.SimpleNamespace(value=value)
        qm.MatchAny = lambda any: types.SimpleNamespace(any=any)
        qm.PointStruct = lambda **kw: types.SimpleNamespace(**kw)
        qd.models = qm
        qd.QdrantClient = MagicMock()
        sys.modules["qdrant_client"] = qd
        sys.modules["qdrant_client.models"] = qm

    if "firebase_admin" not in sys.modules:
        fb = types.ModuleType("firebase_admin")
        fb.initialize_app = MagicMock()
        fb.credentials = MagicMock()
        fb.messaging = MagicMock()
        fb.auth = MagicMock()
        sys.modules["firebase_admin"] = fb
        sys.modules["firebase_admin.credentials"] = fb.credentials
        sys.modules["firebase_admin.messaging"] = fb.messaging
        sys.modules["firebase_admin.auth"] = fb.auth

    if "flask" not in sys.modules:
        flask_mod = types.ModuleType("flask")

        class FakeRequest:
            args = {}
            headers = {}
            form = {}
            files = {}
            json = None
            verified_uid = ""

            @staticmethod
            def get_json(silent=False):
                return FakeRequest.json

        class FakeFlask:
            def __init__(self, name):
                self.name = name

            def route(self, *args, **kwargs):
                return lambda fn: fn

        flask_mod.Flask = FakeFlask
        flask_mod.request = FakeRequest
        flask_mod.jsonify = lambda obj: obj
        flask_mod.Response = MagicMock()
        sys.modules["flask"] = flask_mod

        cors_mod = types.ModuleType("flask_cors")
        cors_mod.CORS = MagicMock()
        sys.modules["flask_cors"] = cors_mod

        wz = types.ModuleType("werkzeug")
        wz_utils = types.ModuleType("werkzeug.utils")
        wz_utils.secure_filename = lambda x: x
        sys.modules["werkzeug"] = wz
        sys.modules["werkzeug.utils"] = wz_utils


_install_stubs()
import app as backend_app  # noqa: E402
import gradio_api  # noqa: E402
import vector_db  # noqa: E402


class TestBackendContracts(unittest.TestCase):
    def setUp(self):
        vector_db.client._client = None
        vector_db.client._collections_ensured = False
        vector_db.QDRANT_URL = "https://example.qdrant.io"
        vector_db.QDRANT_API_KEY = "test-key"

    def test_collection_definitions_include_jobs_and_required_indexes(self):
        mapping = {col: {field for field, _ in fields} for col, fields in vector_db.COLLECTION_DEFINITIONS}
        self.assertIn(vector_db.COLLECTION_JOBS, mapping)
        self.assertIn("jobId", mapping[vector_db.COLLECTION_JOBS])
        self.assertIn("type", mapping[vector_db.COLLECTION_MCQ])
        self.assertTrue({"userId", "category", "sourceId", "type"}.issubset(mapping[vector_db.COLLECTION_SOURCES]))

    def test_save_and_get_job_status(self):
        fake_raw = MagicMock()
        fake_raw.get_collections.return_value = types.SimpleNamespace(
            collections=[types.SimpleNamespace(name=c) for c, _ in vector_db.COLLECTION_DEFINITIONS]
        )
        fake_raw.retrieve.return_value = [
            types.SimpleNamespace(
                id="job-1",
                payload={"jobId": "job-1", "status": "estimating", "metrics": json.dumps({"pages": 4})},
            )
        ]
        with patch.object(vector_db.client, "_get_client", return_value=fake_raw):
            ok = vector_db.save_job_status("job-1", {"status": "estimating", "metrics": {"pages": 4}})
            self.assertTrue(ok)
            fake_raw.upsert.assert_called_once()
            loaded = vector_db.get_job_status("job-1")
            self.assertEqual(loaded["status"], "estimating")
            self.assertEqual(loaded["metrics"], {"pages": 4})

    def test_authorize_point_access_rules(self):
        fake_raw = MagicMock()
        with patch.object(vector_db.client, "_get_client", return_value=fake_raw):
            fake_raw.retrieve.return_value = [
                types.SimpleNamespace(id="b1", payload={"userId": "owner1", "public": False})
            ]
            fake_raw.scroll.return_value = ([], None)

            status, _ = vector_db.authorize_point_access(vector_db.COLLECTION_MCQ, "b1", "owner1")
            self.assertEqual(status, "ok")

            status, _ = vector_db.authorize_point_access(vector_db.COLLECTION_MCQ, "b1", "other")
            self.assertEqual(status, "forbidden")

            status, _ = vector_db.authorize_point_access(
                vector_db.COLLECTION_MCQ, "b1", "admin1", admin_uid="admin1"
            )
            self.assertEqual(status, "ok")

            fake_raw.retrieve.return_value = []
            status, _ = vector_db.authorize_point_access(vector_db.COLLECTION_MCQ, "missing", "owner1")
            self.assertEqual(status, "not_found")

    def test_htr_and_grade_single_answer_require_auth(self):
        backend_app.request.headers = {}
        body, code = backend_app.handwritten_text_recognition()
        self.assertEqual(code, 401)
        body2, code2 = backend_app.grade_single_answer()
        self.assertEqual(code2, 401)

    def test_require_same_user_blocks_mismatch_and_allows_admin(self):
        backend_app.request.verified_uid = "user_a"
        err = backend_app._require_same_user("user_b")
        self.assertIsNotNone(err)
        self.assertEqual(err[1], 403)
        self.assertIsNone(backend_app._require_same_user("USER_A"))

        backend_app.request.verified_uid = backend_app.ADMIN_USER_ID
        self.assertIsNone(backend_app._require_same_user("user_b"))

    def test_monitored_spaces_cover_all_9_defaults(self):
        spaces = gradio_api._get_monitored_spaces()
        for key in ("layout_latex", "yolo_layoutlm", "edugenius", "layoutlm_pdfparser", "feedback", "answer_validator", "try_answer", "ocr_htr", "flashcards"):
            self.assertIn(key, spaces)

    def test_map_answer_to_option_supports_parenthesized_and_plain_keys(self):
        self.assertEqual(vector_db.map_answer_to_option("a", {"(A)": "Paris", "(B)": "Rome"}), "(A)")
        self.assertEqual(vector_db.map_answer_to_option("Paris", {"(A)": "Paris", "(B)": "Rome"}), "(A)")
        self.assertEqual(vector_db.map_answer_to_option("B", {"A": "Paris", "B": "Rome"}), "B")

    def test_store_mcqs_defaults_to_mcq_and_maps_answers(self):
        stored = {}

        def fake_upsert(collection_name, points, **kwargs):
            stored.setdefault(collection_name, []).extend(points)

        fake_raw = MagicMock()
        fake_raw.upsert.side_effect = fake_upsert

        mcqs = [
            {
                "question": "Capital of France?",
                "options": {"(A)": "Paris", "(B)": "Rome"},
                "answer": "Paris",
            },
            {
                "question": "Explain gravity.",
                "options": {},
                "answer": "No answer",
            },
        ]
        with patch.object(vector_db.client, "_get_client", return_value=fake_raw), \
             patch.object(vector_db, "embed", return_value=[[0.1] * vector_db.VECTOR_DIM]):
            qa_id, all_found = vector_db.store_mcqs(
                "User1", "Alice", "Geo", "Desc", mcqs, "geo.pdf", "2026-12-12T00:00:00"
            )

        self.assertTrue(qa_id)
        self.assertFalse(all_found)
        q_points = stored[vector_db.COLLECTION_QUESTIONS]
        self.assertEqual(q_points[0].payload["question_type"], "MCQ")
        self.assertEqual(q_points[0].payload["answer"], "(A)")
        self.assertEqual(q_points[1].payload["question_type"], "DESCRIPTIVE")
        self.assertEqual(q_points[1].payload["answer"], "")

    def test_fetch_mcqs_handles_empty_bank_and_preserves_index_zero(self):
        fake_raw = MagicMock()
        fake_raw.query_points.return_value = types.SimpleNamespace(
            points=[types.SimpleNamespace(payload={"generatedQAId": "bank-1", "title": "Test"})]
        )

        # Empty bank (0 questions) must not call scroll(limit=0).
        fake_raw.count.return_value = types.SimpleNamespace(count=0)
        with patch.object(vector_db.client, "_get_client", return_value=fake_raw):
            res_empty = vector_db.fetch_mcqs(generatedQAId="bank-1", page=1, limit=10)
        fake_raw.scroll.assert_not_called()
        self.assertEqual(res_empty[0]["metadata"]["mcqs"], [])

        # Non-empty bank must sort documentIndex=0 first, before 1.
        fake_raw.count.return_value = types.SimpleNamespace(count=2)
        fake_raw.scroll.return_value = (
            [
                types.SimpleNamespace(payload={"questionId": "q2", "documentIndex": 1, "question": "Second"}),
                types.SimpleNamespace(payload={"questionId": "q1", "documentIndex": 0, "question": "First"}),
            ],
            None,
        )
        with patch.object(vector_db.client, "_get_client", return_value=fake_raw):
            res = vector_db.fetch_mcqs(generatedQAId="bank-1", page=1, limit=10)
        ordered = [q["question"] for q in res[0]["metadata"]["mcqs"]]
        self.assertEqual(ordered, ["First", "Second"])

    def test_submit_test_grading_accuracy_and_legacy_flashcard_mcqs(self):
        test_doc = {
            "testId": "t-1",
            "userId": "u1",
            "questions": [
                {
                    "questionId": "q1",
                    "question": "2+2?",
                    "question_type": "MCQ",
                    "options": {"(A)": "4", "(B)": "5"},
                    "answer": "(A)",
                },
                {
                    "questionId": "q2",
                    "question": "Legacy stored MCQ?",
                    "question_type": "FLASHCARD",
                    "options": {"(A)": "Yes", "(B)": "No"},
                    "answer": "(A)",
                },
                {
                    "questionId": "q3",
                    "question": "Missing answer blank check",
                    "question_type": "MCQ",
                    "options": {"(A)": "1", "(B)": "2"},
                    "answer": "",
                },
            ],
        }
        backend_app.request.headers = {"Authorization": "Bearer fake"}
        backend_app.request.json = {
            "userId": "u1",
            "testId": "t-1",
            "testTitle": "Math",
            "timeSpent": 30,
            "totalTime": 10,
            "answers": [
                {"questionId": "q1", "your_answer": "4"},       # matches option text for (A)
                {"questionId": "q2", "your_answer": "a"},       # legacy FLASHCARD w/ options graded as MCQ
                {"questionId": "q3", "your_answer": ""},        # blank answer when key is empty must be False
            ],
        }
        with patch.object(backend_app.auth, "verify_id_token", return_value={"uid": "u1"}), \
             patch.object(backend_app, "fetch_test_by_testId", return_value=test_doc), \
             patch.object(backend_app, "store_submitted_test", return_value=(True, "attempt-1")):
            body, status = backend_app.submit_test()

        self.assertEqual(status, 201)
        self.assertEqual(body["grading_status"], "complete")
        self.assertEqual(body["score"], 66.67)
        by_id = {r["questionId"]: r for r in body["results"]}
        self.assertTrue(by_id["q1"]["is_correct"])
        self.assertTrue(by_id["q2"]["is_correct"])
        self.assertFalse(by_id["q3"]["is_correct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
