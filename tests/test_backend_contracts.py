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


if __name__ == "__main__":
    unittest.main(verbosity=2)
