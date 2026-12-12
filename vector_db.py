import uuid, re
import json, os
import random
import threading
import time
from collections import OrderedDict
from datetime import datetime
import collections
from drive_uploader import load_env
load_env()  # Load backend/.env before reading Qdrant configuration.
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding

# Configuration - set these in your environment for Qdrant Cloud
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
VECTOR_DIM = 384
DISTANCE = models.Distance.COSINE
TIMEOUT = 100.0

COLLECTION_MCQ = "mcq_collection"
COLLECTION_QUESTIONS = "questions_collection"
COLLECTION_TEST_SESSIONS = "test_sessions_collection"
COLLECTION_SUBMITTED = "submitted_tests_collection"
COLLECTION_SUBSCRIPTIONS = "user_subscriptions"
COLLECTION_SOURCES = "source_materials_collection"
COLLECTION_USERS = "users_collection"
COLLECTION_SAVED_QUESTIONS = "saved_questions_collection"
COLLECTION_JOBS = "jobs_collection"





COLLECTION_DEFINITIONS = (
    (COLLECTION_MCQ, (
        ("generatedQAId", models.PayloadSchemaType.KEYWORD),
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("public", models.PayloadSchemaType.BOOL),
        ("type", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_QUESTIONS, (
        ("generatedQAId", models.PayloadSchemaType.KEYWORD),
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("questionId", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_SOURCES, (
        ("type", models.PayloadSchemaType.KEYWORD),
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("category", models.PayloadSchemaType.KEYWORD),
        ("sourceId", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_TEST_SESSIONS, (
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("testId", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_SUBMITTED, (
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("testId", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_SUBSCRIPTIONS, (
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("generatedQAId", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_USERS, (
        ("userId", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_SAVED_QUESTIONS, (
        ("userId", models.PayloadSchemaType.KEYWORD),
        ("collectionName", models.PayloadSchemaType.KEYWORD),
    )),
    (COLLECTION_JOBS, (
        ("jobId", models.PayloadSchemaType.KEYWORD),
    )),
)


class _LazyQdrantClient:
    """Create the network client and ensure schema on first database access."""

    def __init__(self):
        self._client = None
        self._collections_ensured = False
        self._lock = threading.RLock()

    def _get_client(self, ensure: bool = True):
        with self._lock:
            if self._client is None:
                url = (QDRANT_URL or os.environ.get("QDRANT_URL") or "").strip()
                api_key = (QDRANT_API_KEY or os.environ.get("QDRANT_API_KEY") or "").strip()
                if not url or url.lower().startswith("your "):
                    raise RuntimeError("QDRANT_URL is missing or still a placeholder; configure it in edugenius-backend/.env.")
                if not api_key or api_key.lower().startswith("your "):
                    raise RuntimeError("QDRANT_API_KEY is missing or still a placeholder; configure it in edugenius-backend/.env.")
                self._client = QdrantClient(url=url, api_key=api_key, timeout=TIMEOUT)

            if ensure and not self._collections_ensured:
                if ensure_collections(self._client):
                    self._collections_ensured = True

            return self._client

    def __getattr__(self, name):
        return getattr(self._get_client(), name)


def _create_qdrant_client():
    """Return a lazy client so Flask can start before database access is needed."""
    return _LazyQdrantClient()


client = _create_qdrant_client()
_embedding_model = None


def ensure_collections(qdrant_client=None) -> bool:
    """Create any missing Qdrant collections and required payload indexes."""
    try:
        raw_client = qdrant_client or client._get_client(ensure=False)
        colls = raw_client.get_collections().collections
        existing = {c.name for c in colls}
    except Exception as e:
        print("\n[ERROR] Could NOT connect to Qdrant Cloud during ensure_collections()")
        print("Reason:", str(e))
        print("Skipping collection creation to avoid crashing the backend.\n")
        return False

    vector_params = models.VectorParams(size=VECTOR_DIM, distance=DISTANCE)

    def _safe_create_collection(name):
        if name in existing:
            return
        try:
            raw_client.create_collection(
                collection_name=name,
                vectors_config=vector_params,
            )
            existing.add(name)
        except Exception as e:
            if "already exists" not in str(e).lower() and "409" not in str(e):
                raise

    def _safe_index(col, field, schema=models.PayloadSchemaType.KEYWORD):
        try:
            raw_client.create_payload_index(
                collection_name=col,
                field_name=field,
                field_schema=schema,
            )
        except Exception as e:
            print(f"[DEBUG] Index already exists or error for {col}.{field}: {e}")

    for collection_name, indexes in COLLECTION_DEFINITIONS:
        _safe_create_collection(collection_name)
        for field_name, field_schema in indexes:
            _safe_index(collection_name, field_name, field_schema)

    return True


def check_qdrant_connection() -> Dict[str, Any]:
    """Verify Qdrant connectivity, ensure collections exist, and report status."""
    start = time.perf_counter()
    try:
        raw_client = client._get_client(ensure=True)
        collections = [c.name for c in raw_client.get_collections().collections]
        required = [name for name, _ in COLLECTION_DEFINITIONS]
        missing = [name for name in required if name not in collections]
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "connected": True,
            "latency_ms": latency_ms,
            "collections": collections,
            "missing_collections": missing,
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "connected": False,
            "latency_ms": latency_ms,
            "error": str(e),
        }



def embed(texts):
    global _embedding_model
    if isinstance(texts, str):
        texts = [texts]
    
    # Generate embeddings using FastEmbed
    # It returns a generator of numpy arrays, so we convert them to lists of floats
    if _embedding_model is None:
        print("[INFO] Loading FastEmbed model on first embedding request.")
        _embedding_model = TextEmbedding()
    embeddings = _embedding_model.embed(texts)
    
    return [e.tolist() for e in embeddings]

def _to_payload_for_bank(meta: Dict[str, Any]):
    p = dict(meta)
    for k, v in list(p.items()):
        if isinstance(v, (dict, list)):
            p[k] = json.dumps(v)
    return p

def _to_payload_for_question(meta: Dict[str, Any]):
    p = dict(meta)
    if "options" in p and not isinstance(p["options"], str):
        p["options"] = json.dumps(p["options"])
    return p


def _to_payload_for_source(meta: Dict[str, Any]):
    p = dict(meta)
    # Ensure complex objects are strings
    for k, v in p.items():
        if isinstance(v, (dict, list)):
            p[k] = json.dumps(v)
    return p

def update_answer_flag_in_qdrant(generatedQAId: str, all_have_answers: bool):
    """
    Updates the `answerFound` flag in the Qdrant question bank (COLLECTION_MCQ)
    for a specific generatedQAId.
    """
    try:
        client.set_payload(
            collection_name=COLLECTION_MCQ,
            payload={"answerFound": all_have_answers},
            points=[generatedQAId]
        )
        print(f"[INFO] Updated answerFound={all_have_answers} for generatedQAId={generatedQAId}")
    except Exception as e:
        print(f"[WARN] Failed to update answerFound flag in Qdrant: {e}")


# --- Helper: Normalize text safely ---
def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    # remove "Answer:", "Correct Answer:", etc.
    s = re.sub(r'^(correct\s*)?(answer|ans)\s*[:\-]*', '', s, flags=re.IGNORECASE)
    # remove brackets, dots, extra punctuation
    s = re.sub(r'^[\(\[\{]+', '', s)
    s = re.sub(r'[\)\]\}]+$', '', s)
    s = s.strip().rstrip('.')
    return s.strip()

# --- Helper: detect invalid/unusable answers ---
def is_invalid_answer(ans: str) -> bool:
    if not ans:
        return True
    ans_low = ans.lower().strip()
    invalid_patterns = [
        "not true", "no answer", "none", "not given", "n/a", "no correct",
        "no option", "no valid", "invalid", "answer is not", "null", "skip"
    ]
    return any(p in ans_low for p in invalid_patterns)

# --- Helper: map normalized answer text to option key ---
def map_answer_to_option(normalized_answer: str, options: dict) -> str | None:
    if not normalized_answer:
        return None

    norm = normalized_answer.strip().lower()

    # (1) & (2) Letter key with or without parentheses: "a", "(A)", "A."
    m = re.match(r'^\(?([a-zA-Z])\)?\.?$', norm)
    if m:
        letter = m.group(1).upper()
        for candidate in (f"({letter})", letter, f"{letter}.", f"{letter})"):
            if candidate in (options or {}):
                return candidate

    # (3) Check for match in text (e.g. "Paris" → "(B)")
    normalized_options = {}
    for k, v in (options or {}).items():
        if not v:
            continue
        text = str(v).strip()
        # remove "A. " or "A) "
        text = re.sub(r'^[A-Za-z]\s*[\.\)\-:]\s*', '', text)
        normalized_options[k] = text.lower()

    for k, opt_val in normalized_options.items():
        if norm == opt_val or norm in opt_val or opt_val in norm:
            return k

    return None

# --- Helper: clean text from MCQ ---
def clean_mcq_text(mcq):
    """Remove trailing 'Correct' or 'Correct Answer:' etc. from options & answers"""
    cleaned_opts = {}
    for k, v in (mcq.get("options") or {}).items():
        if not v:
            continue
        v_clean = re.sub(r'\b(Correct|Correct Answer|correct answer)\b', '', str(v), flags=re.IGNORECASE).strip()
        cleaned_opts[k] = v_clean
    mcq["options"] = cleaned_opts

    ans = mcq.get("answer", "")
    if ans:
        ans = re.sub(r'^(Correct\s*Answer\s*[:\-]*)', '', ans, flags=re.IGNORECASE)
        mcq["answer"] = ans.strip()
    return mcq

# --- Helper: split multi answers (like "A,B") ---
def split_multi_answers(s: str) -> list:
    if not s:
        return []
    return [p.strip() for p in re.split(r'[,;/\n]+', s) if p.strip()]





def get_image_data(mcq: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """
    Scans the MCQ dictionary for dynamically named Base64 fields (equationNN, figureNN),
    and separates them from the rest of the metadata.

    Returns:
        1. Consolidated dictionary of {field_name: base64_string}
        2. The cleaned MCQ dictionary without those fields.
    """
    image_fields = {}
    cleaned_mcq = {}

    # Regex to identify dynamic image/equation fields
    # Matches keys starting with 'equation' or 'figure' followed by one or more digits
    image_pattern = re.compile(r'^(equation|figure)\d+$', re.IGNORECASE)

    for key, value in mcq.items():
        if isinstance(value, str) and image_pattern.match(key):
            # Key is like 'equation56', value is the base64 string
            image_fields[key] = value
        else:
            # All other fields (question, options, answer, documentIndex, etc.) are kept
            cleaned_mcq[key] = value

    return image_fields, cleaned_mcq





def store_mcqs(userId, userName, title, description, mcqs, pdf_file, createdAt, is_public=False):
    userIdClean = str(userId).strip().lower()
    generatedQAId = str(uuid.uuid4())

    # --- 1. Added "public" attribute to Bank Metadata ---
    metadata_for_bank = {
        "userId": userIdClean,
        "userName": userName,
        "title": title,
        "generatedQAId": generatedQAId,
        "description": description,
        "file_name": pdf_file,
        "createdAt": createdAt,
        "public": is_public
    }

    bank_vector = embed(f"{title} {description}")[0]

    question_points = []
    all_have_answers = True
    BATCH_SIZE = 256

    for i, mcq in enumerate(mcqs):
        mcq = clean_mcq_text(mcq)
        image_fields, mcq_cleaned = get_image_data(mcq)

        # --- Answer Processing ---
        raw_answer = mcq.get("answer", "")
        normalized = normalize_text(raw_answer)

        # Logic to distinguish between Flashcards (no options) and MCQs
        options = mcq.get("options", {}) or {}

        if is_invalid_answer(normalized):
            canonical_answer = ""
        elif not options or len(options) == 0:
            # Descriptive / flashcard: keep the raw text answer
            canonical_answer = raw_answer
        else:
            # It's an MCQ: map it to options (A, B, C...)
            parts = split_multi_answers(normalized)
            mapped_keys = [
                map_answer_to_option(normalize_text(part), options)
                for part in parts
                if map_answer_to_option(normalize_text(part), options)
            ]
            canonical_answer = ",".join(mapped_keys) if mapped_keys else ""

        if not canonical_answer:
            all_have_answers = False

        questionId = str(uuid.uuid4())

        default_qtype = "MCQ" if (options and len(options) > 0) else "DESCRIPTIVE"
        q_type = mcq.get("question_type") or default_qtype

        # --- 2. Added "difficulty" attribute to Question Payload ---
        q_meta = OrderedDict([
            ("questionId", questionId),
            ("generatedQAId", generatedQAId),
            ("userId", userIdClean),
            ("question", mcq.get("question", "")),
            ("noise", mcq.get("noise", "")),
            ("passage", mcq.get("passage") or ""),
            ("options", json.dumps(options)),
            ("knowledge_base", str(mcq.get("knowledge_base", ""))),
            ("question_type", q_type),
            ("answer", canonical_answer),
            ("difficulty", mcq.get("difficulty", "medium")),
            ("documentIndex", i)
        ])

        q_meta.update(image_fields)

        # --- Null-Safety Fix for predicted fields ---
        # Checks if fields are None (null in JSON) and replaces with empty dict
        pred_sub = mcq.get("predicted_subject")
        if not isinstance(pred_sub, dict): pred_sub = {}

        pred_con = mcq.get("predicted_concept")
        if not isinstance(pred_con, dict): pred_con = {}

        q_meta["predicted_subject"] = OrderedDict([
            ("label", pred_sub.get("label", "")),
            ("confidence", pred_sub.get("confidence", 0))
        ])

        q_meta["predicted_concept"] = OrderedDict([
            ("label", pred_con.get("label", "")),
            ("confidence", pred_con.get("confidence", 0))
        ])

        q_vec = embed(mcq.get("question", "") or "")[0]
        point = models.PointStruct(
            id=questionId,
            vector=q_vec,
            payload=_to_payload_for_question(q_meta)
        )
        question_points.append(point)

        if len(question_points) >= BATCH_SIZE:
            client.upsert(collection_name=COLLECTION_QUESTIONS, points=question_points)
            question_points = []

    if question_points:
        client.upsert(collection_name=COLLECTION_QUESTIONS, points=question_points)

    metadata_for_bank["answerFound"] = all_have_answers
    bank_point = models.PointStruct(
        id=generatedQAId,
        vector=bank_vector,
        payload=_to_payload_for_bank(metadata_for_bank)
    )
    client.upsert(collection_name=COLLECTION_MCQ, points=[bank_point])

    update_answer_flag_in_qdrant(generatedQAId, all_have_answers)
    print(f"[INFO] Storage Complete. ID: {generatedQAId}. All answers found: {all_have_answers}")
    return generatedQAId, all_have_answers


def fetch_mcqs(userId: str = None, generatedQAId: str = None, page: int = 1, limit: int = 10):
    """
    Fetches MCQ banks and questions with pagination support.
    :param page: The current page number (starts at 1)
    :param limit: Number of questions to fetch per page
    """
    # Calculate offset for pagination
    offset = (page - 1) * limit

    # 🟢 A. Fetch by generatedQAId (PAGINATED DETAIL VIEW)
    if generatedQAId:
        filt = models.Filter(
            must=[
                models.FieldCondition(key="generatedQAId", match=models.MatchValue(value=generatedQAId))
            ]
        )
        dummy_vector = [0.0] * VECTOR_DIM

        # 1. Fetch parent bank (metadata)
        bank_hits = client.query_points(
            collection_name=COLLECTION_MCQ,
            query=dummy_vector,
            query_filter=filt,
            limit=1,
            with_payload=True
        ).points
        if not bank_hits:
            return []

        bank = bank_hits[0].payload or {}

        # 🔍 FIX 1: Capture Parent Source ID for inheritance
        parent_source_id = bank.get("linkedSourceId")

        # 2. Get TOTAL COUNT of questions for this bank
        total_questions = client.count(
            collection_name=COLLECTION_QUESTIONS,
            count_filter=filt,
            exact=True
        ).count

        # 3. Fetch all questions in bounded pages (skip scroll when bank has 0 questions)
        hits = []
        if total_questions > 0:
            next_page_offset = None
            while True:
                page_hits, next_page_offset = client.scroll(
                    collection_name=COLLECTION_QUESTIONS,
                    scroll_filter=filt,
                    limit=min(500, total_questions),
                    offset=next_page_offset,
                    with_payload=True,
                )
                hits.extend(page_hits)
                if next_page_offset is None:
                    break

        all_mcqs = []
        for h in hits:
            payload = h.payload if hasattr(h, "payload") else h.get("payload", {})

            # Standard parsing logic
            if payload and "options" in payload and isinstance(payload["options"], str):
                try:
                    payload["options"] = json.loads(payload["options"])
                except Exception:
                    pass

            # 🔍 FIX 2: Parent Inheritance Logic
            # If the question lacks a linkedSourceId (is null/empty), inherit it from the Bank metadata
            if not payload.get("linkedSourceId") and parent_source_id:
                payload["linkedSourceId"] = parent_source_id

            # 🔍 FIX 3: Add "linkedSourceId" to standard_keys so it is never filtered out by the 20-char check
            standard_keys = [
                "questionId", "generatedQAId", "userId", "question",
                "options", "answer", "passage", "noise", "documentIndex",
                "predicted_subject", "predicted_concept", "knowledge_base",
                "question_type", "difficulty", "userName", "linkedSourceId"
            ]

            ordered_mcq = collections.OrderedDict([(k, payload.get(k)) for k in standard_keys])

            # Inject non-standard fields (Base64 images/Equations)
            for k, v in payload.items():
                if k not in ordered_mcq and isinstance(v, str) and len(v) > 20:
                    ordered_mcq[k] = v

            all_mcqs.append(ordered_mcq)

        # 4. Sort ALL questions by documentIndex (preserve index 0!)
        all_mcqs = sorted(
            all_mcqs,
            key=lambda x: int(x["documentIndex"]) if x.get("documentIndex") is not None else float("inf"),
        )

        # 5. Slice for the requested page
        mcq_list = all_mcqs[offset:offset + limit]

        # Attach slice to the metadata
        bank["mcqs"] = mcq_list
        bank["pagination"] = {
            "total_count": total_questions,
            "current_page": page,
            "limit": limit,
            "has_more": (offset + limit) < total_questions
        }

        return [{
            "id": generatedQAId,
            "document": bank.get("title", ""),
            "metadata": bank
        }]

    # 🟢 B. Fetch all MCQ banks by userId (DASHBOARD LIST VIEW)
    elif userId:
        userIdClean = str(userId).strip().lower()
        bank_filt = models.Filter(
            must=[
                models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))
            ]
        )
        dummy_vector = [0.0] * VECTOR_DIM

        # Fetch all banks metadata
        banks_hits = client.query_points(
            collection_name=COLLECTION_MCQ,
            query=dummy_vector,
            query_filter=bank_filt,
            limit=1000,
            with_payload=True,
        ).points

        bank_map = {}
        generated_ids = []
        for b in banks_hits:
            payload = b.payload or {}
            gen_id = payload.get("generatedQAId")
            if gen_id:
                bank_map[gen_id] = payload
                generated_ids.append(gen_id)

        if not generated_ids:
            return []

        # Fetch questions for all banks
        question_filt = models.Filter(
            must=[
                models.FieldCondition(key="generatedQAId", match=models.MatchAny(any=generated_ids))
            ]
        )

        all_questions_hits = client.scroll(
            collection_name=COLLECTION_QUESTIONS,
            scroll_filter=question_filt,
            limit=10000,
            with_payload=True,
        )[0]

        questions_by_bank = collections.defaultdict(list)
        for h in all_questions_hits:
            payload = h.payload or {}
            gen_id = payload.get("generatedQAId")
            if gen_id:
                # 🔍 FIX 4: Parent Inheritance Logic for Dashboard View
                # Retrieve the parent bank using the map to get the source ID
                parent_bank = bank_map.get(gen_id, {})
                parent_source_id = parent_bank.get("linkedSourceId")

                if not payload.get("linkedSourceId") and parent_source_id:
                    payload["linkedSourceId"] = parent_source_id

                if "options" in payload and isinstance(payload["options"], str):
                    try:
                        payload["options"] = json.loads(payload["options"])
                    except Exception:
                        pass
                questions_by_bank[gen_id].append(payload)

        results = []
        for gen_id, bank_payload in bank_map.items():
            mcq_list = questions_by_bank.get(gen_id, [])
            mcq_list = sorted(mcq_list, key=lambda x: int(x.get("documentIndex", 9999)))
            bank_payload["mcqs"] = mcq_list
            results.append({
                "id": gen_id,
                "document": bank_payload.get("title", ""),
                "metadata": bank_payload
            })

        return results

    return []



def fetch_random_mcqs(generatedQAId: str, num_questions: int = None):
    records = fetch_mcqs(generatedQAId=generatedQAId, page=1, limit=1000)
    if not records:
        return []
    record = records[0]
    original_mcqs = record.get("metadata", {}).get("mcqs", [])
    if not original_mcqs:
        return []
    selected = original_mcqs
    if num_questions and num_questions < len(original_mcqs):
        selected = random.sample(original_mcqs, num_questions)
    formatted = []
    for mcq in selected:
        mcq_copy = mcq.copy()
        options = mcq_copy.get("options", {})
        if isinstance(options, str):
            try:
                options = json.loads(options)
            except Exception:
                options = {}
        items = list(options.items())
        random.shuffle(items)
        mcq_copy["options"] = OrderedDict(items)
        formatted.append(mcq_copy)
    record["metadata"]["mcqs"] = formatted
    return [record]




def fetch_question_banks_metadata(userId: str):
    """
    Fetches a unified list of QBanks for the user's dashboard:
    1. QBanks they created (Owners).
    2. QBanks they subscribed to (Downloads).
    3. EXCLUDES Flashcards explicitly.
    """
    userIdClean = str(userId).strip().lower()

    def _scroll_all(collection_name, scroll_filter):
        """Read a collection in bounded pages so bank lists are not truncated."""
        points = []
        offset = None
        while True:
            page, offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(page)
            if offset is None:
                return points

    # --- Step 1: Get all subscribed bank IDs and their download timestamps ---
    sub_hits = _scroll_all(
        COLLECTION_SUBSCRIPTIONS,
        models.Filter(
            must=[models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))]
        ),
    )

    subscribed_map = {}
    for hit in sub_hits:
        payload = getattr(hit, "payload", None) or {}
        q_id = payload.get("generatedQAId")
        sub_time = payload.get("subscribedAt") or payload.get("downloadedAt")
        if q_id and sub_time:
            subscribed_map[q_id] = sub_time
    subscribed_ids = list(subscribed_map.keys())

    # --- Step 2: Query MCQ Collection ---
    # Qdrant's MatchAny requires at least one value. Users with no downloads
    # still need to see banks they own, so only add this clause when there are
    # subscribed bank IDs to match.
    ownership_conditions = [
        models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))
    ]
    if subscribed_ids:
        ownership_conditions.append(
            models.FieldCondition(key="generatedQAId", match=models.MatchAny(any=subscribed_ids))
        )

    # Do not filter on payload `type` here: existing Qdrant collections may
    # lack the keyword index required for that condition. Exclude flashcards
    # after reading their payloads below instead.
    merged_filter = models.Filter(should=ownership_conditions)

    banks = _scroll_all(COLLECTION_MCQ, merged_filter)

    # Aggregate question counts and subjects with one paginated scan. This
    # avoids N+1 Qdrant calls that could fail midway and turn the whole list
    # into a 500/503 when a user has many banks.
    question_filter = models.Filter(
        should=[
            models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean)),
            models.FieldCondition(key="generatedQAId", match=models.MatchAny(any=subscribed_ids)),
        ] if subscribed_ids else [
            models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))
        ]
    )
    question_points = _scroll_all(COLLECTION_QUESTIONS, question_filter)
    question_counts = Counter()
    subject_counts = {}
    for point in question_points:
        point_payload = getattr(point, "payload", None) or {}
        bank_id = point_payload.get("generatedQAId")
        if not bank_id:
            continue
        question_counts[bank_id] += 1
        predicted_subject = point_payload.get("predicted_subject")
        if isinstance(predicted_subject, str):
            try:
                predicted_subject = json.loads(predicted_subject)
            except (TypeError, ValueError):
                predicted_subject = None
        label = predicted_subject.get("label") if isinstance(predicted_subject, dict) else None
        if label:
            subject_counts.setdefault(bank_id, Counter())[label] += 1

    results = []
    for bank in banks:
        payload = getattr(bank, "payload", None) or {}
        gen_id = payload.get("generatedQAId")
        if not gen_id or payload.get("type") == "FLASHCARD":
            continue

        # Determine Permissions
        is_owner = payload.get("userId") == userIdClean
        is_downloaded = gen_id in subscribed_ids

        # --- THE MAGIC TRICK ---
        # If it's downloaded, use the subscription time. Otherwise, use original creation time.
        display_time = subscribed_map.get(gen_id) if is_downloaded else payload.get("createdAt")

        count = question_counts.get(gen_id, 0)
        tags = [label for label, _ in subject_counts.get(gen_id, Counter()).most_common(3)]

        results.append({
            "generatedQAId": gen_id,
            "title": payload.get("title", ""),
            "userName": payload.get("userName", ""),
            "description": payload.get("description", ""),
            "createdAt": display_time,  # <--- Now showing the user-specific time!
            "totalQuestions": count,
            "tags": tags,
            "isPublic": payload.get("public", False),
            "canEdit": is_owner,
            "isDownloaded": is_downloaded,
            "linkedSourceId": payload.get("linkedSourceId")
        })

    return results

from collections import Counter



def compute_subject_tags_for_bank(generatedQAId, top_k=3):
    subject_counter = Counter()
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_QUESTIONS,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="generatedQAId",
                        match=models.MatchValue(value=generatedQAId)
                    )
                ]
            ),
            limit=200,
            offset=next_offset,
            with_payload=True,
            with_vectors=False
        )

        if not points:
            break

        for point in points:
            payload = point.payload or {}
            pred_sub = payload.get("predicted_subject", {})
            label = pred_sub.get("label") if isinstance(pred_sub, dict) else None

            if label:
                subject_counter[label] += 1

        if next_offset is None:
            break

    # Take top K subjects by frequency
    return [label for label, _ in subject_counter.most_common(top_k)]





def store_test_session(userId, testId, testTitle, totalTime, createdAt, mcqs_data):
    try:
        userIdClean = str(userId).strip().lower()
        payload = {"userId": userIdClean, "testTitle": testTitle, "totalTime": totalTime, "createdAt": createdAt, "questions": json.dumps(mcqs_data), "testId": testId}
        vec = embed(f"test_session:{testId}")[0]
        p = models.PointStruct(id=testId, vector=vec, payload=payload)
        client.upsert(collection_name=COLLECTION_TEST_SESSIONS, points=[p])
        return True
    except Exception as e:
        print("store_test_session error:", e)
        return False




def _extract_payload(point):
    """Safely extract payload from a qdrant point that may be either an object or a dict."""
    if not point:
        return {}
    # record-like object with .payload
    payload = getattr(point, "payload", None)
    if payload is not None:
        return payload or {}
    # dict-like
    if isinstance(point, dict):
        return point.get("payload", {}) or {}
    return {}




def _extract_id(point):
    """Safely extract id from qdrant point (object or dict)."""
    if not point:
        return None
    pid = getattr(point, "id", None)
    if pid is not None:
        return pid
    if isinstance(point, dict):
        return point.get("id")
    return None



def _normalize_scroll_result(res):
    """
    client.scroll may return a list or a tuple where first element is points list.
    Normalize to a flat list of points/dicts.
    """
    if res is None:
        return []
    if isinstance(res, (list, tuple)) and len(res) > 0:
        # common qdrant pattern: ([points], next_page)
        if isinstance(res[0], list):
            return res[0]
        # sometimes it's directly list of points
        return list(res)
    # fallback single point
    return [res]

def _ensure_json_field(payload, key):
    """If payload[key] is a JSON-encoded string, decode it; otherwise leave as-is."""
    if key in payload and isinstance(payload[key], str):
        try:
            payload[key] = json.loads(payload[key])
        except Exception:
            # keep original string if it fails
            payload[key] = payload[key]
    return payload

######################################################################################################
#=================TEST CREATION=======================================================================




def fetch_test_by_testId(testId):
    try:
        result = client.retrieve(
            collection_name=COLLECTION_TEST_SESSIONS,
            ids=[testId],  # Must be a list
            with_payload=True
        )

        if not result:
            return None

        p = result[0]  # Retrieve the first (and only) result
        payload = _extract_payload(p)
        payload = _ensure_json_field(payload, "questions")
        payload["testId"] = payload.get("testId") or _extract_id(p)
        return payload

    except Exception as e:
        print("fetch_test_by_testId error:", e)
        return None





def test_sessions_by_userId(userId):
    try:
        userIdClean = str(userId).strip().lower()
        filt = models.Filter(must=[models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))])
        # Using dummy vector because search requires a vector query in your client usage
        dummy_vector = [0.0] * VECTOR_DIM
        hits = client.query_points(
            collection_name=COLLECTION_TEST_SESSIONS,
            query=dummy_vector,
            query_filter=filt,
            limit=1000,
            with_payload=True
        ).points
        sessions = []
        for h in hits:
            payload = _extract_payload(h)
            payload = _ensure_json_field(payload, "questions")
            payload["testId"] = payload.get("testId") or _extract_id(h)
            sessions.append(payload)
        return sessions
    except Exception as e:
        print("test_sessions_by_userId error:", e)
        return None



def store_submitted_test(userId, testId, testTitle, timeSpent, totalTime, submittedAt,
                         detailed_results, score, total_questions, total_correct,
                         total_mcq=0, total_descriptive=0, mcq_correct=0,
                         subject_analysis=None, concept_analysis=None,
                         grading_status="complete", ai_feedback=None):
    """
    Store submitted test with support for metadata analysis.
    subject_analysis: dict tracking performance per subject
    concept_analysis: dict tracking performance per concept
    """
    try:
        userIdClean = str(userId).strip().lower()
        attemptId = str(uuid.uuid4())

        payload = {
            "attemptId": attemptId,
            "userId": userIdClean,
            "testId": testId,
            "testTitle": testTitle,
            "timeSpent": timeSpent,
            "totalTime": totalTime,
            "submittedAt": submittedAt,
            "score": score,
            "total_questions": total_questions,
            "total_correct": total_correct,
            "total_mcq": total_mcq,
            "total_descriptive": total_descriptive,
            "mcq_correct": mcq_correct,
            "grading_status": grading_status,
            # 🟢 NEW ANALYSIS FIELDS
            "subject_analysis": subject_analysis if subject_analysis else {},
            "concept_analysis": concept_analysis if concept_analysis else {},
            # Store complex lists/dicts as JSON strings for maximum compatibility
            # (Qdrant handles nested dicts, but stringifying ensures easy retrieval in all drivers)
            # "detailed_results": json.dumps(detailed_results),
            # "ai_feedback": json.dumps(ai_feedback) if ai_feedback else json.dumps({})
            "detailed_results": detailed_results if detailed_results else [],
            "ai_feedback": ai_feedback if ai_feedback else {}
        }

        # Generate a dummy or semantic vector for the submission entry
        vec = embed(f"submitted_test:{testId}:{attemptId}")[0]

        p = models.PointStruct(id=attemptId, vector=vec, payload=payload)
        client.upsert(collection_name=COLLECTION_SUBMITTED, points=[p])

        return True, attemptId
    except Exception as e:
        print("store_submitted_test error:", e)
        return False, None



def submitted_tests_by_userId(userId):
    try:
        userIdClean = str(userId).strip().lower()

        filt = models.Filter(
            must=[
                models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))
            ]
        )

        dummy_vector = [0.0] * VECTOR_DIM
        hits = client.query_points(
            collection_name=COLLECTION_SUBMITTED,
            query=dummy_vector,
            query_filter=filt,
            limit=2000,
            with_payload=True
        ).points

        if not hits:
            return []

        all_attempts = []
        for h in hits:
            payload = _extract_payload(h)
            if not payload:
                continue

            if "detailed_results" in payload and isinstance(payload["detailed_results"], str):
                try:
                    payload["detailed_results"] = json.loads(payload["detailed_results"])
                except Exception:
                    pass

            payload["attemptId"] = payload.get("attemptId") or _extract_id(h)
            payload["testId"] = payload.get("testId")
            all_attempts.append(payload)

        # 🔹 Group attempts by testId, keeping only the latest one per test
        latest_by_test = {}
        for attempt in all_attempts:
            test_id = attempt.get("testId")
            if not test_id:
                continue
            existing = latest_by_test.get(test_id)
            if not existing or attempt.get("submittedAt", "") > existing.get("submittedAt", ""):
                latest_by_test[test_id] = attempt

        # 🔹 Convert dict to sorted list (latest first)
        latest_attempts = sorted(
            latest_by_test.values(),
            key=lambda x: x.get("submittedAt", ""),
            reverse=True
        )

        return latest_attempts

    except Exception as e:
        print("submitted_tests_by_userId error:", e)
        return []
#



def fetch_submitted_test_by_testId(testId):
    try:
        # 🔹 Use a filter since attempts are stored by attemptId, not testId
        filt = models.Filter(
            must=[
                models.FieldCondition(key="testId", match=models.MatchValue(value=testId))
            ]
        )

        dummy_vector = [0.0] * VECTOR_DIM  # Placeholder
        hits = client.query_points(
            collection_name=COLLECTION_SUBMITTED,
            query=dummy_vector,
            query_filter=filt,
            limit=1000,
            with_payload=True
        ).points

        if not hits:
            return None

        attempts = []
        for h in hits:
            payload = _extract_payload(h)
            if not payload:
                continue

            # 1. Decode detailed_results (JSON String -> List)
            if "detailed_results" in payload and isinstance(payload["detailed_results"], str):
                try:
                    payload["detailed_results"] = json.loads(payload["detailed_results"])
                except Exception:
                    payload["detailed_results"] = []

            # 2. Decode ai_feedback (JSON String -> Dict)
            if "ai_feedback" in payload and isinstance(payload["ai_feedback"], str):
                try:
                    payload["ai_feedback"] = json.loads(payload["ai_feedback"])
                except Exception:
                    payload["ai_feedback"] = {}

            # 3. Ensure Analysis fields exist (Safety for older records)
            # If Qdrant returns them as objects, these will remain objects.
            payload["subject_analysis"] = payload.get("subject_analysis") or {}
            payload["concept_analysis"] = payload.get("concept_analysis") or {}

            # Ensure IDs are present
            payload["testId"] = payload.get("testId") or testId
            payload["attemptId"] = payload.get("attemptId") or _extract_id(h)

            attempts.append(payload)

        # Sort attempts by submittedAt (latest first)
        attempts.sort(key=lambda x: x.get("submittedAt", ""), reverse=True)

        return attempts

    except Exception as e:
        print("fetch_submitted_test_by_testId error:", e)
        return None


#==============================================================================
#EDITING
#==============================================================================

def delete_single_question(questionId):
    try:
        # Use PointIdsList to explicitly tell Qdrant which IDs to remove
        client.delete(
            collection_name=COLLECTION_QUESTIONS,
            points_selector=models.PointIdsList(
                points=[questionId]
            )
        )
        print(f"[INFO] Successfully deleted questionId: {questionId}")
        return True
    except Exception as e:
        print(f"[ERROR] delete_single_question error: {e}")
        return False




def normalize_answer(ans):
    """
    Cleans an answer string for comparison.
    Example: '(A)' -> 'a', 'A.' -> 'a', 'a)' -> 'a'
    """
    if not isinstance(ans, str):
        return str(ans).strip().lower()

    # Remove parentheses, dots, and whitespace, then lowercase
    # This regex removes everything that isn't a letter or a number
    cleaned = re.sub(r'[^a-zA-Z0-9]', '', ans)
    return cleaned.lower()


def update_single_question(questionId, updated_data):
    try:
        # 🔹 Retrieve existing question (Qdrant returns a list)
        existing = client.retrieve(
            collection_name=COLLECTION_QUESTIONS,
            ids=[questionId],
            with_payload=True
        )

        if not existing or len(existing) == 0:
            print(f"[WARN] Question ID {questionId} not found in COLLECTION_QUESTIONS")
            return False

        # Extract payload correctly (take first element)
        existing_payload = _extract_payload(existing[0])

        # 🔹 Preserve key identifiers
        updated_data['questionId'] = questionId
        updated_data['generatedQAId'] = existing_payload.get("generatedQAId")
        updated_data['userId'] = existing_payload.get("userId")

        # 🔹 Normalize options (convert to JSON string)
        if 'options' in updated_data:
            options = updated_data['options']
            if isinstance(options, (dict, list)):
                updated_data['options'] = json.dumps(options)
            elif options is None:
                updated_data['options'] = json.dumps({})
            else:
                # In case frontend sent "(A)": "A. Berlin" etc. inside data
                try:
                    json.loads(options)
                except Exception:
                    updated_data['options'] = json.dumps({
                        k: v for k, v in options.items()
                    }) if isinstance(options, dict) else json.dumps({})

        # 🔹 Merge with existing payload (preserve fields not sent from UI)
        merged_payload = existing_payload.copy()
        merged_payload.update(updated_data)

        # 🔹 Convert payload into Qdrant format
        payload = _to_payload_for_question(merged_payload)

        # 🔹 Update vector based on question text
        question_text = updated_data.get("question", "") or existing_payload.get("question", "")
        vec = embed(question_text)[0]

        # 🔹 Upsert updated point
        p = models.PointStruct(id=questionId, vector=vec, payload=payload)
        client.upsert(collection_name=COLLECTION_QUESTIONS, points=[p], wait=True)

        print(f"[INFO] Question {questionId} updated successfully.")
        return True

    except Exception as e:
        print("update_single_question error:", e)
        return False

def add_single_question(generatedQAId, question_data):
    try:
        bank = client.retrieve(collection_name=COLLECTION_MCQ, ids=[generatedQAId], with_payload=True)
        if not bank:
            print(f"Question bank {generatedQAId} not found")
            return False
        bank_payload = _extract_payload(bank)
        questionId = str(uuid.uuid4())
        question_data['questionId'] = questionId
        question_data['generatedQAId'] = generatedQAId
        question_data['userId'] = bank_payload.get("userId") or "unknown"
        question_text = question_data.get("question", "") or ""
        if 'options' in question_data and isinstance(question_data['options'], (dict, list)):
            question_data['options'] = json.dumps(question_data['options'])
        filtered_metadata = {k: v for k, v in question_data.items() if v is not None}
        payload = _to_payload_for_question(filtered_metadata)
        vec = embed(question_text)[0]
        p = models.PointStruct(id=questionId, vector=vec, payload=payload)
        client.upsert(collection_name=COLLECTION_QUESTIONS, points=[p])
        return True
    except Exception as e:
        print("add_single_question error:", e)
        return False



#Handwritten Questions

def store_mcqs_for_manual_creation(user_id, user_name, title, description, mcqs, linked_source_id=None):
    """
    Stores manually created MCQs into Qdrant with specific metadata.
    """
    user_id_clean = str(user_id).strip().lower()
    generated_qa_id = str(uuid.uuid4())
    created_at = datetime.now().isoformat()

    # --- 1. Bank Metadata (Added linkedSourceId) ---
    metadata_for_bank = {
        "userId": user_id_clean,
        "userName": user_name,
        "title": title,
        "generatedQAId": generated_qa_id,
        "description": description,
        "file_name": "Manual Entry",
        "createdAt": created_at,
        "public": False,
        "linkedSourceId": linked_source_id  # <--- NEW FIELD
    }

    # Create vector for the bank title/desc
    bank_vector = embed(f"{title} {description}")[0]

    question_points = []
    all_have_answers = True
    BATCH_SIZE = 256

    for i, mcq in enumerate(mcqs):

        # For manual entry, we might not have 'image_fields', so we default:
        image_fields = {"has_image": False, "image_path": None}

        # Check answers
        raw_answer = mcq.get("answer", "")
        if not raw_answer:
            all_have_answers = False

        question_id = mcq.get("questionId", str(uuid.uuid4()))

        # Extract the injected labels
        pred_sub = mcq.get("predicted_subject", {"label": "Handwritten", "confidence": 1.0})
        pred_con = mcq.get("predicted_concept", {"label": "Handwritten", "confidence": 1.0})

        # --- 2. Construct Qdrant Payload (Matching store_mcqs structure) ---
        q_meta = OrderedDict([
            ("questionId", question_id),
            ("generatedQAId", generated_qa_id),
            ("userId", user_id_clean),
            ("question", mcq.get("question", "")),
            ("noise", ""),  # Manual questions usually have no OCR noise
            ("passage", mcq.get("passage", "")),
            ("options", mcq.get("options", "{}")),  # Ensure it's a stringified JSON
            ("knowledge_base", ""),
            ("question_type", mcq.get("question_type", "DESCRIPTIVE")),
            ("answer", raw_answer),
            ("difficulty", mcq.get("difficulty", "medium")),
            ("documentIndex", i),
            ("linkedSourceId", linked_source_id)  # Optional: Store on question level too
        ])

        # Merge image fields
        q_meta.update(image_fields)

        # Structure the predicted fields exactly like the AI ones
        q_meta["predicted_subject"] = OrderedDict([
            ("label", pred_sub.get("label", "Handwritten")),
            ("confidence", pred_sub.get("confidence", 1.0))
        ])

        q_meta["predicted_concept"] = OrderedDict([
            ("label", pred_con.get("label", "Handwritten")),
            ("confidence", pred_con.get("confidence", 1.0))
        ])

        # Create Vector Point
        q_vec = embed(mcq.get("question", "") or "empty")[0]

        # Assuming _to_payload_for_question handles the OrderedDict conversion
        point = models.PointStruct(
            id=question_id,
            vector=q_vec,
            payload=_to_payload_for_question(q_meta),
        )
        question_points.append(point)

        # Batch Upsert Questions
        if len(question_points) >= BATCH_SIZE:
            client.upsert(collection_name=COLLECTION_QUESTIONS, points=question_points)
            question_points = []

    # Final Batch
    if question_points:
        client.upsert(collection_name=COLLECTION_QUESTIONS, points=question_points)

    # Store Bank Metadata
    metadata_for_bank["answerFound"] = all_have_answers
    bank_point = models.PointStruct(
        id=generated_qa_id,
        vector=bank_vector,
        payload=metadata_for_bank
    )
    client.upsert(collection_name=COLLECTION_MCQ, points=[bank_point])

    return generated_qa_id



def delete_mcq_bank(generatedQAId):
    try:
        # Retrieve the MCQ bank
        bank = client.retrieve(collection_name=COLLECTION_MCQ, ids=[generatedQAId], with_payload=True)
        if not bank or len(bank) == 0:
            print("bank not found")
            return False

        print("Bank found:", bank)

        # Find all associated questions
        filt = models.Filter(
            must=[models.FieldCondition(key="generatedQAId", match=models.MatchValue(value=generatedQAId))]
        )
        hits = client.scroll(collection_name=COLLECTION_QUESTIONS, limit=1000, scroll_filter=filt)
        hits = _normalize_scroll_result(hits)
        print("Questions found:", hits)

        # Collect IDs to delete
        ids_to_delete = []
        for h in hits:
            if isinstance(h, dict):
                pid = h.get("id") or h.get("point_id") or h.get("pointId")
            else:
                pid = getattr(h, "id", None) or getattr(h, "point_id", None)
            if pid:
                ids_to_delete.append(pid)

        # Delete questions
        if ids_to_delete:
            print("Deleting questions with IDs:", ids_to_delete)
            client.delete(
                collection_name=COLLECTION_QUESTIONS,
                points_selector=models.PointIdsList(points=ids_to_delete)
            )

        # Delete the MCQ bank itself
        print("Deleting MCQ bank with ID:", generatedQAId)
        client.delete(
            collection_name=COLLECTION_MCQ,
            points_selector=models.PointIdsList(points=[generatedQAId])
        )

        return True

    except Exception as e:
        print("delete_mcq_bank error:", e)
        return False

def delete_test_session_by_id(testId):
    try:
        # 1️⃣ Delete from test_sessions_collection
        client.delete(
            collection_name=COLLECTION_TEST_SESSIONS,
            points_selector=models.PointIdsList(points=[testId])
        )

        # 2️⃣ Delete from submitted_tests_collection (if exists)

        filt = models.Filter(
            must=[models.FieldCondition(key="testId", match=models.MatchValue(value=testId))]
        )
        client.delete(
            collection_name=COLLECTION_SUBMITTED,
            points_selector=models.FilterSelector(filter=filt)
        )
        return True

    except Exception as e:
        print("delete_test_session_by_id error:", e)
        return False

def delete_submitted_test_by_id(testId):
    try:
        # 1️⃣ Build filter to match testId
        filt = models.Filter(
            must=[
                models.FieldCondition(
                    key="testId",
                    match=models.MatchValue(value=testId)
                )
            ]
        )
        # 2️⃣ Find all attempts with this testId
        dummy_vector = [0.0] * VECTOR_DIM
        hits = client.query_points(
            collection_name=COLLECTION_SUBMITTED,
            query=dummy_vector,
            query_filter=filt,
            limit=2000,
            with_payload=False
        ).points
        if not hits:
            print(f"[INFO] No submitted test attempts found for testId={testId}")
        else:
            # 3️⃣ Collect attempt IDs
            attempt_ids = [_extract_id(h) for h in hits]
            attempt_ids = [x for x in attempt_ids if x]

            if attempt_ids:
                # 4️⃣ Delete points
                client.delete(
                    collection_name=COLLECTION_SUBMITTED,
                    points_selector=attempt_ids
                )
                print(f"[INFO] Deleted {len(attempt_ids)} submitted attempts for testId={testId}")
        return True
    except Exception as e:
        print("delete_submitted_test_by_id error:", e)
        return False

def delete_submitted_test_attempt(attemptId):
        """
        Delete a specific submitted test attempt from Qdrant using attemptId.
        """
        try:
            if not attemptId:
                print("delete_submitted_test_attempt error: attemptId is required")
                return False

            # AttemptId is stored as the point ID in Qdrant
            client.delete(
                collection_name=COLLECTION_SUBMITTED,
                points_selector=models.PointIdsList(points=[attemptId])
            )

            print(f"[Qdrant] Deleted submitted test attempt: {attemptId}")
            return True

        except Exception as e:
            print("delete_submitted_test_attempt error:", e)
            return False

def update_test_session(testId, updated_metadata):
    try:
        existing = client.retrieve(collection_name=COLLECTION_TEST_SESSIONS, ids=[testId], with_payload=True)
        if not existing:
            return False
        payload = _extract_payload(existing)
        if 'questions' in updated_metadata and isinstance(updated_metadata['questions'], (list, dict)):
            updated_metadata['questions'] = json.dumps(updated_metadata['questions'])
        payload.update(updated_metadata)
        vec = embed(payload.get("testTitle", f"test_session:{testId}"))[0]
        p = models.PointStruct(id=testId, vector=vec, payload=payload)
        client.upsert(collection_name=COLLECTION_TEST_SESSIONS, points=[p])
        return True
    except Exception as e:
        print("update_test_session error:", e)
        return False


def update_question_bank_metadata(generatedQAId: str, title: str = None, description: str = None,
                                  is_public: bool = None):
    try:
        results = client.retrieve(
            collection_name=COLLECTION_MCQ,
            ids=[generatedQAId],
            with_payload=True
        )
        if not results:
            return {"success": False}

        payload = _extract_payload(results[0])

        # Update only if provided
        if title is not None: payload["title"] = title
        if description is not None: payload["description"] = description
        if is_public is not None: payload["public"] = is_public  # <--- Save the toggle state

        # Create new vector based on updated text
        vec = embed(f"{payload.get('title', '')} {payload.get('description', '')}")[0]

        client.upsert(
            collection_name=COLLECTION_MCQ,
            points=[models.PointStruct(id=generatedQAId, vector=vec, payload=payload)]
        )
        return {
            "success": True,
            "title_updated": title is not None,
            "description_updated": description is not None,
            "public_updated": is_public is not None
        }
    except Exception as e:
        print(f"[ERROR] update_question_bank_metadata: {e}")
        return {"success": False}



def fetch_question_context(questionId: str):
    """
    Retrieves the question text, passage, and knowledge_base for a specific questionId.
    """
    try:
        # 1. Retrieve the specific point by ID from the questions collection
        results = client.retrieve(
            collection_name=COLLECTION_QUESTIONS,
            ids=[questionId],
            with_payload=True,
            with_vectors=False
        )

        if not results:
            print(f"[WARN] No question found with ID: {questionId}")
            return None

        # 2. Extract the payload using your existing helper
        payload = _extract_payload(results[0])

        # 3. Return only the requested fields
        return {
            "questionId": questionId,
            "question": payload.get("question", ""),
            "passage": payload.get("passage", ""),
            "knowledge_base": payload.get("knowledge_base", "")
        }

    except Exception as e:
        print(f"[ERROR] fetch_question_context error: {e}")
        return None




#=====================================================================================
#Community Qbanks
#=====================================================================================


COLLECTION_SUBSCRIPTIONS = "user_subscriptions"


def subscribe_to_qbank(userId, generatedQAId):
    """Marks a public QBank as 'Downloaded' for a specific user."""
    # Use a deterministic UUID based on User + Bank so they can't subscribe twice
    sub_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{userId}_{generatedQAId}"))

    payload = {
        "userId": str(userId).strip().lower(),
        "generatedQAId": generatedQAId,
        "downloadedAt": datetime.now().isoformat(),
        "is_reference": True  # Metadata to indicate it's a downloaded copy
    }

    # We use a dummy vector for subscriptions as we usually query by userId
    client.upsert(
        collection_name=COLLECTION_SUBSCRIPTIONS,
        points=[models.PointStruct(id=sub_id, vector=[0.0] * VECTOR_DIM, payload=payload)]
    )


def add_subscription_record(userId, generatedQAId):
    """Link a user to a specific question bank."""
    sub_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{userId}_{generatedQAId}"))

    payload = {
        "userId": str(userId).strip().lower(),
        "generatedQAId": generatedQAId,
        "subscribedAt": datetime.now().isoformat(),
    }

    client.upsert(
        collection_name=COLLECTION_SUBSCRIPTIONS,
        points=[models.PointStruct(
            id=sub_id,
            vector=[0.0] * VECTOR_DIM,
            payload=payload
        )]
    )
    return sub_id




def fetch_subscribed_questions(userId):
    userIdClean = str(userId).strip().lower()

    # 1. Find all bank IDs the user has access to
    subs = client.scroll(
        collection_name=COLLECTION_SUBSCRIPTIONS,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))]
        ),
        limit=100
    )[0]

    qbank_ids = [s.payload["generatedQAId"] for s in subs]
    if not qbank_ids:
        return []

    # 2. Fetch questions from the Questions Collection belonging to these banks
    questions, _ = client.scroll(
        collection_name=COLLECTION_QUESTIONS,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="generatedQAId", match=models.MatchAny(any=qbank_ids))]
        ),
        limit=500,
        with_payload=True
    )

    return [q.payload for q in questions]



def fetch_public_marketplace():
    """Fetches all curated banks with question counts."""

    ADMIN_ID = "vabtoa3ri7e9juu3cg33vzmw9cs2"
    search_filter = models.Filter(
        must=[
            models.FieldCondition(key="public", match=models.MatchValue(value=True)),
            models.FieldCondition(key="userId", match=models.MatchValue(value=ADMIN_ID))
        ]
    )

    banks, _ = client.scroll(
        collection_name=COLLECTION_MCQ,
        scroll_filter=search_filter,
        limit=100,
        with_payload=True
    )

    results = []
    for b in banks:
        gen_id = b.payload.get("generatedQAId")

        # Get count for each public bank
        count = client.count(
            collection_name=COLLECTION_QUESTIONS,
            count_filter=models.Filter(
                must=[models.FieldCondition(key="generatedQAId", match=models.MatchValue(value=gen_id))]
            )
        ).count

        results.append({
            "generatedQAId": gen_id,
            "title": b.payload.get("title"),
            "description": b.payload.get("description"),
            "totalQuestions": count,  # Added this
            "isPublic": True,
            "canEdit": False
        })
    return results


def toggle_bank_public_status(generatedQAId: str, is_public: bool):
    """Toggle the public flag for a question bank."""
    try:
        results = client.retrieve(
            collection_name=COLLECTION_MCQ,
            ids=[generatedQAId],
            with_payload=True
        )

        if not results:
            return False

        payload = _extract_payload(results[0])
        payload["public"] = is_public

        vec = embed(f"{payload.get('title', '')} {payload.get('description', '')}")[0]
        client.upsert(
            collection_name=COLLECTION_MCQ,
            points=[models.PointStruct(
                id=generatedQAId,
                vector=vec,
                payload=payload
            )]
        )
        return True
    except Exception as e:
        print(f"[ERROR] toggle_bank_public_status: {e}")
        return False


def update_user_metadata_in_qdrant(userId: str, new_username: str):
    print(f"[UPDATE] Starting global name sync for User: {userId} -> {new_username}")

    # We search for BOTH the raw ID and the lowercase ID to be safe
    user_ids_to_check = list(set([str(userId).strip(), str(userId).strip().lower()]))

    sync_filter = models.Filter(
        should=[
            models.FieldCondition(key="userId", match=models.MatchValue(value=uid))
            for uid in user_ids_to_check
        ]
    )

    # 1. Update MCQ Collection (Question Banks)
    # Use a loop to ensure we catch EVERY bank, not just the first 10
    next_offset = None
    banks_updated = 0
    while True:
        banks, next_offset = client.scroll(
            collection_name=COLLECTION_MCQ,
            scroll_filter=sync_filter,
            limit=100,
            offset=next_offset,
            with_payload=True
        )
        for b in banks:
            client.set_payload(
                collection_name=COLLECTION_MCQ,
                payload={"userName": new_username},
                points=[b.id]
            )
            banks_updated += 1
        if not next_offset:
            break

    # 2. Update Questions Collection
    questions_updated = 0
    next_offset = None
    while True:
        q_scroll, next_offset = client.scroll(
            collection_name=COLLECTION_QUESTIONS,
            scroll_filter=sync_filter,
            limit=500,  # Higher limit for questions
            offset=next_offset,
            with_payload=False  # We only need the IDs to update payload
        )

        if not q_scroll:
            break

        # Batch update payloads for performance
        q_ids = [q.id for q in q_scroll]
        client.set_payload(
            collection_name=COLLECTION_QUESTIONS,
            payload={"userName": new_username},
            points=q_ids
        )
        questions_updated += len(q_ids)

        if not next_offset:
            break

    print(f"[SUCCESS] Sync Complete. Updated {banks_updated} banks and {questions_updated} questions.")
    return True


def fetch_community_marketplace(limit=20):
    """
    Fetches public banks created by non-admin users.
    Excludes the hardcoded ADMIN_USER_ID.
    """
    from app import ADMIN_USER_ID  # Importing here to avoid circular imports if necessary

    # Filter: public must be True AND userId must NOT be Admin
    search_filter = models.Filter(
        must=[
            models.FieldCondition(key="public", match=models.MatchValue(value=True))
        ],
        must_not=[
            models.FieldCondition(key="userId", match=models.MatchValue(value=ADMIN_USER_ID))
        ]
    )

    banks, _ = client.scroll(
        collection_name=COLLECTION_MCQ,
        scroll_filter=search_filter,
        limit=limit,
        with_payload=True
    )

    results = []
    for b in banks:
        gen_id = b.payload.get("generatedQAId")

        # Get count for each community bank
        count = client.count(
            collection_name=COLLECTION_QUESTIONS,
            count_filter=models.Filter(
                must=[models.FieldCondition(key="generatedQAId", match=models.MatchValue(value=gen_id))]
            )
        ).count

        results.append({
            "generatedQAId": gen_id,
            "title": b.payload.get("title") or "Untitled Bank",
            "description": b.payload.get("description") or "",
            "totalQuestions": count,
            "userName": b.payload.get("userName") or "Community Member",
            "userId": b.payload.get("userId"),
            "isPublic": True,
            "canEdit": False
        })

    return results




def fetch_user_public_banks(userId):
    """
    Fetches only the question banks for a specific user that are marked as public.
    Useful for viewing a user's public profile.
    """
    userIdClean = str(userId).strip().lower()

    # Filter: Must match User ID AND Must be Public
    search_filter = models.Filter(
        must=[
            models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean)),
            models.FieldCondition(key="public", match=models.MatchValue(value=True))
        ]
    )

    # Scroll through the MCQ collection
    banks, _ = client.scroll(
        collection_name=COLLECTION_MCQ,
        scroll_filter=search_filter,
        limit=100,  # Adjust limit as needed
        with_payload=True
    )

    results = []
    for b in banks:
        gen_id = b.payload.get("generatedQAId")

        # Optional: Get the real-time question count for the UI
        # If performance is slow, you can remove this count query
        count = client.count(
            collection_name=COLLECTION_QUESTIONS,
            count_filter=models.Filter(
                must=[models.FieldCondition(key="generatedQAId", match=models.MatchValue(value=gen_id))]
            )
        ).count

        results.append({
            "generatedQAId": gen_id,
            "title": b.payload.get("title", "Untitled"),
            "description": b.payload.get("description", ""),
            "userName": b.payload.get("userName", ""),
            "createdAt": b.payload.get("createdAt"),
            "totalQuestions": count,
            "isPublic": True,
            "userId": userIdClean,
            "linkedSourceId": b.payload.get("linkedSourceId")
        })

    return results


def search_marketplace_banks(query_text: str, limit: int = 5):
    """
    Performs a semantic search on Public Question Banks using FastEmbed.
    """
    try:
        # 1. Convert text query to vector
        # Your 'embed' function already handles FastEmbed logic and returns a list of lists.
        # We take [0] because we are embedding a single query string.
        query_vector = embed(query_text)[0]

        # 2. Filter: Only search banks that are PUBLIC
        search_filter = models.Filter(
            must=[
                models.FieldCondition(key="public", match=models.MatchValue(value=True))
            ]
        )

        # 3. Perform Vector Search
        hits = client.query_points(
            collection_name=COLLECTION_MCQ,
            query=query_vector,
            query_filter=search_filter,
            limit=limit,
            with_payload=True
        ).points

        results = []
        for hit in hits:
            payload = hit.payload

            # Optional: You can skip the 'totalQuestions' count here for speed,
            # or include it if your UI needs it immediately.
            results.append({
                "generatedQAId": payload.get("generatedQAId"),
                "title": payload.get("title", "Untitled"),
                "description": payload.get("description", ""),
                "userName": payload.get("userName", "Unknown"),
                "isDownloaded": False,  # Search results are generic
                "linkedSourceId": payload.get("linkedSourceId"),
                "score": hit.score  # Return score for relevance debugging
            })

        return results

    except Exception as e:
        print(f"[ERROR] search_marketplace_banks: {e}")
        return []





def initialize_bank_record(userId, title="Untitled", description="write a description", record_type="QBANK"):
    try:
        generatedQAId = str(uuid.uuid4())
        userIdClean = str(userId).strip().lower()
        createdAt = datetime.now().isoformat()

        # Determine file tag based on type
        # "MANUAL_FLASHCARD" helps you track origin if you export data later
        pdf_file = "MANUAL_FLASHCARD" if record_type == "FLASHCARD" else "MANUAL_CREATION"

        metadata_for_bank = {
            "userId": userIdClean,
            "title": title,
            "generatedQAId": generatedQAId,
            "description": description,
            "file_name": pdf_file,
            "createdAt": createdAt,
            # These will pass through your _to_payload_for_bank automatically:
            "type": record_type,
            "card_count": 0
        }

        # Embed title/desc for search
        bank_vector = embed(f"{title} {description}")[0]

        bank_point = models.PointStruct(
            id=generatedQAId,
            vector=bank_vector,
            # Your existing function handles the new keys perfectly
            payload=_to_payload_for_bank(metadata_for_bank)
        )

        client.upsert(collection_name=COLLECTION_MCQ, points=[bank_point])
        return generatedQAId

    except Exception as e:
        print("initialize_bank_record error:", e)
        return None


def fetch_user_flashcards(user_id):
    """
    Queries Qdrant for all items where userId matches and type is 'FLASHCARD'.
    Calculates the real-time card count for each deck.
    """
    # 1. Clean the ID
    user_id_clean = str(user_id).strip().lower()

    try:
        search_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="userId",
                    match=models.MatchValue(value=user_id_clean)
                ),
                models.FieldCondition(
                    key="type",
                    match=models.MatchValue(value="FLASHCARD")
                )
            ]
        )

        results, _ = client.scroll(
            collection_name=COLLECTION_MCQ,
            scroll_filter=search_filter,
            limit=100,
            with_payload=True,
            with_vectors=False
        )

        decks = []
        for point in results:
            p = point.payload

            # --- THE FIX: Real-time Count ---
            # We ask Qdrant: "How many questions have this deck's ID?"
            count_result = client.count(
                collection_name=COLLECTION_QUESTIONS,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="generatedQAId",
                            match=models.MatchValue(value=point.id)
                        )
                    ]
                )
            )
            real_count = count_result.count
            # --------------------------------

            decks.append({
                "id": point.id,
                "title": p.get("title", "Untitled"),
                "subtitle": p.get("description", ""),
                "totalCards": real_count,  # <--- Send the real count!
                "type": p.get("type", "FLASHCARD"),
                "createdAt": p.get("createdAt")
            })

        return decks

    except Exception as e:
        print(f"Error in fetch_user_flashcards: {e}")
        raise e


# vector_db.py

def create_indexes():
    """Ensure all required Qdrant collections and payload indexes exist."""
    ensure_collections()



#=======================================================================================================

def store_source_material(userId, title, text_chunks, class_name=None, subject=None, is_system=False):
    """
    Stores a PDF source with optional hierarchy tags.
    :param userId: Owner ID
    :param title: Filename (or Chapter Name)
    :param text_chunks: List of dicts
    :param class_name: e.g. "Class 10" (Optional)
    :param subject: e.g. "Physics" (Optional)
    :param is_system: Bool - True if this is a global 'System' file, False if personal.
    """
    try:
        userIdClean = str(userId).strip().lower()
        sourceId = str(uuid.uuid4())
        createdAt = datetime.now().isoformat()

        # Determine category: "SYSTEM" for the curated DB, "USER" for personal uploads
        category = "SYSTEM" if is_system else "USER"

        # 1. Store the "File Header" (Metadata)
        meta_payload = {
            "userId": userIdClean,
            "sourceId": sourceId,
            "title": title,
            "createdAt": createdAt,
            "type": "FILE_METADATA",
            "chunk_count": len(text_chunks),
            # New Hierarchy Fields
            "category": category,
            "class_name": class_name,  # Can be None
            "subject": subject  # Can be None
        }

        # Create a vector for the title
        header_vec = embed(title)[0]

        header_point = models.PointStruct(
            id=sourceId,
            vector=header_vec,
            payload=_to_payload_for_source(meta_payload)
        )

        # 2. Process Text Chunks
        points = []
        BATCH_SIZE = 100

        # Extract text for embedding
        texts_to_embed = [chunk['text'] for chunk in text_chunks]
        vectors = embed(texts_to_embed)

        for i, chunk in enumerate(text_chunks):
            chunkId = str(uuid.uuid4())

            chunk_payload = {
                "userId": userIdClean,
                "sourceId": sourceId,
                "type": "CONTENT_CHUNK",
                "text": chunk.get('text', ''),
                "page": chunk.get('page', 1),
                "index": i,
                "parent_title": title,
                # Store context here too for better RAG filtering later if needed
                "subject_context": subject
            }

            p = models.PointStruct(
                id=chunkId,
                vector=vectors[i],
                payload=_to_payload_for_source(chunk_payload)
            )
            points.append(p)

            # Batch upsert
            if len(points) >= BATCH_SIZE:
                client.upsert(collection_name=COLLECTION_SOURCES, points=points)
                points = []

        # Upsert remaining points
        if points:
            client.upsert(collection_name=COLLECTION_SOURCES, points=points)

        # Upsert the header last
        client.upsert(collection_name=COLLECTION_SOURCES, points=[header_point])

        print(f"[INFO] Stored '{title}' (Category: {category}, Class: {class_name}, Sub: {subject})")
        return sourceId

    except Exception as e:
        print(f"[ERROR] store_source_material: {e}")
        return None


def fetch_user_sources(userId):
    """
    Returns a list of PERSONAL uploaded files (excludes System files).
    """
    userIdClean = str(userId).strip().lower()

    # Filter: userId match AND Type=FILE_METADATA AND Category=USER
    filt = models.Filter(
        must=[
            models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean)),
            models.FieldCondition(key="type", match=models.MatchValue(value="FILE_METADATA")),
            models.FieldCondition(key="category", match=models.MatchValue(value="USER"))
        ]
    )

    results, _ = client.scroll(
        collection_name=COLLECTION_SOURCES,
        scroll_filter=filt,
        limit=100,
        with_payload=True,
        with_vectors=False
    )

    sources = []
    for r in results:
        p = r.payload
        sources.append({
            "sourceId": p.get("sourceId"),
            "title": p.get("title"),
            "createdAt": p.get("createdAt"),
            "chunk_count": p.get("chunk_count", 0)
        })
    return sources


def get_system_hierarchy():
    """
    Fetches ALL 'System' source metadata to build the Class->Subject->Chapter tree.
    Used for populating Flutter dropdowns.
    """
    # Filter: Type=FILE_METADATA AND Category=SYSTEM
    filt = models.Filter(
        must=[
            models.FieldCondition(key="type", match=models.MatchValue(value="FILE_METADATA")),
            models.FieldCondition(key="category", match=models.MatchValue(value="SYSTEM"))
        ]
    )

    # Scroll to get all system headers (up to 10k)
    results, _ = client.scroll(
        collection_name=COLLECTION_SOURCES,
        scroll_filter=filt,
        limit=10000,
        with_payload=True,
        with_vectors=False
    )

    # Build Tree: { "Class 10": { "Physics": [ {title, sourceId}... ] } }
    hierarchy = {}

    for r in results:
        p = r.payload
        c_name = p.get("class_name", "Uncategorized")
        subj = p.get("subject", "General")

        if c_name not in hierarchy:
            hierarchy[c_name] = {}
        if subj not in hierarchy[c_name]:
            hierarchy[c_name][subj] = []

        hierarchy[c_name][subj].append({
            "title": p.get("title"),
            "sourceId": p.get("sourceId"),
            "createdAt": p.get("createdAt")
        })

    return hierarchy

def delete_source_material(sourceId):
    """Deletes a file and ALL its text chunks."""
    try:
        # Filter deletes all points (Metadata + Chunks) that share this sourceId
        client.delete(
            collection_name=COLLECTION_SOURCES,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="sourceId", match=models.MatchValue(value=sourceId))]
                )
            )
        )
        print(f"[INFO] Deleted source {sourceId}")
        return True
    except Exception as e:
        print(f"[ERROR] delete_source_material: {e}")
        return False





def fetch_full_source_text(sourceId):
    """
    Retrieves the full text of a source by stitching together all its chunks.
    """
    try:
        # 1. Fetch all chunks for this source ID
        # We set a high limit to get the whole document
        filt = models.Filter(
            must=[
                models.FieldCondition(key="sourceId", match=models.MatchValue(value=sourceId)),
                models.FieldCondition(key="type", match=models.MatchValue(value="CONTENT_CHUNK"))
            ]
        )

        # Scroll through all chunks (in case it's a massive book)
        all_chunks = []
        next_offset = None

        while True:
            results, next_offset = client.scroll(
                collection_name=COLLECTION_SOURCES,
                scroll_filter=filt,
                limit=500,  # Batch size
                offset=next_offset,
                with_payload=True,
                with_vectors=False
            )

            for point in results:
                all_chunks.append(point.payload)

            if next_offset is None:
                break

        # 2. Sort chunks to ensure correct reading order
        # We sort by 'page' first, then by 'index' (if you used chunking within pages)
        sorted_chunks = sorted(all_chunks, key=lambda x: (int(x.get('page', 0)), int(x.get('index', 0))))

        # 3. Concatenate text
        full_text = "\n\n".join([chunk.get('text', '') for chunk in sorted_chunks])

        return full_text

    except Exception as e:
        print(f"[ERROR] fetch_full_source_text: {e}")
        return None


def update_question_result_in_db(attemptId, questionId, ai_score, ai_feedback, status):
    """
    Updates a single question's grading status inside the 'detailed_results' list
    of a submitted test in Qdrant.
    """
    try:
        # 1. Retrieve the existing submission payload
        points = client.retrieve(
            collection_name=COLLECTION_SUBMITTED,
            ids=[attemptId],
            with_payload=True
        )

        if not points:
            print(f"[ERROR] update_question_result: Attempt {attemptId} not found.")
            return False

        payload = _extract_payload(points[0])

        # 2. Parse detailed_results (handle both List and JSON String formats)
        detailed_results = payload.get("detailed_results", [])
        if isinstance(detailed_results, str):
            try:
                detailed_results = json.loads(detailed_results)
            except Exception:
                detailed_results = []

        # 3. Find and update the specific question
        updated = False
        for item in detailed_results:
            # Comparison as strings to be safe against UUID vs String types
            if str(item.get("questionId")) == str(questionId):
                item["ai_score"] = ai_score
                item["ai_feedback"] = ai_feedback
                item["status"] = status

                # Logic for UI correctness flag (assuming score out of 10)
                # > 5.0 is considered "passing" partial credit
                item["is_correct"] = float(ai_score) >= 5.0
                updated = True
                break

        if not updated:
            print(f"[WARN] Question {questionId} not found in attempt {attemptId}")
            return False

        # 4. Write the modified list back to Qdrant
        # We ensure detailed_results is stored as a list (Qdrant handles parsing)
        client.set_payload(
            collection_name=COLLECTION_SUBMITTED,
            payload={
                "detailed_results": detailed_results
            },
            points=[attemptId]
        )
        return True

    except Exception as e:
        print(f"[ERROR] update_question_result_in_db: {e}")
        return False


def finalize_submission_status(attemptId):
    """
    Recalculates the final score after background grading is complete
    and updates the status to 'complete'.
    """
    try:
        # 1. Fetch current data
        points = client.retrieve(
            collection_name=COLLECTION_SUBMITTED,
            ids=[attemptId],
            with_payload=True
        )

        if not points:
            return False

        payload = _extract_payload(points[0])

        # 2. Parse results
        detailed_results = payload.get("detailed_results", [])
        if isinstance(detailed_results, str):
            detailed_results = json.loads(detailed_results)

        total_questions = int(payload.get("total_questions") or 1)
        if total_questions == 0: total_questions = 1

        # 3. Recalculate Scores
        # We need to re-sum MCQ (boolean) + Descriptive (partial credit 0-1)
        mcq_correct_count = 0
        total_descriptive_points = 0.0

        for res in detailed_results:
            q_type = res.get("question_type", "MCQ").upper()

            if q_type == "MCQ":
                # Check explicit boolean flag from initial submission
                if res.get("is_correct") is True:
                    mcq_correct_count += 1
            else:
                # Descriptive: Normalize AI score (0-10) to partial credit (0-1)
                # Falls back to 0 if not yet graded
                raw_score = float(res.get("ai_score") or 0)
                partial_credit = raw_score / 10.0
                total_descriptive_points += partial_credit

        # Aggregate total correct (integer MCQs + float partials)
        total_correct_aggregate = mcq_correct_count + total_descriptive_points

        # Final Percentage Calculation
        final_score_percent = round((total_correct_aggregate / total_questions) * 100, 2)

        # 4. Update Qdrant
        client.set_payload(
            collection_name=COLLECTION_SUBMITTED,
            payload={
                "score": final_score_percent,
                "total_correct": total_correct_aggregate,
                "grading_status": "complete"
            },
            points=[attemptId]
        )
        print(f"[INFO] Finalized grading for {attemptId}. Score: {final_score_percent}%")
        return True

    except Exception as e:
        print(f"[ERROR] finalize_submission_status: {e}")
        return False





#===========================================================================================================
#Firebase Notification service
#===========================================================================================================



def store_user_fcm_token(user_id, token):
    try:
        user_id_clean = str(user_id).strip().lower()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, user_id_clean))

        # 1. Check if this profile point already exists in Qdrant
        existing = client.retrieve(
            collection_name=COLLECTION_USERS,
            ids=[point_id],
            with_payload=True
        )

        if existing and existing[0].payload:
            # 2. Safe Update: Use partial payload editing.
            # This mutates the token fields without touching 'tier' or 'generationCount'
            client.set_payload(
                collection_name=COLLECTION_USERS,
                payload={
                    "fcmToken": token,
                    "lastSeen": datetime.now().isoformat()
                },
                points=[point_id]
            )
            print(f"[INFO] Safely updated FCM token tokens for existing user: {user_id_clean}")
        else:
            # 3. Brand New User: Full baseline upsert
            payload = {
                "userId": user_id_clean,
                "fcmToken": token,
                "tier": "free",
                "generationCount": 0,
                "lastSeen": datetime.now().isoformat()
            }
            vec = [0.0] * VECTOR_DIM
            client.upsert(
                collection_name=COLLECTION_USERS,
                points=[models.PointStruct(id=point_id, vector=vec, payload=payload)]
            )
            print(f"[INFO] Initialized brand new profile tracking point for user: {user_id_clean}")
            
        return True
    except Exception as e:
        print(f"Error storing FCM token securely: {e}")
        return False


def get_user_fcm_token(user_id):
    try:
        user_id_clean = str(user_id).strip().lower()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, user_id_clean))

        points = client.retrieve(
            collection_name=COLLECTION_USERS,
            ids=[point_id],
            with_payload=True
        )

        if points:
            return points[0].payload.get("fcmToken")
        return None
    except Exception as e:
        print(f"Error fetching FCM token: {e}")
        return None





def process_and_store_flashcards(user_id, user_name, title, description, raw_flashcards, pdf_name):
    """
    Bridge function to format flashcards and save them to Qdrant.
    """
    # 1. Format for Qdrant (Adding IDs and Indices)
    indexed_flashcards = [
        {
            **card,
            "documentIndex": i,
            "questionId": str(uuid.uuid4()),
            "question_type": "FLASHCARD"
        }
        for i, card in enumerate(raw_flashcards)
    ]

    # 2. Use existing store_mcqs logic
    createdAt = datetime.now().isoformat()
    stored_id, all_have_answers = store_mcqs(
        user_id, user_name, title, description, indexed_flashcards, pdf_name, createdAt, is_public=False
    )

    # 3. Explicitly set the type to FLASHCARD in the MCQ collection
    # (Since store_mcqs is generic, we override the 'type' here)
    client.set_payload(
        collection_name=COLLECTION_MCQ,
        payload={"type": "FLASHCARD"},
        points=[stored_id]
    )

    return stored_id, len(indexed_flashcards)


def delete_subscription_record(userId, generatedQAId):
    """
    Removes a user's subscription to a specific question bank.
    Uses a filter to guarantee deletion based on the cleaned payload data.
    """
    try:
        userIdClean = str(userId).strip().lower()

        # Build a filter that strictly matches BOTH the user ID and the Bank ID
        delete_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="userId",
                    match=models.MatchValue(value=userIdClean)
                ),
                models.FieldCondition(
                    key="generatedQAId",
                    match=models.MatchValue(value=generatedQAId)
                )
            ]
        )

        # Tell Qdrant to delete any points matching this filter in the subscriptions collection
        client.delete(
            collection_name=COLLECTION_SUBSCRIPTIONS,
            points_selector=models.FilterSelector(filter=delete_filter)
        )

        print(f"[INFO] Successfully removed subscription for user {userIdClean} -> bank {generatedQAId}")
        return True

    except Exception as e:
        print(f"[ERROR] delete_subscription_record error: {e}")
        return False


def check_and_increment_generation(userId: str) -> Tuple[bool, int]:
    """
    Validates if a user is authorized to run a generation based on their tier.
    Enforces a strict lifetime limit of 5 total generations for the free tier.

    Returns:
        A tuple of (is_allowed: bool, remaining_generations: int)
        Note: remaining_generations returns -1 for premium accounts (unlimited).
    """
    try:
        userIdClean = str(userId).strip().lower()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, userIdClean))

        # 1. Retrieve the user record from your users collection
        points = client.retrieve(
            collection_name=COLLECTION_USERS,
            ids=[point_id],
            with_payload=True
        )

        # Safe baseline defaults for a brand-new user record
        payload = {
            "userId": userIdClean,
            "tier": "free",
            "generationCount": 0,
            "lastSeen": datetime.now().isoformat()
        }

        if points and points[0].payload:
            payload = points[0].payload

        # Extract operational values safely
        tier = payload.get("tier", "free")
        count = payload.get("generationCount", 0)

        # Premium users completely bypass usage limitations
        if tier == "premium":
            return True, -1

        # 2. Hard Lifetime Limit Enforcement
        if count >= 5:
            return False, 0

        # 3. Commit Increment
        new_count = count + 1
        payload.update({
            "generationCount": new_count,
            "lastSeen": datetime.now().isoformat()
        })

        # Write updated document structure back to Qdrant
        client.upsert(
            collection_name=COLLECTION_USERS,
            points=[models.PointStruct(id=point_id, vector=[0.0] * VECTOR_DIM, payload=payload)]
        )

        return True, (5 - new_count)

    except Exception as e:
        print(f"[ERROR] check_and_increment_generation failed: {e}")
        return True, 0


def update_user_tier(userId: str, tier: str) -> bool:
    """
    Updates a user's subscription access tier.
    Used by your payment webhook handlers to grant/revoke access.
    :param tier: Expected string values are either 'free' or 'premium'
    """
    try:
        userIdClean = str(userId).strip().lower()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, userIdClean))

        client.set_payload(
            collection_name=COLLECTION_USERS,
            payload={"tier": tier},
            points=[point_id]
        )
        print(f"[INFO] Successfully switched user {userIdClean} to tier: {tier}")
        return True
    except Exception as e:
        print(f"[ERROR] update_user_tier lookup failure: {e}")
        return False


def get_user_status(userId: str) -> dict:
    """
    Retrieves the current tier and calculations for remaining free generations
    without modifying database state.
    """
    try:
        userIdClean = str(userId).strip().lower()
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, userIdClean))

        points = client.retrieve(
            collection_name=COLLECTION_USERS,
            ids=[point_id],
            with_payload=True
        )

        if points and points[0].payload:
            payload = points[0].payload
            tier = payload.get("tier", "free")
            count = payload.get("generationCount", 0)
        else:
            # Default state if the user record doesn't exist yet
            tier = "free"
            count = 0

        remaining = -1 if tier == "premium" else max(0, 5 - count)
        return {"tier": tier, "generationCount": count, "remaining": remaining}

    except Exception as e:
        print(f"[ERROR] get_user_status failed: {e}")
        return {"tier": "free", "generationCount": 0, "remaining": 5}


def save_question_to_collection(userId: str, questionId: str, generatedQAId: str,
                                collectionName: str = "All Saved") -> str:
    """
    Saves a reference link bookmark for a specific question into a user custom folder folder collection.
    Uses a deterministic UUID tracking constraint to prevent duplication.
    """
    try:
        userIdClean = str(userId).strip().lower()
        folderNameClean = str(collectionName).strip() if collectionName else "All Saved"

        # Deterministic constraint link ID maps point unique limits cleanly
        bookmark_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{userIdClean}_{questionId}"))

        payload = {
            "userId": userIdClean,
            "questionId": questionId,
            "generatedQAId": generatedQAId,
            "collectionName": folderNameClean,
            "savedAt": datetime.now().isoformat()
        }

        # Standalone structural registration uses dummy array vectors
        client.upsert(
            collection_name=COLLECTION_SAVED_QUESTIONS,
            points=[models.PointStruct(id=bookmark_id, vector=[0.0] * VECTOR_DIM, payload=payload)]
        )
        return bookmark_id
    except Exception as e:
        print(f"[ERROR] save_question_to_collection structural lookup fail: {e}")
        raise e


def fetch_user_collection_names(userId: str) -> List[str]:
    """
    Scans bookmark payloads to extract all unique folder list names configured by the user profile.
    """
    try:
        userIdClean = str(userId).strip().lower()
        filt = models.Filter(must=[models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))])

        results, _ = client.scroll(
            collection_name=COLLECTION_SAVED_QUESTIONS,
            scroll_filter=filt,
            limit=5000,
            with_payload=True,
            with_vectors=False
        )

        collections_set = {"All Saved"}
        for point in results:
            # 🟢 FIX: Use your bulletproof internal payload extractor
            payload = _extract_payload(point)
            name = payload.get("collectionName")
            if name:
                collections_set.add(name)

        return sorted(list(collections_set))
    except Exception as e:
        print(f"[ERROR] fetch_user_collection_names extraction error: {e}")
        return ["All Saved"]


def fetch_saved_questions_by_collection(userId: str, collectionName: str = None) -> List[Dict[str, Any]]:
    """
    Retrieves bookmark reference logs, then hydra-fetches full structural payload text configurations
    from the parent baseline source engine question catalog.
    """
    try:
        userIdClean = str(userId).strip().lower()
        conditions = [models.FieldCondition(key="userId", match=models.MatchValue(value=userIdClean))]

        if collectionName and collectionName != "All Saved":
            conditions.append(
                models.FieldCondition(key="collectionName", match=models.MatchValue(value=collectionName.strip())))

        # 1. Fetch referencing bookmark links
        bookmark_points, _ = client.scroll(
            collection_name=COLLECTION_SAVED_QUESTIONS,
            scroll_filter=models.Filter(must=conditions),
            limit=2000,
            with_payload=True
        )

        # 🟢 FIX: Use your bulletproof internal payload extractor here as well
        target_question_ids = []
        for p in bookmark_points:
            payload = _extract_payload(p)
            q_id = payload.get("questionId")
            if q_id:
                target_question_ids.append(q_id)

        if not target_question_ids:
            return []

        # 2. Retrieve parent rich dataset configurations
        question_records = client.retrieve(
            collection_name=COLLECTION_QUESTIONS,
            ids=target_question_ids,
            with_payload=True
        )

        parsed_questions = []
        for q_point in question_records:
            payload = _extract_payload(q_point)
            if "options" in payload and isinstance(payload["options"], str):
                try:
                    payload["options"] = json.loads(payload["options"])
                except Exception:
                    pass
            parsed_questions.append(payload)

        return parsed_questions
    except Exception as e:
        print(f"[ERROR] fetch_saved_questions_by_collection dataset compile error: {e}")
        return []


def remove_saved_question(userId: str, questionId: str) -> bool:
    """
    Clears out the distinct custom bookmark mapping link parameter from the database cluster nodes.
    """
    try:
        userIdClean = str(userId).strip().lower()
        bookmark_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{userIdClean}_{questionId}"))

        client.delete(
            collection_name=COLLECTION_SAVED_QUESTIONS,
            points_selector=models.PointIdsList(points=[bookmark_id])
        )
        return True
    except Exception as e:
        print(f"[ERROR] remove_saved_question mutation error: {e}")
        return False
        
        
        
def fetch_random_collection_questions(userId: str, collectionName: str, num_questions: int = None) -> List[Dict[str, Any]]:
    """
    Fetches all questions from a custom user collection, randomly samples the requested
    amount, and shuffles option combinations for test stability.
    """
    try:
        # Reuses your existing bulletproof collection fetcher
        questions = fetch_saved_questions_by_collection(userId, collectionName)
        if not questions:
            return []
            
        if num_questions and num_questions < len(questions):
            selected = random.sample(questions, num_questions)
        else:
            selected = questions
            
        formatted = []
        for mcq in selected:
            mcq_copy = mcq.copy()
            options = mcq_copy.get("options", {})
            
            # Handle potential JSON string format variations safely
            if isinstance(options, str):
                try:
                    options = json.loads(options)
                except Exception:
                    options = {}
                    
            if isinstance(options, dict) and options:
                items = list(options.items())
                random.shuffle(items)
                mcq_copy["options"] = OrderedDict(items)
                
            formatted.append(mcq_copy)
        return formatted
    except Exception as e:
        print(f"[ERROR] fetch_random_collection_questions failed: {e}")
        return []


def save_job_status(job_id: str, status_data: Dict[str, Any]) -> bool:
    """Persist async upload/extraction job state in Qdrant across worker restarts."""
    try:
        payload = {"jobId": job_id, "updatedAt": datetime.now().isoformat()}
        for key, value in (status_data or {}).items():
            if isinstance(value, (dict, list)):
                payload[key] = json.dumps(value)
            else:
                payload[key] = value
        point = models.PointStruct(
            id=job_id,
            vector=[0.0] * VECTOR_DIM,
            payload=payload,
        )
        client.upsert(collection_name=COLLECTION_JOBS, points=[point])
        return True
    except Exception as e:
        print(f"[WARN] save_job_status failed for {job_id}: {e}")
        return False


def get_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """Fetch persisted async job state from Qdrant by job_id."""
    try:
        points = client.retrieve(
            collection_name=COLLECTION_JOBS,
            ids=[job_id],
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        payload = dict(_extract_payload(points[0]))
        if isinstance(payload.get("metrics"), str):
            try:
                payload["metrics"] = json.loads(payload["metrics"])
            except Exception:
                pass
        return payload
    except Exception as e:
        print(f"[WARN] get_job_status failed for {job_id}: {e}")
        return None


def authorize_point_access(
    collection_name: str,
    point_id: str,
    verified_uid: str,
    admin_uid: Optional[str] = None,
    allow_public: bool = False,
    allow_subscribed: bool = False,
    allow_system: bool = False,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Verify whether verified_uid may access a Qdrant point by ID.
    Returns ('ok' | 'not_found' | 'forbidden', payload).
    """
    try:
        points = client.retrieve(
            collection_name=collection_name,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return "not_found", None

        payload = _extract_payload(points[0])
        uid_clean = str(verified_uid or "").strip().lower()
        owner = str(payload.get("userId") or "").strip().lower()

        if admin_uid and uid_clean == str(admin_uid).strip().lower():
            return "ok", payload
        if owner and owner == uid_clean:
            return "ok", payload
        if allow_public and payload.get("public") is True:
            return "ok", payload
        if allow_system and str(payload.get("category") or "").upper() == "SYSTEM":
            return "ok", payload

        if allow_subscribed:
            subs = _normalize_scroll_result(
                client.scroll(
                    collection_name=COLLECTION_SUBSCRIPTIONS,
                    scroll_filter=models.Filter(
                        must=[
                            models.FieldCondition(key="userId", match=models.MatchValue(value=uid_clean)),
                            models.FieldCondition(key="generatedQAId", match=models.MatchValue(value=point_id)),
                        ]
                    ),
                    limit=1,
                    with_payload=False,
                    with_vectors=False,
                )
            )
            if subs:
                return "ok", payload

        return "forbidden", payload
    except Exception as e:
        print(f"[ERROR] authorize_point_access({collection_name}, {point_id}): {e}")
        return "forbidden", None


def _format_mcq_for_test(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a stored question payload and shuffle its options for test delivery."""
    mcq = dict(payload)
    options = mcq.get("options", {})
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except Exception:
            options = {}
    if isinstance(options, dict) and options:
        items = list(options.items())
        random.shuffle(items)
        mcq["options"] = OrderedDict(items)
    for key in ("predicted_subject", "predicted_concept"):
        if isinstance(mcq.get(key), str):
            try:
                mcq[key] = json.loads(mcq[key])
            except Exception:
                pass
    return mcq


def build_weak_practice_questions(
    userId: str,
    num_questions: int = 10,
    subject: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a practice set prioritizing questions the user previously answered incorrectly,
    supplemented by questions from their weakest subjects if needed.
    """
    user_clean = str(userId).strip().lower()
    target_subject = subject.strip().lower() if subject else None

    attempts = _normalize_scroll_result(
        client.scroll(
            collection_name=COLLECTION_SUBMITTED,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="userId", match=models.MatchValue(value=user_clean))]
            ),
            limit=200,
            with_payload=True,
            with_vectors=False,
        )
    )

    wrong_ids = []
    seen_wrong = set()
    for point in attempts:
        payload = _extract_payload(point)
        details = payload.get("detailed_results", [])
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except Exception:
                details = []
        for item in details:
            if not isinstance(item, dict):
                continue
            qid = item.get("questionId") or item.get("id")
            if qid and item.get("is_correct") is False and qid not in seen_wrong:
                seen_wrong.add(qid)
                wrong_ids.append(qid)

    hydrated_wrong = []
    weak_subject_counts = collections.Counter()
    if wrong_ids:
        retrieved = client.retrieve(
            collection_name=COLLECTION_QUESTIONS,
            ids=wrong_ids[:200],
            with_payload=True,
            with_vectors=False,
        )
        for pt in retrieved:
            p = _extract_payload(pt)
            subj = p.get("predicted_subject")
            if isinstance(subj, str):
                try:
                    subj = json.loads(subj)
                except Exception:
                    subj = {}
            label = subj.get("label") if isinstance(subj, dict) else None
            if label:
                weak_subject_counts[label] += 1
            if target_subject and (not label or label.strip().lower() != target_subject):
                continue
            hydrated_wrong.append(_format_mcq_for_test(p))

    random.shuffle(hydrated_wrong)
    selected = hydrated_wrong[:num_questions]

    # Supplement from the user's owned questions in their weak subject(s) if more are requested.
    if len(selected) < num_questions:
        existing_ids = {q.get("questionId") for q in selected if q.get("questionId")}
        weak_labels = {target_subject} if target_subject else {lbl.lower() for lbl, _ in weak_subject_counts.most_common(3)}
        owned = _normalize_scroll_result(
            client.scroll(
                collection_name=COLLECTION_QUESTIONS,
                scroll_filter=models.Filter(
                    must=[models.FieldCondition(key="userId", match=models.MatchValue(value=user_clean))]
                ),
                limit=500,
                with_payload=True,
                with_vectors=False,
            )
        )
        extras = []
        for pt in owned:
            p = _extract_payload(pt)
            qid = p.get("questionId")
            if not qid or qid in existing_ids:
                continue
            subj = p.get("predicted_subject")
            if isinstance(subj, str):
                try:
                    subj = json.loads(subj)
                except Exception:
                    subj = {}
            label = subj.get("label", "").strip().lower() if isinstance(subj, dict) else ""
            if weak_labels and label not in weak_labels:
                continue
            extras.append(_format_mcq_for_test(p))
        random.shuffle(extras)
        selected.extend(extras[: max(0, num_questions - len(selected))])

    return {
        "questions": selected,
        "wrong_questions_count": len(hydrated_wrong),
        "weak_subjects": [lbl for lbl, _ in weak_subject_counts.most_common(5)],
    }


if __name__ == "__main__":
    # Run collection creation/index setup explicitly with: python vector_db.py
    ensure_collections()
