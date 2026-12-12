import firebase_admin
from firebase_admin import credentials, messaging, auth
import os
import base64
import json

# Initialize Firebase Admin SDK
try:
    # 1. Try Local File (Development)
    if os.path.exists("firebase_credentials.json"):
        cred = credentials.Certificate("firebase_credentials.json")
        print("[INFO] Firebase initialized from local JSON file.")

    # 2. Try Environment Variable (Render Production)
    elif os.environ.get("FIREBASE_CREDENTIALS_BASE64"):
        # Decode the Base64 string back into a JSON dictionary
        encoded_creds = os.environ.get("FIREBASE_CREDENTIALS_BASE64")
        decoded_bytes = base64.b64decode(encoded_creds)
        creds_dict = json.loads(decoded_bytes.decode('utf-8'))

        cred = credentials.Certificate(creds_dict)
        print("[INFO] Firebase initialized from Environment Variable.")

    else:
        # Fallback: Raise error if neither exists
        raise FileNotFoundError(
            "No credentials found! Add firebase_credentials.json locally or FIREBASE_CREDENTIALS_BASE64 on Render.")

    # Initialize the app with the credentials found
    firebase_admin.initialize_app(cred)
    print("[INFO] Firebase Admin initialized successfully.")

except Exception as e:
    print(f"[CRITICAL] Firebase initialization failed: {e}")


import pickle
import random
import threading
import uuid
from collections import Counter, OrderedDict
from datetime import datetime
from functools import wraps
from typing import Dict, Any, Tuple, List

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from qdrant_client import QdrantClient, models
from werkzeug.utils import secure_filename

from gradio_api import latex_model, call_feeedback_api, get_grading_report, grade_student_answer, extract_text_from_image, check_huggingface_spaces




ADMIN_USER_ID = "vabtoa3ri7e9juu3cg33vzmw9cs2"


def is_admin(user_id):
    return str(user_id).strip().lower() == ADMIN_USER_ID.lower()
    


from functools import wraps

def require_auth(f):
    """
    Cryptographically verifies the Firebase ID Token sent in the Authorization header.
    Injects request.verified_uid into the request context for matching checks.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        auth_header = request.headers.get('Authorization')
        
        if not auth_header or not auth_header.startswith('Bearer '):
            print("[SECURITY REJECT] Missing or malformed Authorization header.")
            return jsonify({
                "error": "Unauthorized", 
                "message": "Access denied. Cryptographic authentication token is missing."
            }), 401
            
        token = auth_header.split('Bearer ')[1]
        
        try:
            # Mandate signature verification via the Firebase Admin SDK
            decoded_token = auth.verify_id_token(token)
            # Bind the bulletproof verified UID directly to the request object
            request.verified_uid = decoded_token['uid']
        except Exception as e:
            print(f"[SECURITY REJECT] Token verification failed: {e}")
            return jsonify({
                "error": "Unauthorized", 
                "message": "Access denied. Secure cryptographic token has expired or is invalid."
            }), 401
            
        return f(*args, **kwargs)
    return decorated_function


def _require_same_user(target_user_id):
    """Return a 403 JSON response if target_user_id does not match the verified token UID (unless admin)."""
    verified = str(getattr(request, "verified_uid", "") or "").strip().lower()
    if is_admin(verified):
        return None
    if not target_user_id or str(target_user_id).strip().lower() != verified:
        return jsonify({"error": "Forbidden", "message": "Access denied for this user."}), 403
    return None


def _require_point_access(collection_name, point_id, **kwargs):
    """Return (error_response, payload) enforcing ownership/access rules via Qdrant."""
    verified = str(getattr(request, "verified_uid", "") or "").strip().lower()
    status, payload = authorize_point_access(
        collection_name=collection_name,
        point_id=point_id,
        verified_uid=verified,
        admin_uid=ADMIN_USER_ID,
        **kwargs,
    )
    if status == "not_found":
        return (jsonify({"error": "Resource not found"}), 404), None
    if status == "forbidden":
        return (jsonify({"error": "Forbidden", "message": "Access denied for this resource."}), 403), None
    return None, payload


"""
===========================================================


MODEL OPTIONS


===========================================================
"""
app = Flask(__name__)

CORS(app)

"""
====================================================================

Helper Functions

====================================================================
"""

from vector_db import (store_mcqs, fetch_mcqs, fetch_random_mcqs, store_test_session, fetch_test_by_testId, \
    test_sessions_by_userId, store_submitted_test, submitted_tests_by_userId, add_single_question, \
    update_single_question, delete_single_question, store_mcqs_for_manual_creation, delete_mcq_bank, \
    delete_submitted_test_by_id, delete_test_session_by_id, update_test_session, update_question_bank_metadata, \
    fetch_submitted_test_by_testId, delete_submitted_test_attempt, update_answer_flag_in_qdrant, normalize_answer, \
    fetch_question_banks_metadata, fetch_question_context, client, COLLECTION_MCQ, COLLECTION_TEST_SESSIONS, \
    COLLECTION_SUBMITTED, COLLECTION_SOURCES, _extract_payload, add_subscription_record, \
    fetch_subscribed_questions, toggle_bank_public_status, fetch_public_marketplace, update_user_metadata_in_qdrant, fetch_community_marketplace, \
    initialize_bank_record, fetch_user_flashcards, store_source_material, delete_source_material, fetch_user_sources, fetch_full_source_text, \
    update_question_result_in_db, finalize_submission_status, fetch_user_public_banks, search_marketplace_banks, get_system_hierarchy, process_and_store_flashcards, check_and_increment_generation, get_user_status, \
    fetch_random_collection_questions, check_qdrant_connection, save_job_status, get_job_status, authorize_point_access, \
    build_weak_practice_questions)


def format_mcq(mcq):
    return {
        "question": mcq.get("question") or mcq.get("ques") or mcq.get("q"),
        "noise": mcq.get("noise"),
        "image": mcq.get("image") or mcq.get("img"),
        "options": mcq.get("options") or mcq.get("opts"),
        "answer": mcq.get("answer") or mcq.get("ans") or mcq.get("correct")
    }
# ===================================================
# uncomment the text below to use gemini pipeline instead of the pre-trained model
# ===================================================

class Vocab:
    """Vocabulary class for serialization and lookup."""

    def __init__(self, min_freq=1, unk_token="<UNK>", pad_token="<PAD>"):
        self.min_freq = min_freq
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.freq = Counter()
        self.itos = []
        self.stoi = {}

    def __len__(self):
        return len(self.itos)

    def __getitem__(self, token: str) -> int:
        """Allows lookup using word_vocab[token]. Returns UNK index if token is not found."""
        # Returns the index of the token, or the index of <UNK> if not found.
        return self.stoi.get(token, self.stoi[self.unk_token])

    # Methods for pickle serialization
    def __getstate__(self):
        return {
            'min_freq': self.min_freq,
            'unk_token': self.unk_token,
            'pad_token': self.pad_token,
            'itos': self.itos,
            'stoi': self.stoi,
        }

    def __setstate__(self, state):
        self.min_freq = state['min_freq']
        self.unk_token = state['unk_token']
        self.pad_token = state['pad_token']
        self.itos = state['itos']
        self.stoi = state['stoi']
        self.freq = Counter()


def load_vocabs(path: str) -> Tuple[Vocab, Vocab]:
    """Loads word and character vocabularies from a pickle file."""
    try:
        with open(path, "rb") as f:
            word_vocab, char_vocab = pickle.load(f)

        if len(word_vocab) <= 2 or len(char_vocab) <= 2:
            raise IndexError("Vocabulary file loaded but sizes are suspiciously small.")

        return word_vocab, char_vocab
    except FileNotFoundError:
        raise FileNotFoundError(f"Vocab file not found at {path}. Please check the path.")
    except Exception as e:
        raise RuntimeError(f"Error loading vocabs from {path}: {e}")


UPLOAD_FOLDER = "/tmp"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==============================
#
# API
#
# ===============================



from vector_db import get_user_fcm_token

def send_push_notification(user_id, title, body, data=None):
    token = get_user_fcm_token(user_id)
    if not token:
        print(f"[WARN] No FCM token found for user {user_id}")
        return

    try:
        message = messaging.Message(
            notification=messaging.Notification(
                title=title,
                body=body,
            ),
            data=data or {},
            token=token,
        )
        response = messaging.send(message)
        print(f"[INFO] Notification sent: {response}")
    except Exception as e:
        print(f"[ERROR] Failed to send notification: {e}")




# In-memory cache backed by Qdrant COLLECTION_JOBS for multi-worker / restart durability.
processing_tasks = {}


def _set_job_status(job_id: str, payload: Dict[str, Any]):
    processing_tasks[job_id] = payload
    save_job_status(job_id, payload)


def _get_job_status(job_id: str):
    task = processing_tasks.get(job_id)
    if task is not None:
        return task
    persisted = get_job_status(job_id)
    if persisted is not None:
        processing_tasks[job_id] = persisted
    return persisted




def background_task(job_id, user_id, user_name, title, description, pdf_bytes, pdf_name):
    """The heavy lifting happens here in a separate thread."""
    try:
        print(f"[THREAD START] Processing job: {job_id}")

        print("[STEP] Calling LayoutLM model directly...")
        final_data = None
        
        try:
            # 🔄 NEW: Iterate through the generator to catch estimation and final results
            for result in latex_model(pdf_bytes, pdf_name):
                if result["type"] == "estimation":
                    print(f"[INFO] Estimation received for {job_id}")
                    _set_job_status(job_id, {
                        **(_get_job_status(job_id) or {}),
                        "status": "estimating",
                        "metrics": result["data"]
                    })
                    
                elif result["type"] == "final":
                    print(f"[INFO] Final data received for {job_id}")
                    final_data = result["data"]
                    
            if not final_data:
                raise ValueError("Generator finished but no final data was yielded.")
                
        except Exception as e:
            print("[ERROR] latex_model failed → switching to YOLO model fallback")
            print("Reason:", e)
            _set_job_status(job_id, {
                **(_get_job_status(job_id) or {}),
                "status": "processing_fallback"
            })
            final_data = call_yolo_api(pdf_bytes, pdf_name)

        if not final_data:
            raise ValueError("Both LayoutLM and YOLO fallback failed to produce data.")

        # 4. Add index to MCQs (Exactly as you had it)
        indexed_mcqs = [
            {
                **mcq,
                "documentIndex": i,
                "questionId": str(uuid.uuid4())
            }
            for i, mcq in enumerate(final_data)
        ]

        # 5. Store in vector DB (Exactly as you had it)
        print("[STEP] Storing Question Bank in vector database...")
        createdAtTimestamp = datetime.now().isoformat()

        # This is where your 2-minute delay happens
        stored_id, all_have_answers = store_mcqs(
            user_id, user_name, title, description, indexed_mcqs, pdf_name, createdAtTimestamp
        )

        # SAVE THE RESULT so the status endpoint can find it (Exactly as you had it)
        _set_job_status(job_id, {
            "status": "completed",
            "generatedQAId": stored_id,
            "userId": user_id,
            "userName": user_name,
            "fileName": pdf_name,
            "createdAt": createdAtTimestamp,
            "answerFound": all_have_answers
        })
        print(f"[THREAD SUCCESS] Job {job_id} stored with id={stored_id}")

        # Send push notification (Exactly as you had it)
        send_push_notification(
            user_id=user_id,
            title="Processing Complete! ✅",
            body=f"Your file '{pdf_name}' is ready. {len(indexed_mcqs)} questions generated.",
            data={
                "type": "upload_complete",
                "jobId": job_id,
                "generatedQAId": stored_id
            }
        )

    except Exception as e:
        print(f"[THREAD ERROR] Job {job_id} failed: {str(e)}")
        # Handle failures (Exactly as you had it)
        _set_job_status(job_id, {"status": "failed", "error": str(e)})

        send_push_notification(
            user_id=user_id,
            title="Processing Failed ❌",
            body=f"We couldn't process '{pdf_name}'. Please try again.",
            data={
                "type": "upload_failed",
                "jobId": job_id,
                "error": str(e)
            }
        )



        

@app.route("/question-banks/upload", methods=["POST"])
@require_auth
def upload_pdf():
    print(f"\n[START] /question-banks/upload request received")

    # 1. Validate inputs
    user_id = request.form.get("userId")
    user_name = request.form.get("userName", "User")
    title = request.form.get("title")
    description = request.form.get("description")
    pdf_file = request.files.get("pdf")

    if not pdf_file:
        return jsonify({"error": "PDF file not provided"}), 400

    if not all([user_id, title, description]):
        return jsonify({"error": "userId, title, description are required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    # 🛑 👇 INSERT THE GENERATION GATE HERE 👇 🛑
    is_allowed, remaining = check_and_increment_generation(user_id)
    if not is_allowed:
        print(f"[REJECT] User {user_id} blocked. Lifetime free generation limit reached.")
        return jsonify({
            "status": "limit_reached",
            "error": "Upgrade Required",
            "message": "You have used all 5 lifetime free PDF extractions. Please upgrade to Praksis Pro for unlimited access."
        }), 403  # HTTP 403 Forbidden lets your Flutter app know to pop up the paywall overlay
        # 🛑 👆 END OF GENERATION GATE 👆 🛑

    # 2. Prepare data for the thread
    pdf_bytes = pdf_file.read()
    pdf_name = secure_filename(pdf_file.filename)
    job_id = str(uuid.uuid4())  # Unique ID for Flutter to track

    # Initialize the status
    _set_job_status(job_id, {"status": "processing", "userId": user_id})

    # 🚀 START THREAD
    # We pass all the data the thread needs to finish the job
    thread = threading.Thread(
        target=background_task,
        args=(job_id, user_id, user_name, title, description, pdf_bytes, pdf_name)
    )
    thread.start()

    # RETURN IMMEDIATELY
    # Flutter gets this in 100ms and knows the work has started.
    print(f"[INFO] Thread started. Returning jobId: {job_id}")
    return jsonify({
        "status": "processing",
        "jobId": job_id,
        "message": "File received and processing started."
    }), 202


@app.route("/question-banks/status/<job_id>", methods=["GET"])
@require_auth
def get_status(job_id):
    """Poll async PDF/image extraction status."""
    task = _get_job_status(job_id)

    if not task:
        return jsonify({"error": "Job not found"}), 404

    if task.get("userId"):
        auth_err = _require_same_user(task.get("userId"))
        if auth_err:
            return auth_err

    return jsonify(task)



@app.route("/document-analysis", methods=["POST"])
@require_auth
def analyze_pdf():
    print(f"\n[START] /document-analysis request received")

    # 1. Validate inputs
    pdf_file = request.files.get("pdf")
    if not pdf_file:
        return jsonify({"error": "PDF file not provided"}), 400

    # 2. Keep PDF in memory
    print("[STEP] Reading PDF into memory...")
    pdf_bytes = pdf_file.read()
    pdf_name = secure_filename(pdf_file.filename)

    # 3. Call Feedback API for analysis
    print("[STEP] Calling feedback model for document analysis...")

    # Initialize variables, including the new dictionary
    total_pages = 0
    total_equations = 0
    equation_counts_per_page = {}  # <-- NEW: Initialize the variable

    try:
        # Call the function with in-memory bytes and filename
        feedback_data: Dict[str, Any] = call_feeedback_api(pdf_bytes, pdf_name)

        # Safely extract the returned values
        total_pages = feedback_data.get('Total Pages in PDF', 0)
        total_equations = feedback_data.get('Total Equations Detected', 0)

        # <-- CRITICAL FIX: Extract the new per-page data
        equation_counts_per_page = feedback_data.get('Equation Counts Per Page', {})

        print(f"[INFO] Analysis results: Pages={total_pages}, Equations={total_equations}")

        # 4. Return the analysis data immediately
        print("[END] Analysis request complete\n")
        return jsonify({
            "status": "success",
            "totalPages": total_pages,
            "totalEquations": total_equations,
            "fileName": pdf_name,  # Include filename for continuity
            # <-- CRITICAL FIX: Include the new data in the final JSON response
            "equationCountsPerPage": equation_counts_per_page
        })

    except Exception as e:
        print(f"[ERROR] call_feeedback_api failed: {e}")
        return jsonify({"error": f"Document analysis failed: {e}"}), 500







def background_image_task(job_id, user_id, user_name, title, description, image_data_list):
    """Heavy lifting for multiple images happens here."""
    try:
        print(f"[THREAD START] Processing Image Job: {job_id}")
        all_results = []

        # 2. Loop through each image (data already in memory as bytes)

        for idx, (file_bytes, filename) in enumerate(image_data_list, start=1):
            print(f"[STEP] Processing image {idx}/{len(image_data_list)}: {filename}")

            try:
                final_data = None
                for result in latex_model(file_bytes, filename):
                    if result["type"] == "estimation":
                        print(f"[INFO] Estimation received for {filename}")
                    elif result["type"] == "final":
                        final_data = result["data"]

                if final_data is None:
                    raise ValueError("No final data yielded for image")

                if isinstance(final_data, list):
                    all_results.extend(final_data)
                else:
                    all_results.append(final_data)

            except Exception as e:
                print(f"[ERROR] Failed on {filename}: {e}")

        # 4. Add index to MCQs
        indexed_mcqs = [
            {**mcq, "documentIndex": i, "questionId": str(uuid.uuid4())}
            for i, mcq in enumerate(all_results)
        ]

        # 5. Store in vector DB
        print("[STEP] Storing Question Bank in vector database...")
        createdAtTimestamp = datetime.now().isoformat()

        # Note: Using your existing store_mcqs function
        stored_id, all_have_answers = store_mcqs(
            user_id, user_name, title, description, indexed_mcqs, "multiple_images.zip", createdAtTimestamp
        )

        # Update the global task status so Flutter polling finds it
        _set_job_status(job_id, {
            "status": "completed",
            "generatedQAId": stored_id,
            "userId": user_id,
            "userName": user_name,
            "fileCount": len(image_data_list),
            "createdAt": createdAtTimestamp,
            "answerFound": all_have_answers
        })
        print(f"[THREAD SUCCESS] Image Job {job_id} stored with id={stored_id}")

        send_push_notification(
            user_id=user_id,
            title="Images Processed! 📸",
            body=f"Your {len(image_data_list)} images have been converted into questions.",
            data={
                "type": "upload_complete",
                "jobId": job_id,
                "generatedQAId": stored_id
            }
        )

    except Exception as e:
        print(f"[THREAD ERROR] Image Job {job_id} failed: {str(e)}")
        _set_job_status(job_id, {"status": "failed", "error": str(e)})

        send_push_notification(
            user_id=user_id,
            title="Image Processing Failed ❌",
            body="We encountered an error processing your images.",
            data={
                "type": "upload_failed",
                "jobId": job_id
            }
        )


@app.route("/question-banks/upload/images", methods=["POST"])
@require_auth
def upload_image():
    print("\n[START] /question-banks/upload/images request received")

    # 1. Validate inputs
    user_id = request.form.get("userId")
    user_name = request.form.get("userName", "User")
    title = request.form.get("title")
    description = request.form.get("description")
    image_files = request.files.getlist("image")

    if not image_files or len(image_files) == 0:
        return jsonify({"error": "No image file(s) provided"}), 400

    if not all([user_id, title, description]):
        return jsonify({"error": "userId, title, description are required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    # 🛑 👇 INSERT THE GENERATION GATE HERE 👇 🛑
    is_allowed, remaining = check_and_increment_generation(user_id)
    if not is_allowed:
        print(f"[REJECT] User {user_id} blocked. Lifetime free generation limit reached.")
        return jsonify({
            "status": "limit_reached",
            "error": "Upgrade Required",
            "message": "You have used all 5 lifetime free PDF extractions. Please upgrade to Praksis Pro for unlimited access."
        }), 403  # HTTP 403 Forbidden lets your Flutter app know to pop up the paywall overlay
        # 🛑 👆 END OF GENERATION GATE 👆 🛑

    # Pre-process files into memory before starting thread
    # We must do this because request.files is not thread-safe in Flask
    image_data_list = []
    for img_file in image_files:
        content = img_file.read()
        fname = secure_filename(img_file.filename)
        image_data_list.append((content, fname))

    job_id = str(uuid.uuid4())
    _set_job_status(job_id, {"status": "processing", "userId": user_id})

    # START THREAD
    thread = threading.Thread(
        target=background_image_task,
        args=(job_id, user_id, user_name, title, description, image_data_list)
    )
    thread.start()

    print(f"[INFO] Thread started for {len(image_data_list)} images. jobId: {job_id}")

    # Return 202 immediately so Flutter starts polling
    return jsonify({
        "status": "processing",
        "jobId": job_id,
        "message": f"Processing {len(image_data_list)} images in background."
    }), 202





@app.route("/question-banks", methods=["GET"])
@require_auth
def get_question_banks_by_user():
    userId = request.args.get("userId")
    if not userId:
        return jsonify({"error": "userId is required"}), 400

    # Normalize case like in store_mcqs
    userId = userId.strip().lower()
    auth_err = _require_same_user(userId)
    if auth_err:
        return auth_err

    banks = fetch_question_banks_metadata(userId)
    if not banks:
        return jsonify({"message": "No Question Banks found"})

    return jsonify(banks)



@app.route("/question-banks/<generatedQAId>", methods=["GET"])
@require_auth
def get_question_bank_by_id(generatedQAId):
    access_err, _ = _require_point_access(
        COLLECTION_MCQ,
        generatedQAId,
        allow_public=True,
        allow_subscribed=True,
    )
    if access_err:
        return access_err

    page = request.args.get('page', default=1, type=int)
    limit = request.args.get('limit', default=10000, type=int)

    # Change 'page_size' to 'limit' here to match your function definition
    result = fetch_mcqs(generatedQAId=generatedQAId, page=page, limit=limit)

    if not result:
        return jsonify({"error": "No MCQs found"}), 404

    return jsonify(result)






@app.route("/tests", methods=["POST"])
@require_auth
def generate_test():
    """
    API to fetch MCQs by generated-qa-Id OR collectionName and marks (limit),
    and create a new test entry.
    """
    data = request.get_json(silent=True) or request.form

    generatedQAId = data.get("generatedQAId")
    collectionName = data.get("collectionName")  # 🟢 NEW: Get collection parameters
    sourceType = data.get("sourceType", "qbank") # 🟢 NEW: Explicit tracking type
    marks = data.get("marks")
    userId = data.get("userId")
    testTitle = data.get("testTitle")
    totalTime = data.get("totalTime")

    # 🟢 NEW: Flexible validation clause
    if not generatedQAId and not collectionName:
        return jsonify({"error": "Either generatedQAId or collectionName is required"}), 400

    if userId:
        auth_err = _require_same_user(userId)
        if auth_err:
            return auth_err

    try:
        marks = int(marks)
    except (ValueError, TypeError):
        return jsonify({"error": "marks must be an integer"}), 400

    testId = str(uuid.uuid4())
    createdAt = datetime.now().isoformat()

    mcqs_data = []

    # 🟢 NEW: Selection Route Switching
    if sourceType == "collection" or collectionName:
        # Fetch directly from the user's custom collection
        mcqs_data = fetch_random_collection_questions(userId, collectionName or generatedQAId, num_questions=marks)
    else:
        # Fall back to standard Question Bank fetching logic
        test_data_results = fetch_random_mcqs(generatedQAId, num_questions=marks)
        if test_data_results:
            mcqs_data = test_data_results[0].get("metadata", {}).get("mcqs", [])

    if not mcqs_data:
        return jsonify({"message": "No MCQs found matching selection"}), 200

    # The list mcqs_data is now in the final, random order for the test.

    # 2. ASSIGN NEW SEQUENTIAL INDEX (testIndex)
    final_mcqs_for_storage = []
    for i, mcq in enumerate(mcqs_data):
        # Assign a sequential index starting from 1 for the client/storage
        mcq['testIndex'] = i + 1
        final_mcqs_for_storage.append(mcq)

    # 3. Store the session using the indexed list
    if userId:
        is_stored = store_test_session(userId, testId, testTitle, totalTime, createdAt, final_mcqs_for_storage)
        if not is_stored:
            return jsonify({"error": "Failed to store test session"}), 500

    # 4. Return the result
    return jsonify({
        "message": "Test created and stored successfully",
        "userId": userId,
        "testId": testId,
        "totalTime": totalTime,
        "createdAt": createdAt,
        "questions": final_mcqs_for_storage  # Return the indexed list
    }), 200



@app.route("/tests/combined", methods=["POST"])
@require_auth
def combined_test():
    data = request.get_json(silent=True) or request.form

    userId = data.get("userId")
    testTitle = data.get("testTitle")
    totalTime = data.get("totalTime")
    total_questions = data.get("total_questions")
    sources = data.get("sources")

    # Validate required inputs
    if not all([userId, testTitle, totalTime, total_questions, sources]) or not isinstance(sources, list):
        return jsonify(
            {"error": "userId, testTitle, total_questions, totalTime, and a list of sources are required"}), 400

    if not userId or request.verified_uid.lower() != str(userId).strip().lower():
        return jsonify({"error": "Forbidden", "message": "Identity validation check mismatch."}), 403

    try:
        total_questions = int(total_questions)
        if sum(s.get("percentage", 0) for s in sources) != 100:
            return jsonify({"error": "Percentages must sum to 100"}), 400
    except (ValueError, TypeError):
        return jsonify({"error": "total_questions must be an integer and percentages must be numbers"}), 400

    all_mcqs = []

    for source in sources:
        qa_id = source.get("generatedQAId")
        collection_name = source.get("collectionName")  # 🟢 NEW: Capture Collection Parameter
        source_type = source.get("sourceType", "qbank")  # 🟢 NEW: Capture Source Classification
        percentage = source.get("percentage")

        # 🟢 NEW: Updated validation to allow either identifier variation
        if not qa_id and not collection_name:
            return jsonify({"error": "Each source must have 'generatedQAId' or 'collectionName'"}), 400

        if not percentage:
            return jsonify({"error": "Each source must have a 'percentage'"}), 400

        # Calculate the number of questions for this source
        num_questions = round(total_questions * (percentage / 100))

        # 🟢 NEW: Mixed extraction logic routing
        if source_type == "collection" or collection_name:
            # Gather random questions from collection subset
            mcqs_data = fetch_random_collection_questions(userId, collection_name or qa_id, num_questions=num_questions)
            all_mcqs.extend(mcqs_data)
        else:
            # Fall back to standard question bank fetch
            mcqs_record = fetch_random_mcqs(generatedQAId=qa_id, num_questions=num_questions)
            if mcqs_record:
                all_mcqs.extend(mcqs_record[0].get("metadata", {}).get("mcqs", []))

    # Shuffle the combined list of all MCQs to finalize the test order
    random.shuffle(all_mcqs)

    if not all_mcqs:
        return jsonify({"message": "No MCQs found for the provided parameters"}), 200

    # Assign a new, sequential index (testIndex) to each question
    final_mcqs_for_storage = []
    for i, mcq in enumerate(all_mcqs):
        mcq['testIndex'] = i + 1
        final_mcqs_for_storage.append(mcq)

    # Generate test metadata
    testId = str(uuid.uuid4())
    createdAt = datetime.now().isoformat()

    # Store the test session with the indexed list
    store_test_session(userId, testId, testTitle, totalTime, createdAt, final_mcqs_for_storage)

    return jsonify({
        "userId": userId,
        "testId": testId,
        "testTitle": testTitle,
        "totalTime": totalTime,
        "createdAt": createdAt,
        "questions": final_mcqs_for_storage  # Return the correctly indexed list
    }), 200


@app.route("/tests/practice-weak", methods=["POST"])
@require_auth
def create_weak_practice_test():
    """Generate a test session prioritizing the user's missed questions and weak subjects."""
    data = request.get_json(silent=True) or {}
    user_id = data.get("userId") or request.verified_uid
    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    subject = data.get("subject")
    test_title = data.get("testTitle") or (f"Weak Topics Practice: {subject}" if subject else "Smart Revision: Missed Questions")
    try:
        num_questions = int(data.get("num_questions", 10))
        total_time = int(data.get("totalTime", max(10, num_questions * 2)))
    except (ValueError, TypeError):
        return jsonify({"error": "num_questions and totalTime must be integers"}), 400

    practice = build_weak_practice_questions(user_id, num_questions=max(1, min(num_questions, 50)), subject=subject)
    questions = practice.get("questions", [])
    if not questions:
        return jsonify({
            "message": "No missed questions or owned weak-topic questions found yet.",
            "questions": [],
            "weak_subjects": practice.get("weak_subjects", []),
        }), 200

    final_mcqs = []
    for idx, mcq in enumerate(questions):
        mcq["testIndex"] = idx + 1
        final_mcqs.append(mcq)

    test_id = str(uuid.uuid4())
    created_at = datetime.now().isoformat()
    if not store_test_session(user_id, test_id, test_title, total_time, created_at, final_mcqs):
        return jsonify({"error": "Failed to create practice test session"}), 500

    return jsonify({
        "message": "Practice test created",
        "userId": user_id,
        "testId": test_id,
        "testTitle": test_title,
        "totalTime": total_time,
        "createdAt": created_at,
        "wrong_questions_count": practice.get("wrong_questions_count", 0),
        "weak_subjects": practice.get("weak_subjects", []),
        "questions": final_mcqs,
    }), 200


@app.route("/tests/<testId>", methods=["GET"])
@require_auth
def testId(testId):
    """

    API to fetch a specific test session by its ID.
    """
    test_data = fetch_test_by_testId(testId)
    if not test_data:
        return jsonify({"error": "Test  not found"}), 200
    auth_err = _require_same_user(test_data.get("userId"))
    if auth_err:
        return auth_err
    for q in test_data.get("questions", []):
        q.pop("answer", None)

    return jsonify(test_data), 200


@app.route("/paper-sets/user/<userId>", methods=["GET"])
@require_auth
def test_history_by_userId(userId):
    auth_err = _require_same_user(userId)
    if auth_err:
        return auth_err
    test_history = test_sessions_by_userId(userId)
    if not test_history:
        return jsonify({"message": "No test sessions found"}), 200

    # remove answers before sending to frontend
    for test in test_history:
        for q in test.get("questions", []):
            q.pop("answer", None)  # removes if present

    return jsonify(test_history), 200








def background_grader(attemptId, answers, question_map, userId, testTitle):
    """
    Runs in a background thread to grade descriptive questions
    and update the database incrementally.
    """
    print(f"[BG] 🚀 Starting background grading for Attempt: {attemptId}")

    try:
        # Loop through user answers to find Descriptive ones
        for ans in answers:
            qid = str(ans.get("questionId"))
            user_ans = ans.get("your_answer", "")

            # Lookup question details
            q_details = question_map.get(qid)
            if not q_details: continue

            q_type = (q_details.get("question_type") or "MCQ").upper()
            has_options = bool(q_details.get("options"))

            # SKIP objective MCQs (already graded)
            if q_type in ("MCQ", "MULTIPLE CHOICE", "TRUE_FALSE", "TRUE/FALSE") or (q_type == "FLASHCARD" and has_options):
                continue

            # Process Descriptive / HTR
            source_id = q_details.get("linkedSourceId") or q_details.get("sourceId")

            if source_id and user_ans and len(str(user_ans)) > 1:
                # Fetch Context
                context_text = fetch_full_source_text(source_id)

                if context_text:
                    formatted_context = f"STORY CONTEXT:\n{context_text}\n\nEND OF CONTEXT"

                    try:
                        # --- 🐢 THE SLOW LLM CALL (500s+) ---
                        ai_result = grade_student_answer(
                            question=q_details.get("question", ""),
                            student_answer=user_ans,
                            context_text=formatted_context,
                            max_marks=q_details.get("marks", 5)
                        )

                        if ai_result.get("success"):
                            # Normalize score
                            raw_score = ai_result.get("suggested_mark") or ai_result.get("total_score") or 0

                            # --- UPDATE DB ROW ---
                            # This updates just this specific question in the array
                            update_question_result_in_db(
                                attemptId=attemptId,
                                questionId=qid,
                                ai_score=raw_score,
                                ai_feedback=ai_result.get("grading_feedback", "Feedback generated."),
                                status="graded"
                            )
                            print(f"[BG] ✅ Graded Question {qid}")
                        else:
                            print(f"[BG] ❌ AI Grading failed for {qid}: {ai_result.get('error')}")

                    except Exception as e:
                        print(f"[BG] ⚠️ Auto-grading exception for {qid}: {e}")

        # --- FINALIZE ---
        finalize_submission_status(attemptId)
        print(f"[BG] 🏁 Grading complete for Attempt: {attemptId}")

        # 🔔 NEW: Send Notification
        send_push_notification(
            user_id=userId,
            title="Grading Complete! 📝",
            body=f"Your test '{testTitle}' has been graded by AI.",
            data={
                "type": "grading_complete",
                "attemptId": attemptId
            }
        )

    except Exception as e:  # <--- THIS WAS MISSING
        print(f"[BG] ❌ CRITICAL ERROR in background grader: {e}")




@app.route("/tests/submit", methods=["POST"])
@require_auth
def submit_test():
    """
    Non-blocking Submission Endpoint.
    1. Grades MCQs immediately.
    2. Marks Descriptive questions as 'pending_grading'.
    3. Saves 'partial' submission to DB.
    4. Spawns background thread for LLM grading.
    5. Returns 200 OK immediately.
    """
    try:
        # --- 1. SETUP & PARSING ---
        data = request.get_json(silent=True) or {}
        userId = data.get("userId")
        testId = data.get("testId")
        testTitle = data.get("testTitle")
        timeSpent = data.get("timeSpent")
        totalTime = data.get("totalTime")
        answers = data.get("answers", [])

        if not all([userId, testId]):
            return jsonify({"error": "Missing required fields"}), 400

        auth_err = _require_same_user(userId)
        if auth_err:
            return auth_err

        submittedAt = datetime.now().isoformat()

        # Fetch Master Data
        test_data = fetch_test_by_testId(testId)
        if not test_data:
            return jsonify({"error": "Test not found"}), 404

        questions = test_data.get("questions", [])
        if isinstance(questions, str): questions = json.loads(questions)

        # O(1) Lookup Map
        question_map = {str(q.get("questionId")): q for q in questions if q.get("questionId")}

        # --- 2. FAST GRADING (MCQ ONLY) ---
        results = []
        subject_analysis = {}
        concept_analysis = {}

        total_correct = 0
        total_questions = len(questions)
        total_mcq = 0
        total_descriptive = 0
        mcq_correct = 0

        for ans in answers:
            qid = str(ans.get("questionId"))
            user_ans = ans.get("your_answer", "")
            q_details = question_map.get(qid)
            if not q_details: continue

            # Analysis Tags
            subj = (q_details.get("predicted_subject") or {}).get("label", "General")
            conc = (q_details.get("predicted_concept") or {}).get("label", "General")

            if subj not in subject_analysis: subject_analysis[subj] = {"total": 0, "correct": 0}
            if conc not in concept_analysis: concept_analysis[conc] = {"total": 0, "correct": 0}

            subject_analysis[subj]["total"] += 1
            concept_analysis[conc]["total"] += 1

            q_type = (q_details.get("question_type") or "MCQ").upper()
            opts = q_details.get("options") or {}
            if isinstance(opts, str):
                try:
                    opts = json.loads(opts)
                except Exception:
                    opts = {}

            is_objective = (
                q_type in ("MCQ", "MULTIPLE CHOICE", "TRUE_FALSE", "TRUE/FALSE")
                or (q_type == "FLASHCARD" and bool(opts))
            )

            if is_objective:
                total_mcq += 1
                correct_ans = q_details.get("answer", "")

                norm_user = normalize_answer(str(user_ans))
                norm_correct = normalize_answer(str(correct_ans))
                if str(user_ans).strip().lower() in ("", "not answered", "none", "null"):
                    norm_user = ""

                # Support matching either option key ("(A)") or option text when key->text lookup exists
                is_correct = False
                if norm_user and norm_correct:
                    if norm_user == norm_correct:
                        is_correct = True
                    elif isinstance(opts, dict) and str(correct_ans) in opts:
                        is_correct = (norm_user == normalize_answer(str(opts[str(correct_ans)])))
                    elif isinstance(opts, dict) and str(user_ans) in opts:
                        is_correct = (normalize_answer(str(opts[str(user_ans)])) == norm_correct)

                if is_correct:
                    total_correct += 1
                    mcq_correct += 1
                    subject_analysis[subj]["correct"] += 1
                    concept_analysis[conc]["correct"] += 1

                results.append(OrderedDict([
                    ("questionId", qid),
                    ("question", q_details.get("question", "")),
                    ("subject", subj),
                    ("concept", conc),
                    ("question_type", "MCQ"),
                    ("your_answer", user_ans),
                    ("correct_answer", correct_ans),
                    ("is_correct", is_correct),
                    ("status", "graded")
                ]))

            else:
                # --- DESCRIPTIVE: MARK AS PENDING ---
                total_descriptive += 1
                results.append(OrderedDict([
                    ("questionId", qid),
                    ("question", q_details.get("question", "")),
                    ("subject", subj),
                    ("concept", conc),
                    ("question_type", "DESCRIPTIVE"),
                    ("your_answer", user_ans),
                    ("correct_answer", "See AI Feedback"),
                    ("is_correct", None),  # Will be updated by thread
                    ("ai_score", 0),
                    ("ai_feedback", "Grading in progress..."),
                    ("status", "pending_grading")  # <--- Flag for frontend
                ]))

        # Calculate Preliminary Score (MCQ only)
        # Note: If there are descriptive questions, the score starts low and increases as the thread finishes
        initial_score = round((total_correct / total_questions * 100), 2) if total_questions > 0 else 0.0

        grading_status = "partial" if total_descriptive > 0 else "complete"

        # --- 3. STORE SUBMISSION ---
        is_stored, attemptId = store_submitted_test(
            userId=userId,
            testId=testId,
            testTitle=testTitle,
            timeSpent=timeSpent,
            totalTime=totalTime,
            submittedAt=submittedAt,
            detailed_results=results,
            score=initial_score,
            total_questions=total_questions,
            total_correct=total_correct,  # currently implies integer count
            total_mcq=total_mcq,
            total_descriptive=total_descriptive,
            mcq_correct=mcq_correct,
            subject_analysis=subject_analysis,
            concept_analysis=concept_analysis,
            grading_status=grading_status,
            ai_feedback={}  # Empty initially, populated by thread
        )

        if not is_stored:
            return jsonify({"error": "Failed to store submission"}), 500

        # --- 4. START BACKGROUND THREAD ---
        if total_descriptive > 0:
            thread = threading.Thread(
                target=background_grader,
                args=(attemptId, answers, question_map, userId, testTitle)  # <--- Added args
            )
            thread.start()

        # --- 5. RETURN IMMEDIATELY ---
        return jsonify({
            "message": "Submission received. Grading in background.",
            "attemptId": attemptId,
            "score": initial_score,
            "grading_status": grading_status,
            "results": results  # Contains 'pending_grading' statuses
        }), 201

    except Exception as e:
        print(f"[ERROR] /tests/submit: {e}")
        return jsonify({"error": str(e)}), 500







@app.route("/tests/submitted/user/<userId>", methods=["GET"])
@require_auth
def submitted_tests_history(userId):
    """
    API to fetch a list of all submitted test sessions for a given user.
    """
    if not userId:
        return jsonify({"error": "userId is required"}), 400

    auth_err = _require_same_user(userId)
    if auth_err:
        return auth_err

    submitted_tests = submitted_tests_by_userId(userId)

    if submitted_tests is None:
        return jsonify({"error": "An error occurred while fetching submitted tests"}), 500

    if not submitted_tests:
        return jsonify({"message": "No submitted tests found for this user"}), 200

    return jsonify(submitted_tests), 200


@app.route("/tests/submitted/<testId>", methods=["GET"])
@require_auth
def get_single_submitted_test(testId):
    """
    Fetch details of one submitted test by testId.
    """
    if not testId:
        return jsonify({"error": "testId is required"}), 400

    result = fetch_submitted_test_by_testId(testId)

    if not result:
        return jsonify({"message": "No submitted test found"}), 404

    owner = result[0].get("userId") if isinstance(result, list) else result.get("userId")
    auth_err = _require_same_user(owner)
    if auth_err:
        return auth_err

    return jsonify(result), 200


@app.route("/question-banks/<generatedQAId>", methods=["PUT"])
@require_auth
def edit_question_bank(generatedQAId):
    """
    Unified API to perform add, edit, or delete operations on questions,
    and update the question bank's Title and Description.

    Accepts both:
    1. {
          "title": "English Test",
          "description": "Updated chapter 1 test",
          "edits": [ { "operation": "edit", "data": {...}} ]
       }
    2. [ { "operation": "edit", "data": {...}} ]  ← Legacy (frontend-only edits)
    """

    # Step 1: Parse request JSON
    access_err, _ = _require_point_access(COLLECTION_MCQ, generatedQAId)
    if access_err:
        return access_err

    payload = request.get_json(silent=True) or {}

    # Handle both dict and list payloads
    if isinstance(payload, list):
        edits = payload
        new_title = None
        new_description = None
        is_public = None
    else:
        edits = payload.get("edits")
        new_title = payload.get("title")
        new_description = payload.get("description")
        is_public = payload.get("public")

    metadata_update_status = {
        "title_updated": False,
        "description_updated": False,
        "success": True
    }

    # --- Step 2: Update Metadata (Title / Description) ---
    try:
        if new_title is not None or new_description is not None:
            metadata_update_status = update_question_bank_metadata(
                generatedQAId=generatedQAId,
                title=new_title,
                description=new_description,
                is_public=is_public

            )

            # Handle metadata update failure
            if not metadata_update_status.get("success", True):
                return jsonify({
                    "error": f"Failed to update metadata for Question Bank ID: {generatedQAId}"
                }), 500
    except Exception as e:
        print(f"[ERROR] Metadata update failed: {str(e)}")
        metadata_update_status["success"] = False

    # --- Step 3: Process Question-Level Edits ---
    if edits and isinstance(edits, list):
        for edit in edits:
            try:
                operation = edit.get("operation")
                data = edit.get("data")

                if not operation or not data:
                    continue

                if operation == "add":
                    add_single_question(generatedQAId, data)

                elif operation == "edit":
                    questionId = data.get("questionId")
                    if questionId:
                        update_single_question(questionId, data)

                elif operation == "delete":
                    questionId = data.get("questionId")
                    if questionId:
                        delete_single_question(questionId)

                else:
                    print(f"[WARN] Unknown operation '{operation}' ignored.")

            except Exception as e:
                print(f"[ERROR] Failed to process edit operation: {str(e)}")
                continue

    # --- Step 4: Fetch Updated Data for Response ---
    try:
        updated_data = fetch_mcqs(generatedQAId=generatedQAId)
    except Exception as e:
        print(f"[ERROR] Failed to fetch updated question bank: {str(e)}")
        updated_data = None

    if not updated_data:
        return jsonify({
            "error": "Update processed, but the question bank was not found.",
            "generatedQAId_used": generatedQAId
        }), 404

        # ✅ --- Step 5: Compute answerFound flag ---
    mcqs = updated_data[0]["metadata"].get("mcqs", [])
    all_have_answers = True
    for q in mcqs:
        ans = q.get("answer")
        if not (ans and str(ans).strip()):
            all_have_answers = False
            break

    # ✅ --- Step 6: Update Qdrant MCQ bank with answerFound flag ---
    update_answer_flag_in_qdrant(generatedQAId, all_have_answers)

    updated_questions_count = len(mcqs)

    # ✅ --- Step 7: Return Success Response ---
    return jsonify({
        "message": "Question bank updated successfully",
        "title_updated": metadata_update_status.get("title_updated", False),
        "description_updated": metadata_update_status.get("description_updated", False),
        "updated_questions_count": updated_questions_count,
        "answerFound": all_have_answers
    }), 200





@app.route("/question-banks/manual", methods=["POST"])
@require_auth
def create_manual_question_bank():
    """
    API to create a new question bank manually.
    - Supports 'linkedSourceId' for connecting to source material.
    - Tags questions as 'Handwritten' for subject/concept.
    """
    data = request.get_json(silent=True) or request.form.to_dict()

    # 1. Extract Fields
    user_id = data.get("userId")
    user_name = data.get("userName", "Manual User")
    title = data.get("title")
    description = data.get("description")
    raw_mcqs = data.get("questions", [])
    linked_source_id = data.get("linkedSourceId")  # <--- GET LINKED ID

    if not all([user_id, title, description]) or not isinstance(raw_mcqs, list):
        return jsonify({"error": "userId, title, description, and a list of 'questions' are required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    if not raw_mcqs:
        return jsonify({"error": "Question bank must contain at least one question."}), 400

    indexed_mcqs = []

    # 2. Format Questions & Inject "Handwritten" Metadata
    for i, mcq in enumerate(raw_mcqs):
        if 'options' in mcq and isinstance(mcq['options'], dict):
            mcq['options'] = json.dumps(mcq['options'])

        mcq['documentIndex'] = i
        mcq['questionId'] = str(uuid.uuid4())



        # Tag the individual question with the source ID too (useful for granular filtering)
        if linked_source_id:
            mcq['linkedSourceId'] = linked_source_id
        # ------------------------

        indexed_mcqs.append(mcq)

    # 3. Store Metadata and Questions
    try:
        # We pass linked_source_id to the storage function
        generated_qa_id = store_mcqs_for_manual_creation(
            user_id,
            user_name,
            title,
            description,
            indexed_mcqs,
            linked_source_id=linked_source_id
        )
    except Exception as e:
        print(f"Error storing manual question bank: {e}")
        return jsonify({"error": "Failed to create and store question bank"}), 500

    return jsonify({
        "message": "Question bank created successfully",
        "generatedQAId": generated_qa_id,
        "userId": user_id,
        "userName": user_name,
        "linkedSourceId": linked_source_id,
        "questions_count": len(indexed_mcqs)
    }), 201






@app.route("/question-banks/<generatedQAId>", methods=["DELETE"])
@require_auth
def delete_question_bank(generatedQAId):
    """
    API to delete an entire question bank (metadata and all associated questions).
    """
    if not generatedQAId:
        return jsonify({"error": "generatedQAId is required"}), 400

    access_err, _ = _require_point_access(COLLECTION_MCQ, generatedQAId)
    if access_err:
        return access_err

    # Assume this function handles the deletion from both the main
    # and the questions collection using the generatedQAId.
    success = delete_mcq_bank(generatedQAId)

    if success:
        return jsonify({
            "message": f"Question bank '{generatedQAId}' and all associated questions deleted successfully."
        }), 200
    else:
        # Return 404 if the bank wasn't found to delete, or 500 on database error
        return jsonify({
            "error": f"Failed to delete question bank '{generatedQAId}'. It may not exist."
        }), 200


@app.route("/tests/submitted/<testId>", methods=["DELETE"])
@require_auth
def delete_submitted_test(testId):
    """
    API to delete a specific submitted test session result by its ID.
    """
    if not testId:
        return jsonify({"error": "testId is required"}), 400

    existing_attempts = fetch_submitted_test_by_testId(testId)
    if not existing_attempts:
        return jsonify({"error": f"Failed to delete submitted test result '{testId}'. It may not exist."}), 404
    owner = existing_attempts[0].get("userId") if isinstance(existing_attempts, list) else existing_attempts.get("userId")
    auth_err = _require_same_user(owner)
    if auth_err:
        return auth_err

    success = delete_submitted_test_by_id(testId)

    if success:
        return jsonify({
            "message": f"Submitted test result '{testId}' deleted successfully."
        }), 200
    else:
        return jsonify({
            "error": f"Failed to delete submitted test result '{testId}'. It may not exist."
        }), 404


@app.route("/paper-sets/<testId>", methods=["DELETE"])
@require_auth
def delete_test_session(testId):
    """
    API to delete a specific test session by its ID.
    """
    if not testId:
        return jsonify({"error": "testId is required"}), 400

    access_err, _ = _require_point_access(COLLECTION_TEST_SESSIONS, testId)
    if access_err:
        return access_err

    # Assume this function handles the deletion from test_sessions_collection
    success = delete_test_session_by_id(testId)

    if success:
        return jsonify({
            "message": f"Test '{testId}' deleted successfully."
        }), 200
    else:
        return jsonify({
            "message": f"Failed to delete '{testId}' "
        }), 200


@app.route("/test-attempts/<attemptId>", methods=["DELETE"])
@require_auth
def delete_submitted_test_attempt_api(attemptId):
    """
    API to delete a specific submitted test attempt by attemptId.
    """
    if not attemptId:
        return jsonify({"error": "attemptId is required"}), 400

    access_err, _ = _require_point_access(COLLECTION_SUBMITTED, attemptId)
    if access_err:
        return access_err

    success = delete_submitted_test_attempt(attemptId)
    if not success:
        return jsonify({"error": "Failed to delete attempt"}), 200

    return jsonify({
        "message": f"Attempt {attemptId} deleted successfully"
    }), 200


@app.route("/paper-sets/<testId>", methods=["PUT"])
@require_auth
def edit_paperset(testId):
    """
    Update specific fields of a test session.
    Allows partial updates for test metadata and individual questions.
    """
    payload = request.get_json(silent=True) or {}

    if not testId:
        return jsonify({"error": "testId is required"}), 400

    # 1️⃣ Fetch existing test session
    existing_record = fetch_test_by_testId(testId)
    if not existing_record:
        return jsonify({"error": f"Test session '{testId}' not found"}), 404

    auth_err = _require_same_user(existing_record.get("userId"))
    if auth_err:
        return auth_err

    updated_data = existing_record.copy()

    # Extract fields
    edits = payload.get("edits", [])
    new_title = payload.get("testTitle")
    new_total_time = payload.get("totalTime")

    # --- Step 2: Update Top-Level Fields ---
    if new_title is not None:
        updated_data["testTitle"] = new_title

    if new_total_time is not None:
        updated_data["totalTime"] = new_total_time

    # --- Step 3: Question Operations ---
    existing_questions = {q["questionId"]: q for q in updated_data.get("questions", [])}

    for edit in edits:
        operation = edit.get("operation")
        data = edit.get("data")

        if not operation or not data:
            continue

        # ---------- ADD ----------
        if operation == "add":
            qid = data.get("questionId")
            if not qid:
                continue

            # Set default fields for new question
            data.setdefault("documentIndex", len(existing_questions))
            data.setdefault("testIndex", len(existing_questions) + 1)
            data.setdefault("userId", updated_data.get("userId"))
            data.setdefault("generatedQAId", updated_data.get("generatedQAId"))
            data.setdefault("passage", "")
            data.setdefault("image", None)
            data.setdefault("noise", "")

            existing_questions[qid] = data

        # ---------- EDIT ----------
        elif operation == "edit":
            qid = data.get("questionId")
            if qid and qid in existing_questions:
                for key, value in data.items():
                    existing_questions[qid][key] = value

        # ---------- DELETE ----------
        elif operation == "delete":
            qid = data.get("questionId")
            if qid in existing_questions:
                del existing_questions[qid]

    # Sort after update
    updated_data["questions"] = sorted(
        list(existing_questions.values()),
        key=lambda q: q.get("documentIndex", 999999)
    )

    # --- Step 4: Save back ---
    success = update_test_session(testId, updated_data)

    if success:
        return jsonify({
            "message": "Test session updated successfully",
            "testId": testId,
            "updated_fields": list(payload.keys())
        }), 200
    else:
        return jsonify({"error": "Failed to update test session"}), 500


@app.route("/tests/grade-analysis", methods=["POST"])
@require_auth
def grade_test_analysis():
    """
    API to provide AI-powered grading and analysis for submitted answers.
    Payload: { "answers": [ { "questionId": "...", "your_answer": "..." }, ... ] }
    """
    data = request.get_json(silent=True) or {}
    answers = data.get("answers")

    if not answers or not isinstance(answers, list):
        return jsonify({"error": "A list of answers with questionId is required"}), 400

    analysis_results = []

    for user_ans_obj in answers:
        question_id = user_ans_obj.get("questionId")
        student_answer = user_ans_obj.get("your_answer", "")

        if not question_id:
            continue

        # 1. Fetch context (Knowledge Base, Question, Passage) from Vector DB
        # This function retrieves 'question', 'passage', and 'knowledge_base'
        context = fetch_question_context(question_id)

        if not context:
            analysis_results.append({
                "questionId": question_id,
                "status": "error",
                "message": "Question context not found in database"
            })
            continue

        # 2. Combine Passage and Knowledge Base for the AI
        combined_kb = f"Passage: {context['passage']}\n\nSource Info: {context['knowledge_base']}"
        question_text = context['question']

        # 3. Call the Gradio Grading API
        try:
            # get_grading_report sends data to the 'heerjtdev/answer_validator' API
            report = get_grading_report(
                kb_text=combined_kb,
                question_text=question_text,
                answer_text=student_answer
            )

            # --- DEBUG PRINT: View the raw Gradio response in your console ---
            print(f"\n[DEBUG] Question ID: {question_id}")
            print(f"[DEBUG] Raw report from get_grading_report: {report}")

            analysis_results.append({
                "questionId": question_id,
                "question": question_text,
                "student_answer": student_answer,
                "analysis": report
            })
        except Exception as e:
            print(f"[ERROR] Grading service failed for {question_id}: {e}")
            analysis_results.append({
                "questionId": question_id,
                "status": "error",
                "message": f"Grading service failed: {str(e)}"
            })

    return jsonify({
        "status": "success",
        "results": analysis_results
    }), 200




@app.route("/tests/grade-descriptive/<attemptId>", methods=["POST"])
@require_auth
def grade_descriptive_questions(attemptId):
    """
    Grade all pending descriptive questions for a specific test attempt.
    Calculates partial credit based on suggested_mark and updates aggregate scores.
    """
    try:
        access_err, payload = _require_point_access(COLLECTION_SUBMITTED, attemptId)
        if access_err:
            return access_err

        # Fetch the submission
        results = client.retrieve(
            collection_name=COLLECTION_SUBMITTED,
            ids=[attemptId],
            with_payload=True,
            with_vectors=False
        )

        if not results:
            return jsonify({"error": "Submission not found"}), 404

        payload = _extract_payload(results[0])
        detailed_results = json.loads(payload.get("detailed_results", "[]"))

        # Map to store full AI feedback reports
        ai_feedback = {}
        total_descriptive_points = 0.0
        graded_count = 0

        # Process each descriptive question
        for result in detailed_results:
            if result.get("question_type") == "DESCRIPTIVE" and result.get("status") == "pending_grading":
                question_id = result.get("questionId")
                student_answer = result.get("your_answer", "")

                # Fetch context for grading
                context = fetch_question_context(question_id)
                if not context:
                    result["status"] = "grading_error"
                    result["error"] = "Context not found"
                    continue

                combined_kb = f"Passage: {context['passage']}\n\nSource Info: {context['knowledge_base']}"
                question_text = context['question']

                try:
                    # Call grading API
                    report = get_grading_report(
                        kb_text=combined_kb,
                        question_text=question_text,
                        answer_text=student_answer
                    )

                    # Extract score (0-10) and calculate partial credit (0.0-1.0)
                    # Support both 'total_score' and 'suggested_mark' keys found in your logs
                    ai_score = float(report.get("suggested_mark") or report.get("total_score") or 0)

                    # Store the FULL AI feedback report
                    ai_feedback[question_id] = report

                    # Update the result with partial credit info
                    partial_credit = ai_score / 10.0
                    result["ai_score"] = ai_score
                    result["partial_score"] = partial_credit
                    result["status"] = "graded"

                    # For UI icons: consider > 50% as 'correct'
                    result["is_correct"] = ai_score >= 5.0

                    total_descriptive_points += partial_credit
                    graded_count += 1

                except Exception as e:
                    print(f"[ERROR] Grading failed for {question_id}: {e}")
                    result["status"] = "grading_error"
                    result["error"] = str(e)

        # Recalculate aggregate totals
        total_questions = int(payload.get("total_questions", 0))
        mcq_correct = float(payload.get("mcq_correct", 0))

        # Sum of MCQ points and Partial Descriptive points
        total_correct = mcq_correct + total_descriptive_points
        final_score = round((total_correct / total_questions) * 100, 2) if total_questions > 0 else 0.0

        # Update the submission in Qdrant with floating point results
        updated_payload = payload.copy()
        updated_payload["detailed_results"] = json.dumps(detailed_results)
        updated_payload["total_correct"] = total_correct  # Now a float (e.g., 0.5)
        updated_payload["score"] = final_score
        updated_payload["grading_status"] = "complete"
        updated_payload["ai_feedback"] = json.dumps(ai_feedback)

        # Use set_payload to preserve existing vectors while updating data
        client.set_payload(
            collection_name=COLLECTION_SUBMITTED,
            payload=updated_payload,
            points=[attemptId]
        )

        return jsonify({
            "status": "success",
            "attemptId": attemptId,
            "final_score": final_score,
            "total_correct": total_correct,
            "grading_status": "complete",
            "ai_feedback": ai_feedback,
            "detailed_results": detailed_results
        })

    except Exception as e:
        print(f"[ERROR] grade_descriptive_questions: {e}")
        return jsonify({"error": str(e)}), 500




@app.route("/admin/subscriptions/assign", methods=["POST"])
@require_auth
def assign_subscription():
    if not is_admin(request.verified_uid):
        return jsonify({"error": "Forbidden", "message": "Admin privileges required."}), 403

    data = request.json or {}
    target_user_id = data.get("userId")
    qbank_id = data.get("generatedQAId")

    try:
        sub_id = add_subscription_record(target_user_id, qbank_id)
        return jsonify({"message": "Assigned successfully", "subscriptionId": sub_id}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500




@app.route("/user/subscriptions/questions", methods=["GET"])
@require_auth
def get_my_subscribed_content():
    user_id = request.args.get("userId")
    if not user_id:
        return jsonify({"error": "userId required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    questions = fetch_subscribed_questions(user_id)
    return jsonify({
        "count": len(questions),
        "questions": questions
    })





@app.route("/marketplace/download", methods=["POST"])
@require_auth
def download_curated_bank():
    data = request.json
    user_id = data.get("userId")
    qbank_id = data.get("generatedQAId")

    if not user_id or not qbank_id:
        return jsonify({"error": "Missing ID"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    try:
        # This adds the 'Subscription' record
        sub_id = add_subscription_record(user_id, qbank_id)
        return jsonify({"message": "Download successful", "id": sub_id}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/admin/question-banks/<generatedQAId>/publish", methods=["PUT"])
@require_auth
def publish_to_marketplace(generatedQAId):
    data = request.json or {}
    is_public = data.get("isPublic", True)

    if not is_admin(request.verified_uid):
        return jsonify({"error": "Unauthorized"}), 403

    success = toggle_bank_public_status(generatedQAId, is_public)

    if success:
        return jsonify({
            "message": "Published to marketplace" if is_public else "Unpublished",
            "isPublic": is_public
        }), 200
    else:
        return jsonify({"error": "Failed to update"}), 500


# API to view marketplace
@app.route("/marketplace", methods=["GET"])
def get_marketplace():
    banks = fetch_public_marketplace()
    return jsonify(banks), 200





@app.route("/user/update-username", methods=["POST"])
@require_auth
def api_update_username():
    data = request.json
    user_id = data.get("userId")
    new_username = data.get("userName")

    if not user_id or not new_username:
        return jsonify({"error": "Missing data"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    # Start the heavy Qdrant update in the BACKGROUND
    # This allows the API to return 200 OK immediately
    thread = threading.Thread(
        target=update_user_metadata_in_qdrant,
        args=(user_id, new_username)
    )
    thread.start()

    return jsonify({
        "message": "Update started in background",
        "status": "processing"
    }), 200






@app.route("/marketplace/community", methods=["GET"])
def get_community_marketplace():
    """API to view user-generated (non-admin) public banks."""
    try:
        # Calls the helper function from vector_db.py
        banks = fetch_community_marketplace(limit=20)
        return jsonify(banks), 200
    except Exception as e:
        print(f"Error fetching community marketplace: {e}")
        return jsonify({"error": str(e)}), 500






@app.route("/question-banks/init", methods=["POST"])
@require_auth
def init_question_bank():
    """
    Initializes a new question bank with default 'Untitled' metadata.
    Returns the generatedQAId immediately for the frontend editor.
    """
    data = request.get_json(silent=True) or request.form.to_dict()
    user_id = data.get("userId")

    if not user_id:
        return jsonify({"error": "userId is required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    # Use defaults as requested
    default_title = "Untitled"
    default_desc = "write a description"

    try:
        generated_qa_id = initialize_bank_record(
            userId=user_id,
            title=default_title,
            description=default_desc
        )

        if not generated_qa_id:
            return jsonify({"error": "Failed to initialize bank record"}), 500

    except Exception as e:
        print(f"Error initializing question bank: {e}")
        return jsonify({"error": "Internal server error"}), 500

    return jsonify({
        "message": "Question bank initialized successfully",
        "generatedQAId": generated_qa_id,
        "userId": user_id,
        "title": default_title,
        "description": default_desc,
        "questions_count": 0
    }), 201





@app.route("/grade-single-answer", methods=["POST"])
@require_auth
def grade_single_answer():
    """
    Stateless grading endpoint.
    Accepts question, answer, and context. Returns AI feedback immediately.
    Does NOT store data in Qdrant/Database.
    """
    try:
        data = request.get_json()

        # 1. Extract necessary fields from the frontend request
        question = data.get("question")
        student_answer = data.get("student_answer")
        context = data.get("context")
        max_marks = data.get("max_marks", 5)

        # 2. Basic Validation
        if not question or not student_answer:
            return jsonify({"error": "Missing 'question' or 'student_answer'"}), 400

        if not context:
            return jsonify({"error": "Missing 'context'. Grading requires reference material."}), 400

        # 3. Call the helper function (The one using Gradio Client)
        # This function handles the connection to the Hugging Face Space
        ai_result = grade_student_answer(
            question=question,
            student_answer=student_answer,
            context_text=context,
            max_marks=max_marks
        )

        # 4. Check for internal errors in the helper
        if ai_result.get("error"):
            return jsonify({"status": "error", "message": ai_result["error"]}), 500

        # 5. Return the result directly to the frontend
        # The frontend can now decide whether to show it, save it to local storage, etc.
        return jsonify({
            "status": "success",
            "question": question,
            "student_answer": student_answer,
            "ai_feedback": ai_result["grading_feedback"],
            "evidence_used": ai_result["evidence_used"],
            # If you need to parse the score out specifically:
            "raw_result": ai_result
        })

    except Exception as e:
        print(f"[ERROR] /grade-single-answer: {e}")
        return jsonify({"error": str(e)}), 500




@app.route("/sources/upload", methods=["POST"])
@require_auth
def upload_source_material_endpoint():
    """
    Uploads raw text to be used as reference material (RAG).
    Supports optional Class/Subject tags for Systematic Database.
    """
    print(f"\n[START] /sources/upload request received")

    # 1. Validate Inputs
    data = request.get_json(silent=True) or request.form

    user_id = data.get("userId")
    title = data.get("title")
    raw_text = data.get("text")

    # --- NEW: Hierarchy Identifiers ---
    class_name = data.get("class_name")  # e.g. "Class 10" (Optional)
    subject = data.get("subject")  # e.g. "Physics" (Optional)
    # Boolean to mark if this is a "System" upload (for the curated DB)
    is_system = data.get("is_system", False)

    if not user_id or not raw_text:
        return jsonify({"error": "userId and text are required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    if not title:
        title = "Untitled Source"

    try:
        # 2. Chunk the text
        print(f"[STEP] Chunking text for {title}...")
        chunk_size = 1000
        overlap = 100
        text_chunks_list = []

        start = 0
        page_counter = 1

        while start < len(raw_text):
            end = start + chunk_size
            chunk = raw_text[start:end]

            text_chunks_list.append({
                "text": chunk,
                "page": page_counter
            })

            start += (chunk_size - overlap)
            page_counter += 1

        if not text_chunks_list:
            return jsonify({"error": "Text provided was empty."}), 400

        # 3. Store in Qdrant with new Hierarchy args
        print(f"[STEP] Storing {len(text_chunks_list)} chunks in vector DB...")

        source_id = store_source_material(
            userId=user_id,
            title=title,
            text_chunks=text_chunks_list,
            class_name=class_name,
            subject=subject,
            is_system=is_system
        )

        if source_id:
            return jsonify({
                "message": "Source material uploaded successfully",
                "sourceId": source_id,
                "chunks_processed": len(text_chunks_list),
                "title": title,
                "category": "SYSTEM" if is_system else "USER"
            }), 201
        else:
            return jsonify({"error": "Failed to store source material"}), 500

    except Exception as e:
        print(f"[ERROR] upload_source_material_endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/library/hierarchy", methods=["GET"])
def get_library_structure():
    """
    Returns the JSON tree of Class -> Subject -> Chapters.
    Used to populate the Flutter dropdowns.
    """
    try:
        tree = get_system_hierarchy()
        return jsonify(tree), 200
    except Exception as e:
        print(f"[ERROR] get_library_structure: {e}")
        return jsonify({"error": str(e)}), 500





@app.route("/sources/list", methods=["GET"])
@require_auth
def list_user_sources():
    """Fetches the list of uploaded source PDFs for a user."""
    user_id = request.args.get("userId")
    if not user_id:
        return jsonify({"error": "userId is required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    sources = fetch_user_sources(user_id)
    return jsonify(sources), 200


@app.route("/sources/<sourceId>", methods=["DELETE"])
@require_auth
def delete_source_endpoint(sourceId):
    """Deletes a source file and its associated text chunks."""
    if not sourceId:
        return jsonify({"error": "sourceId is required"}), 400

    access_err, _ = _require_point_access(COLLECTION_SOURCES, sourceId)
    if access_err:
        return access_err

    success = delete_source_material(sourceId)
    if success:
        return jsonify({"message": "Source deleted successfully"}), 200
    else:
        return jsonify({"error": "Failed to delete source"}), 500


@app.route("/sources/<sourceId>/content", methods=["GET"])
@require_auth
def get_source_content(sourceId):
    """
    Fetches the full text content of a specific source file.
    """
    if not sourceId:
        return jsonify({"error": "sourceId is required"}), 400

    access_err, _ = _require_point_access(COLLECTION_SOURCES, sourceId, allow_system=True)
    if access_err:
        return access_err

    # 1. Fetch text from Vector DB
    full_text = fetch_full_source_text(sourceId)

    if full_text is None:
        # It might be None if ID is wrong or DB error,
        # but also check if the metadata exists to be sure it's a 404 vs empty file
        return jsonify({"error": "Source not found or failed to load"}), 404

    return jsonify({
        "sourceId": sourceId,
        "content": full_text
    }), 200



@app.route("/htr", methods=["POST"])
@require_auth
def handwritten_text_recognition():
    """
    Receives an image file, sends it to the LastStraw Space,
    and returns the extracted text without saving it to the DB.
    """
    # 1. Check if image part exists
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files['image']

    # 2. Check if filename is empty
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    temp_path = None
    try:
        # 3. Save file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(temp_path)

        # 4. Call the helper function
        extracted_text = extract_text_from_image(temp_path)

        if extracted_text is None:
             return jsonify({"error": "Failed to extract text from image"}), 500

        # 5. Return result
        return jsonify({
            "message": "Text extracted successfully",
            "text": extracted_text
        }), 200

    except Exception as e:
        print(f"[ERROR] /htr: {e}")
        return jsonify({"error": str(e)}), 500

    finally:
        # 6. Cleanup: Remove the temp file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)






#============================================================================
#FIREBASE NOTIFICATION SERVICE
#=============================================================================


@app.route("/user/fcm-token", methods=["POST"])
@require_auth
def update_fcm_token():
    """
    Saves the user's FCM device token to Qdrant (User collection or Metadata).
    Expected payload: { "userId": "...", "fcmToken": "..." }
    """
    data = request.json
    user_id = data.get("userId")
    token = data.get("fcmToken")

    if not user_id or not token:
        return jsonify({"error": "userId and fcmToken required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    # Store this in Qdrant.
    # Since you don't have a dedicated Users collection yet, we can update
    # user metadata in a utility function or create a simple lookup.
    # For now, let's create a helper function in vector_db.py.
    from vector_db import store_user_fcm_token
    success = store_user_fcm_token(user_id, token)

    if success:
        return jsonify({"message": "Token updated"}), 200
    else:
        return jsonify({"error": "Failed to update token"}), 500


@app.route("/marketplace/user/<userId>", methods=["GET"])
def get_public_banks_by_user(userId):
    """
    API to fetch all public question banks created by a specific user.
    """
    if not userId:
        return jsonify({"error": "userId is required"}), 400

    try:
        banks = fetch_user_public_banks(userId)

        if not banks:
            # Return empty list with 200 OK (no public banks found is a valid state)
            return jsonify([]), 200

        return jsonify(banks), 200

    except Exception as e:
        print(f"[ERROR] get_public_banks_by_user: {e}")
        return jsonify({"error": str(e)}), 500





@app.route("/search/marketplace", methods=["GET"])
def search_marketplace_api():
    """
    Endpoint for real-time semantic search.
    Usage: /search/marketplace?q=physics
    """
    query = request.args.get("q")

    # 1. Handle empty/short queries to save resources
    if not query or len(query.strip()) < 2:
        return jsonify([]), 200

    try:
        # 2. Perform search
        # This will use the FastEmbed model loaded in your backend
        results = search_marketplace_banks(query, limit=10)
        return jsonify(results), 200

    except Exception as e:
        print(f"[ERROR] Search API failed: {e}")
        return jsonify({"error": "Search failed"}), 500





from gradio_client import Client, handle_file



@app.route("/flashcards/init", methods=["POST"])
@require_auth
def init_flashcard_deck():
    data = request.get_json(silent=True) or request.form.to_dict()
    user_id = data.get("userId")
    title = data.get("title", "New Flashcard Deck")
    description = data.get("description", "No description provided")

    if not user_id:
        return jsonify({"error": "userId is required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    try:
        # Pass 'FLASHCARD' as the record_type
        generated_qa_id = initialize_bank_record(
            userId=user_id,
            title=title,
            description=description,
            record_type="FLASHCARD"
        )

        if not generated_qa_id:
            return jsonify({"error": "Failed to initialize deck"}), 500

    except Exception as e:
        print(f"Error initializing flashcard deck: {e}")
        return jsonify({"error": "Internal server error"}), 500

    return jsonify({
        "message": "Flashcard deck created successfully",
        "generatedQAId": generated_qa_id,
        "type": "FLASHCARD"
    }), 201






@app.route("/flashcards/list", methods=["GET"])
@require_auth
def get_user_flashcards():
    user_id = request.args.get("userId")

    if not user_id:
        return jsonify({"error": "userId is required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    try:
        # Call the helper function
        decks = fetch_user_flashcards(user_id)

        return jsonify({"decks": decks}), 200

    except Exception as e:
        # Log the error (optional)
        return jsonify({"error": "Failed to fetch flashcards", "details": str(e)}), 500


@app.route("/flashcards/upload-pdf", methods=["POST"])
@require_auth
def upload_flashcard_pdf():
    print(f"\n[START] /flashcards/upload-pdf request received")

    # 1. Validate inputs
    user_id = request.form.get("userId")
    user_name = request.form.get("userName", "User")
    title = request.form.get("title")
    description = request.form.get("description")
    pdf_file = request.files.get("pdf")

    if not pdf_file or not all([user_id, title, description]):
        return jsonify({"error": "Missing required fields"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    # 2. Setup job tracking
    pdf_bytes = pdf_file.read()
    pdf_name = secure_filename(pdf_file.filename)
    job_id = str(uuid.uuid4())
    _set_job_status(job_id, {"status": "processing", "userId": user_id})

    # 🚀 START FLASHCARD THREAD
    thread = threading.Thread(
        target=background_flashcard_pdf_task,
        args=(job_id, user_id, user_name, title, description, pdf_bytes, pdf_name)
    )
    thread.start()

    return jsonify({
        "status": "processing",
        "jobId": job_id,
        "message": "Flashcard extraction started."
    }), 202






def background_flashcard_pdf_task(job_id, user_id, user_name, title, description, pdf_bytes, pdf_name):
    temp_path = f"temp_{job_id}.pdf"
    try:
        # 1. Save temp file
        with open(temp_path, "wb") as f:
            f.write(pdf_bytes)

        # 2. Call Hugging Face API
        hf_client = Client("iammraat/flashcards")
        result = hf_client.predict(
            pdf_file=handle_file(temp_path),
            api_name="/run_pipeline"
        )

        print(f"[DEBUG] Raw result from HF: {result}")

        # --- Extract JSON from the file path provided by HF ---
        actual_cards = []
        if isinstance(result, (tuple, list)) and len(result) > 1:
            json_file_path = result[1]
            if os.path.exists(json_file_path):
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        actual_cards = data[0].get("metadata", {}).get("mcqs", [])
        elif isinstance(result, list):
            actual_cards = result

        # 3. Store the extracted cards USING THE BRIDGE FUNCTION
        if not actual_cards:
            print("[WARNING] No cards found in HF result.")
            stored_id, count = None, 0
        else:
            # THIS IS THE KEY CHANGE: Use the bridge function instead of store_mcqs directly
            stored_id, count = process_and_store_flashcards(
                user_id=user_id,
                user_name=user_name,
                title=title,
                description=description,
                raw_flashcards=actual_cards,
                pdf_name=pdf_name
            )

        # After the "if stored_id:" block, replace the status update with:
        if stored_id:
            _set_job_status(job_id, {
                "status": "completed",
                "generatedQAId": stored_id,
                "userId": user_id,
                "message": f"Successfully extracted {count} cards.",
                "totalCards": count
            })
            send_push_notification(
                user_id=user_id,
                title="Flashcards Ready! 🃏",
                body=f"Your deck '{pdf_name}' is ready. {count} flashcards generated.",
                data={
                    "type": "flashcard_complete",
                    "jobId": job_id,
                    "generatedQAId": stored_id
                }
            )
        else:
            _set_job_status(job_id, {
                "status": "failed",
                "userId": user_id,
                "error": "No cards could be extracted from the document."
            })
            send_push_notification(
                user_id=user_id,
                title="Flashcard Generation Failed ❌",
                body=f"We couldn't extract cards from '{pdf_name}'. Please try again.",
                data={"type": "flashcard_failed", "jobId": job_id}
            )

    except Exception as e:
        print(f"[THREAD ERROR] {str(e)}")
        import traceback
        traceback.print_exc()
        _set_job_status(job_id, {"status": "failed", "error": str(e)})
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route("/flashcards/status/<job_id>", methods=["GET"])
@require_auth
def get_flashcard_status(job_id):
    status = _get_job_status(job_id)
    if not status:
        return jsonify({"error": "Job not found"}), 404
    if status.get("userId"):
        auth_err = _require_same_user(status.get("userId"))
        if auth_err:
            return auth_err
    return jsonify(status), 200


@app.route("/user/subscriptions/remove", methods=["DELETE"])
@require_auth
def remove_subscription_api():
    """
    API to remove a subscription/downloaded bank from a user's library.
    Expects JSON: { "userId": "...", "generatedQAId": "..." }
    """
    data = request.get_json(silent=True) or {}
    user_id = data.get("userId")
    qbank_id = data.get("generatedQAId")

    if not user_id or not qbank_id:
        return jsonify({"error": "userId and generatedQAId are required"}), 400

    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err

    try:
        # We will define this function in vector_db.py next
        from vector_db import delete_subscription_record

        success = delete_subscription_record(user_id, qbank_id)

        if success:
            return jsonify({
                "message": "Subscription removed successfully",
                "userId": user_id,
                "generatedQAId": qbank_id
            }), 200
        else:
            return jsonify({
                "error": "Subscription not found or already removed."
            }), 404

    except Exception as e:
        print(f"[ERROR] remove_subscription_api: {e}")
        return jsonify({"error": str(e)}), 500







@app.route("/user/status/<user_id>", methods=["GET"])
@require_auth
def user_status_endpoint(user_id):
    auth_err = _require_same_user(user_id)
    if auth_err:
        return auth_err
    from vector_db import get_user_status
    status = get_user_status(user_id)
    return jsonify(status), 200





# ============================================================================
#SAVED QUESTIONS COLLECTIONS ENDPOINTS
# ============================================================================

@app.route("/user/saved-questions", methods=["POST"])
@require_auth
def api_save_question():
    """
    Bookmarks an atomic question mapping link element into a tracking subdirectory folder.
    """
    data = request.get_json() or {}
    user_id = data.get("userId")
    question_id = data.get("questionId")
    generated_qa_id = data.get("generatedQAId")
    collection_name = data.get("collectionName", "All Saved")

    if not all([user_id, question_id, generated_qa_id]):
        return jsonify({"error": "Missing required data properties (userId, questionId, generatedQAId)"}), 400

    if request.verified_uid.lower() != str(user_id).strip().lower():
        return jsonify({"error": "Forbidden", "message": "Cryptographic authentication collision."}), 403

    try:
        from vector_db import save_question_to_collection
        bookmark_id = save_question_to_collection(user_id, question_id, generated_qa_id, collection_name)
        return jsonify({
            "message": "Question bookmarked successfully.",
            "bookmarkId": bookmark_id,
            "collectionName": collection_name
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/user/saved-questions/collections", methods=["GET"])
@require_auth
def api_get_collection_folders():
    """
    Queries distinct folder path names configured across saved payloads.
    """
    user_id = request.args.get("userId")
    if not user_id:
        return jsonify({"error": "userId string variable required"}), 400

    if request.verified_uid.lower() != str(user_id).strip().lower():
        return jsonify({"error": "Forbidden", "message": "Identity visibility lock active."}), 403

    from vector_db import fetch_user_collection_names
    folders = fetch_user_collection_names(user_id)
    return jsonify({"collections": folders}), 200


@app.route("/user/saved-questions/list", methods=["GET"])
@require_auth
def api_get_saved_questions():
    """
    Fetches hydrated structural object profiles for all questions bookmarked under a targeted folder.
    """
    user_id = request.args.get("userId")
    collection_name = request.args.get("collectionName", "All Saved")

    if not user_id:
        return jsonify({"error": "userId tracking key required"}), 400

    if request.verified_uid.lower() != str(user_id).strip().lower():
        return jsonify({"error": "Forbidden", "message": "Scope boundary intercept verification failed."}), 403

    from vector_db import fetch_saved_questions_by_collection
    saved_items = fetch_saved_questions_by_collection(user_id, collection_name)
    return jsonify(saved_items), 200


@app.route("/user/saved-questions/<question_id>", methods=["DELETE"])
@require_auth
def api_remove_bookmark(question_id):
    """
    Deletes the saved reference lookup link from the targeted profile workspace catalog maps.
    """
    user_id = request.args.get("userId")
    if not user_id:
        return jsonify({"error": "userId query argument query string token required"}), 400

    if request.verified_uid.lower() != str(user_id).strip().lower():
        return jsonify({"error": "Forbidden", "message": "Security boundary parameters lock tracking check failed."}), 403

    from vector_db import remove_saved_question
    success = remove_saved_question(user_id, question_id)
    if success:
        return jsonify({"message": "Bookmark mapping trace dropped successfully."}), 200
    return jsonify({"error": "Failed to safely adjust cloud asset points."}), 500



@app.route("/health", methods=["GET"])
def health_check():
    """Report backend readiness, verify Qdrant, and ping/wake Hugging Face Spaces."""
    include_models = request.args.get("models", "true").strip().lower() not in ("0", "false", "no")
    strict = request.args.get("strict", "false").strip().lower() in ("1", "true", "yes")

    qdrant_status = check_qdrant_connection()
    models_status = check_huggingface_spaces() if include_models else None

    response_body = {
        "status": "ok",
        "qdrant": qdrant_status,
    }
    if models_status is not None:
        response_body["models"] = models_status

    if not qdrant_status.get("connected"):
        response_body["status"] = "error"
        return jsonify(response_body), 503

    if qdrant_status.get("missing_collections"):
        response_body["status"] = "degraded"
        return jsonify(response_body), 503

    if models_status is not None and not models_status.get("all_online"):
        response_body["status"] = "degraded"
        return jsonify(response_body), (503 if strict else 200)

    return jsonify(response_body), 200


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=10000, debug=True)
