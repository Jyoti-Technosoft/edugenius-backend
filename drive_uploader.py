import os, io, json, base64, datetime


# -----------------------------------------------------------
# .ENV LOADER WITH DEBUG LOGGING
# -----------------------------------------------------------


def _get_env_path():
    """Resolve .env next to this module, falling back to the working directory."""
    module_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(module_env):
        return module_env
    return ".env"


def load_env():
    env_path = _get_env_path()
    if not os.path.exists(env_path):
        print("⚠️ .env file not found.")
        return

    with open(env_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                v = v[1:-1]
            if k:
                # Preserve environment variables injected by Render/hosting over local .env defaults.
                os.environ.setdefault(k, v)


load_env()

SCOPES = [os.environ.get("SCOPES")]
FOLDER_ID = os.environ.get("FOLDER_ID")


def decode_json_env_var(key):
    """Decode base64 JSON data from .env"""
    data = os.environ.get(key)
    if not data:
        return None

    try:
        decoded = base64.b64decode(data).decode()
        parsed = json.loads(decoded)

        return parsed
    except Exception as e:
        print(f"❌ Failed to decode/parse {key}: {str(e)}")
        return None


def save_token_to_env(creds):
    """Save refreshed token back to .env as base64"""
    try:
        token_json = creds.to_json()
        encoded = base64.b64encode(token_json.encode()).decode()

        lines = []
        if os.path.exists(".env"):
            with open(".env") as f:
                for line in f:
                    if not line.startswith("TOKEN="):
                        lines.append(line)

        lines.append(f"TOKEN={encoded}\n")

        with open(".env", "w") as f:
            f.writelines(lines)

    except Exception as e:
        print(f"❌ Failed to save token to .env: {str(e)}")

# -----------------------------------------------------------
# GOOGLE AUTH USING BASE64 JSON
# -----------------------------------------------------------
