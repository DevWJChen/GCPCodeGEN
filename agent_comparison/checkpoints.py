"""Persist completed calls and verification results so a task can resume."""
import json
from pathlib import Path
import time


def retry_file_access(operation):
    """Retry temporary Windows file-sharing errors."""
    for attempt in range(6):
        try:
            return operation()
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.2 * (attempt + 1))


def read(path):
    return json.loads(retry_file_access(lambda: path.read_text(encoding="utf-8-sig")))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    serialized = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    retry_file_access(lambda: tmp.write_text(serialized, encoding="utf-8"))
    retry_file_access(lambda: tmp.replace(path))


def completed(path, operation):
    if path.is_file():
        print("Resume:", path.name, flush=True)
        return read(path)
    value = operation()
    save(path, value)
    return value


def model_call(path, operation):
    def call():
        start = time.monotonic()
        response = operation()
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        if not isinstance(answer, str) or not answer.strip() or choice.get("finish_reason") in ("length", "content_filter"):
            raise ValueError("Incomplete model response")
        return {"response": response, "seconds": round(time.monotonic() - start, 2)}
    return completed(path, call)
