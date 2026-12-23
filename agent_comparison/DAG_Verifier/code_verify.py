# src/modules/verify.py
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, Any, Optional, List
from pathlib import Path

from types import SimpleNamespace as PipelineState


# Subprocess wrapper for local DAG verification.
# Generated scripts run in a separate process using the OGE SDK.
# On success, DAG output is retained in stdout.
# On failure, the wrapper emits a structured JSON error.
_WRAPPER = r"""
import sys
import json
import os
import builtins
import traceback
from pathlib import Path

scratch = Path.cwd().resolve()
base = Path(sys.argv[2]).resolve()
registry_file = Path(sys.argv[3]).resolve()
sdk_file = Path(sys.argv[4]).resolve()
read_roots = (scratch, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(),
              (base / ".deps").resolve())
read_files = {registry_file, sdk_file}

def resolved(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return None
    return Path(os.fsdecode(value)).resolve()

def readable(path):
    return path is not None and (path in read_files or any(path.is_relative_to(root) for root in read_roots))

def writable(path):
    return path is not None and path.is_relative_to(scratch)

def offline(event, args):
    if (event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "subprocess.Popen",
                  "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn", "os.kill",
                  "os.fork", "os.forkpty", "os.symlink", "os.link", "os.putenv", "os.unsetenv"}
            or event.startswith(("ctypes.", "winreg."))):
        raise PermissionError("System or network operation disabled during DAG verification: " + event)
    if event == "open":
        target, mode, flags = args
        if isinstance(target, int) and target in (0, 1, 2):
            return
        path = resolved(target)
        write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        writing = bool(flags & write_flags) if isinstance(flags, int) else bool(mode and any(c in mode for c in "wax+"))
        if not (writable(path) if writing else readable(path)):
            raise PermissionError("File access outside the DAG verification workspace: " + str(target))
    elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime",
                   "os.truncate", "shutil.rmtree", "os.chflags"}:
        dir_fd_index = {"os.remove": 1, "os.rmdir": 1, "os.mkdir": 2, "os.chmod": 2,
                        "os.utime": 3, "shutil.rmtree": 1}.get(event)
        if dir_fd_index is not None and len(args) > dir_fd_index and args[dir_fd_index] not in (None, -1):
            raise PermissionError("Directory-descriptor operation disabled during DAG verification.")
        if not writable(resolved(args[0])):
            raise PermissionError("File operation outside the DAG verification workspace: " + event)
    elif event in {"os.rename", "os.replace", "shutil.copyfile", "shutil.copymode", "shutil.copystat"}:
        if not writable(resolved(args[1])) or not readable(resolved(args[0])):
            raise PermissionError("File operation outside the DAG verification workspace: " + event)
        if event in {"os.rename", "os.replace"}:
            if any(fd not in (None, -1) for fd in args[2:]):
                raise PermissionError("Directory-descriptor move disabled during DAG verification.")
            if not writable(resolved(args[0])):
                raise PermissionError("File move outside the DAG verification workspace: " + event)
    elif event in {"os.listdir", "os.scandir", "os.chdir"}:
        path = resolved(args[0]) if args and args[0] is not None else scratch
        if not (writable(path) if event == "os.chdir" else readable(path)):
            raise PermissionError("Directory access outside the DAG verification workspace: " + event)

sys.addaudithook(offline)

def emit_err(payload):
    # Emit a JSON error record for the parent process.
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.write("\n")
    sys.stdout.flush()

try:
    code_path = sys.argv[1]
    with open(code_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Compile the script to identify syntax errors.
    compiled = compile(src, code_path, "exec")

    # The wheel and local registry are private to this verifier child.
    setup = True
    base = Path(sys.argv[2])
    registry_path = sys.argv[3]
    wheel = Path(sys.argv[4])
    sys.path.insert(0, str(wheel))
    import oge
    # OGE 2.1.3 uses a fixed registry path; redirect the loader in this subprocess.
    def load_paper_algorithms():
        with open(registry_path, "r", encoding="utf-8") as f:
            return json.load(f)
    oge.data.getAlgorithms = load_paper_algorithms
    oge.data.getAlgorithms()
    setup = False

    # Execute the script to construct and emit DAGs.
    # Preserve stdout as produced by the script.
    original_import = builtins.__import__
    sdk_modules = {"oge", "math", "time", "json", "datetime", "statistics",
                   "decimal", "fractions", "itertools", "collections", "functools", "typing"}

    def oge_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or name.split(".")[0] not in sdk_modules:
            raise ImportError("Module is unavailable in the OGE verification environment: " + name)
        return original_import(name, globals, locals, fromlist, level)

    script_builtins = dict(vars(builtins), __import__=oge_import)
    g = {"__name__": "__main__", "__builtins__": script_builtins}
    exec(compiled, g, g)

    # Successful wrapper exit; generated output is already in stdout.
    sys.exit(0)

except SyntaxError as e:
    emit_err({
        "ok": False,
        "stage": "syntax",
        "error": {
            "type": "SyntaxError",
            "message": e.msg,
            "lineno": e.lineno,
            "offset": e.offset,
            "text": (e.text or "").strip(),
            "traceback": traceback.format_exc(),
        }
    })
    sys.exit(10)

except Exception as e:
    emit_err({
        "ok": False,
        "stage": "setup" if globals().get("setup") else "runtime",
        "error": {
            "type": type(e).__name__,
            "message": str(e),
            "traceback": traceback.format_exc(),
        }
    })
    sys.exit(20)
"""


def _format_error_json(
    stage: str,
    exit_code: Optional[int],
    stderr: Optional[str] = None,
    wrapper_payload: Optional[Dict[str, Any]] = None,
    note: Optional[str] = None,
) -> str:
    """
    Return a JSON string for the verification failure report.
    """
    obj: Dict[str, Any] = {
        "ok": False,
        "stage": stage,
        "exit_code": exit_code,
        # "note": note,
        # "stderr": stderr,
        # "stdout": stdout,
    }
    # Prefer the complete structured wrapper error.
    if isinstance(wrapper_payload, dict):
        err = (wrapper_payload.get("error") or {}) if wrapper_payload.get("ok") is False else {}
        if err:
            obj["err_type"] = err.get("type")
            obj["err_message"] = err.get("message")
            obj["err_traceback"] = err.get("traceback")

    # Fall back to stderr when no structured error was emitted.
    if "err_traceback" not in obj and stderr:
        obj["stderr"] = stderr
    return json.dumps(obj, ensure_ascii=False, indent=2)


def _format_verify_json(
    ok: bool,
    stage: str,
    exit_code: Optional[int],
    stdout: Optional[str] = None,
    stderr: Optional[str] = None,
    wrapper_payload: Optional[Dict[str, Any]] = None,
    note: Optional[str] = None,
) -> str:
    if ok:
        # Parse all DAGs emitted in stdout into a list.
        dags: List[str] = []
        space_params_payload = None
        # Match each delimited DAG independently.
        # m = re.search(r"dag=<<(.+?)>>", stdout, flags=re.DOTALL)
        # if m:
        #     dag_payload = m.group(1)
        if stdout:
            dags = re.findall(r"dag=<<(.+?)>>", stdout, flags=re.DOTALL) or []

        m = re.search(r"spaceParams=<<(.+?)>>", stdout, flags=re.DOTALL)
        if m:
            space_params_payload = m.group(1)
        obj = {
            "ok": True,
            "stage": "ok",
            "exit_code": 0,
            # "oge_code": stdout or "",
            "dag_json": dags,
            "spaceparams_json": space_params_payload,
        }
        return json.dumps(obj, ensure_ascii=False, indent=2)

    # Use the shared structured error formatter.
    return _format_error_json(
        stage=stage,
        exit_code=exit_code,
        stderr=stderr,
        wrapper_payload=wrapper_payload,
        note=note,
    )


def run(pls: PipelineState, registry: str, timeout_s: int = 30, *, sdk=None) -> PipelineState:
    sdk = str(sdk or Path(__file__).resolve().parents[2] / 'oge-2.1.3-py3-none-any.whl')
    code = (pls.code or "").strip()
    pls.trace.setdefault("verify", {})
    if not code:
        pls.verify_ok = False
        pls.trace["verify"].update({
            "stage": "input",
            "exit_code": None,
            "stdout_len": 0,
            "stderr_len": 0,
        })
        pls.verify_report = _format_error_json(
            stage="input",
            exit_code=None,
            # stdout="",
            # stderr="",
            note="pls.code is empty",
        )
        return pls

    try:
        with tempfile.TemporaryDirectory() as td:
            code_path = os.path.join(td, "generated_code.py")
            wrapper_path = os.path.join(td, "verify_wrapper.py")

            with open(code_path, "w", encoding="utf-8") as f:
                f.write(code)

            with open(wrapper_path, "w", encoding="utf-8") as f:
                f.write(_WRAPPER)

            # Run the wrapper with the current Python interpreter.
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-X", "utf8", wrapper_path, code_path,
                 os.path.dirname(os.path.abspath(__file__)), registry, sdk],
                cwd=td,
                env={k:v for k,v in os.environ.items() if k.upper() in
                     {"SYSTEMROOT","WINDIR","TEMP","TMP","SYSTEMDRIVE","LANG","LC_ALL"}},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )

            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()

            pls.trace["verify"].update({
                "exit_code": proc.returncode,
                "stdout_len": len(stdout),
                "stderr_len": len(stderr),
            })

            # Store stdout as the successful verification report.
            if proc.returncode == 0:
                pls.verify_ok = True
                pls.verify_report = _format_verify_json(ok=True, stage="ok", exit_code=0, stdout=stdout) # stdout
                # Record success metadata and check whether expected output markers exist.
                pls.trace["verify"].update({
                    "stage": "ok",
                    "has_dag_line": "dag=<<" in stdout,
                    "has_spaceparams_line": "spaceParams=<<" in stdout,
                })
                return pls

            # Parse the structured error from the last stdout line.
            wrapper_payload = None
            if stdout:
                last_line = stdout.splitlines()[-1]
                try:
                    wrapper_payload = json.loads(last_line)
                except json.JSONDecodeError:
                    wrapper_payload = None

            stage = "unknown"
            if isinstance(wrapper_payload, dict) and wrapper_payload.get("ok") is False:
                stage = wrapper_payload.get("stage", "unknown")

            pls.verify_ok = False
            # Record failure metadata.
            pls.trace["verify"].update({
                "stage": stage,
            })
            pls.verify_report = _format_error_json(
                stage=stage,
                exit_code=proc.returncode,
                # stdout=stdout,
                stderr=stderr,
                wrapper_payload=wrapper_payload,
            )
            return pls

    except subprocess.TimeoutExpired:
        pls.verify_ok = False
        # Record timeout metadata.
        pls.trace["verify"].update({
            "stage": "timeout",
            "exit_code": None,
            "stdout_len": 0,
            "stderr_len": 0,
        })
        pls.verify_report = _format_error_json(
            stage="timeout",
            exit_code=None,
            # stdout="",
            # stderr="",
            note=f"code verify timeout after {timeout_s}s",
        )
        return pls

