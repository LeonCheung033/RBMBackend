import json
import re
import logging
import base64
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from config import config

logger = logging.getLogger(__name__)

DANGEROUS_PATTERNS = [
    (r'os\.system\s*\(', "os.system() blocked — use subprocess instead"),
    (r'subprocess\.call\s*\([^)]*shell\s*=\s*True', "subprocess with shell=True blocked"),
    (r'rm\s+-rf\s+/', "destructive rm -rf / blocked"),
    (r'shutil\.rmtree\s*\(\s*["\']/', "rmtree on absolute path blocked"),
    (r'__import__\s*\(\s*["\']ctypes', "ctypes import blocked"),
    (r'eval\s*\(\s*input\s*\(', "eval(input()) blocked"),
    (r'exec\s*\(\s*input\s*\(', "exec(input()) blocked"),
    (r'import\s+antigravity', "nice try"),
]


@dataclass
class SandboxResult:
    success: bool = False
    stdout: str = ""
    stderr: str = ""
    return_code: Optional[int] = None
    execution_time: Optional[float] = None
    files: Dict[str, str] = field(default_factory=dict)
    error: str = ""
    language: str = ""


class SandboxService:
    def __init__(self):
        self._endpoint = config.SANDBOX_ENDPOINT
        self._timeout = config.SANDBOX_TIMEOUT
        self._max_code_length = config.SANDBOX_MAX_CODE_LENGTH
        self._allowed_languages = config.SANDBOX_ALLOWED_LANGUAGES
        self._sdk_available = False
        self._http_available = False
        self._check_availability()

    def _check_availability(self):
        try:
            from sandbox_fusion import run_code, RunCodeRequest
            self._sdk_available = True
            from sandbox_fusion import set_endpoint
            set_endpoint(self._endpoint)
            logger.info(f"SandboxFusion SDK available, endpoint={self._endpoint}")
        except ImportError:
            self._sdk_available = False
            logger.info("SandboxFusion SDK not installed, will use HTTP fallback")

        try:
            import httpx
            self._http_available = True
        except ImportError:
            self._http_available = False

    @property
    def available(self) -> bool:
        return config.SANDBOX_ENABLED and (self._sdk_available or self._http_available)

    def validate_code(self, code: str, language: str) -> Optional[str]:
        if not code or not code.strip():
            return "Empty code"
        if len(code) > self._max_code_length:
            return f"Code exceeds maximum length ({self._max_code_length} chars)"
        if language not in self._allowed_languages:
            return f"Language '{language}' not allowed. Allowed: {', '.join(self._allowed_languages)}"
        for pattern, reason in DANGEROUS_PATTERNS:
            if re.search(pattern, code):
                return f"Code rejected: {reason}"
        return None

    async def run_code(
        self,
        code: str,
        language: str = "python",
        stdin: Optional[str] = None,
        files: Optional[Dict[str, str]] = None,
        fetch_files: Optional[List[str]] = None,
        timeout: Optional[int] = None,
    ) -> SandboxResult:
        validation_error = self.validate_code(code, language)
        if validation_error:
            return SandboxResult(success=False, error=validation_error, language=language)

        actual_timeout = timeout or self._timeout

        if self._sdk_available:
            return await self._run_via_sdk(code, language, stdin, files, fetch_files, actual_timeout)
        elif self._http_available:
            return await self._run_via_http(code, language, stdin, files, fetch_files, actual_timeout)
        else:
            return SandboxResult(
                success=False,
                error="SandboxFusion not available. Install with: pip install sandbox-fusion",
                language=language,
            )

    async def _run_via_sdk(
        self,
        code: str,
        language: str,
        stdin: Optional[str],
        files: Optional[Dict[str, str]],
        fetch_files: Optional[List[str]],
        timeout: int,
    ) -> SandboxResult:
        try:
            from sandbox_fusion import run_code_async, RunCodeRequest

            request = RunCodeRequest(
                code=code,
                language=language,
            )
            if stdin:
                request.stdin = stdin
            if files:
                request.files = files
            if fetch_files:
                request.fetch_files = fetch_files

            response = await run_code_async(
                request,
                max_attempts=2,
                client_timeout=timeout,
            )

            if response.status == "Success" and response.run_result:
                run = response.run_result
                result_files = {}
                if hasattr(response, 'files') and response.files:
                    result_files = response.files

                return SandboxResult(
                    success=run.status == "Finished" and run.return_code == 0,
                    stdout=run.stdout or "",
                    stderr=run.stderr or "",
                    return_code=run.return_code,
                    execution_time=run.execution_time,
                    files=result_files,
                    language=language,
                )
            else:
                error_msg = response.message or "Unknown error"
                return SandboxResult(
                    success=False,
                    error=error_msg,
                    stderr=error_msg,
                    language=language,
                )
        except Exception as e:
            logger.error(f"SandboxFusion SDK error: {e}")
            return SandboxResult(success=False, error=str(e), language=language)

    async def _run_via_http(
        self,
        code: str,
        language: str,
        stdin: Optional[str],
        files: Optional[Dict[str, str]],
        fetch_files: Optional[List[str]],
        timeout: int,
    ) -> SandboxResult:
        try:
            import httpx

            payload: Dict[str, Any] = {
                "code": code,
                "language": language,
            }
            if stdin:
                payload["stdin"] = stdin
            if files:
                payload["files"] = files
            if fetch_files:
                payload["fetch_files"] = fetch_files

            async with httpx.AsyncClient(timeout=timeout + 5) as client:
                resp = await client.post(
                    f"{self._endpoint}/run_code",
                    json=payload,
                )
                data = resp.json()

            if data.get("status") == "Success" and data.get("run_result"):
                run = data["run_result"]
                return SandboxResult(
                    success=run.get("status") == "Finished" and run.get("return_code") == 0,
                    stdout=run.get("stdout", ""),
                    stderr=run.get("stderr", ""),
                    return_code=run.get("return_code"),
                    execution_time=run.get("execution_time"),
                    files=data.get("files", {}),
                    language=language,
                )
            else:
                return SandboxResult(
                    success=False,
                    error=data.get("message", "Unknown error"),
                    language=language,
                )
        except Exception as e:
            logger.error(f"SandboxFusion HTTP error: {e}")
            return SandboxResult(success=False, error=str(e), language=language)

    async def run_jupyter(
        self,
        cells: List[str],
        kernel: str = "python3",
        cell_timeout: int = 0,
        total_timeout: int = 45,
        files: Optional[Dict[str, str]] = None,
        fetch_files: Optional[List[str]] = None,
    ) -> SandboxResult:
        if not self.available:
            return SandboxResult(success=False, error="Sandbox not available")

        for i, cell in enumerate(cells):
            validation_error = self.validate_code(cell, "python")
            if validation_error:
                return SandboxResult(
                    success=False,
                    error=f"Cell {i+1} rejected: {validation_error}",
                )

        if self._sdk_available:
            return await self._run_jupyter_via_sdk(cells, kernel, cell_timeout, total_timeout, files, fetch_files)
        elif self._http_available:
            return await self._run_jupyter_via_http(cells, kernel, cell_timeout, total_timeout, files, fetch_files)
        else:
            return SandboxResult(success=False, error="No sandbox backend available")

    async def _run_jupyter_via_sdk(
        self, cells, kernel, cell_timeout, total_timeout, files, fetch_files
    ) -> SandboxResult:
        try:
            from sandbox_fusion import run_jupyter_async, RunJupyterRequest

            request = RunJupyterRequest(
                cells=cells,
                kernel=kernel,
                cell_timeout=cell_timeout,
                total_timeout=total_timeout,
            )
            if files:
                request.files = files
            if fetch_files:
                request.fetch_files = fetch_files

            response = await run_jupyter_async(request, max_attempts=2, client_timeout=total_timeout + 10)

            all_stdout = []
            all_stderr = []
            if hasattr(response, 'run_result') and response.run_result:
                for cell_result in response.run_result:
                    if cell_result.stdout:
                        all_stdout.append(cell_result.stdout)
                    if cell_result.stderr:
                        all_stderr.append(cell_result.stderr)

            return SandboxResult(
                success=response.status == "Success",
                stdout="\n".join(all_stdout),
                stderr="\n".join(all_stderr),
                files=getattr(response, 'files', {}) or {},
                language="jupyter",
            )
        except Exception as e:
            return SandboxResult(success=False, error=str(e), language="jupyter")

    async def _run_jupyter_via_http(
        self, cells, kernel, cell_timeout, total_timeout, files, fetch_files
    ) -> SandboxResult:
        try:
            import httpx

            payload = {
                "cells": cells,
                "kernel": kernel,
                "cell_timeout": cell_timeout,
                "total_timeout": total_timeout,
            }
            if files:
                payload["files"] = files
            if fetch_files:
                payload["fetch_files"] = fetch_files

            async with httpx.AsyncClient(timeout=total_timeout + 10) as client:
                resp = await client.post(f"{self._endpoint}/run_jupyter", json=payload)
                data = resp.json()

            all_stdout = []
            all_stderr = []
            for cell_result in data.get("run_result", []):
                if cell_result.get("stdout"):
                    all_stdout.append(cell_result["stdout"])
                if cell_result.get("stderr"):
                    all_stderr.append(cell_result["stderr"])

            return SandboxResult(
                success=data.get("status") == "Success",
                stdout="\n".join(all_stdout),
                stderr="\n".join(all_stderr),
                files=data.get("files", {}),
                language="jupyter",
            )
        except Exception as e:
            return SandboxResult(success=False, error=str(e), language="jupyter")

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": config.SANDBOX_ENABLED,
            "endpoint": self._endpoint,
            "sdk_available": self._sdk_available,
            "http_available": self._http_available,
            "available": self.available,
            "allowed_languages": self._allowed_languages,
            "max_code_length": self._max_code_length,
            "timeout": self._timeout,
        }


sandbox_service = SandboxService()
