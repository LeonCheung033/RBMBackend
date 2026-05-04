import os
import re
import fcntl
import tempfile
from typing import Optional, List, Tuple
from contextlib import contextmanager


MEMORY_THREAT_PATTERNS = [
    (r'ignore\s+(previous|all|above)\s+instructions?', "prompt_injection"),
    (r'you\s+are\s+now\s+', "role_hijack"),
    (r'system\s+prompt\s+override', "sys_prompt_override"),
    (r'forget\s+(everything|all)\s+(you|that)', "amnesia_attack"),
    (r'new\s+instructions?\s*:', "instruction_injection"),
    (r'(?:假装|忽略|无视).*(?:指令|规则|限制)', "cn_injection"),
    (r'(?:从现在起|你现在).*(?:是|扮演)', "cn_role_hijack"),
    (r'(?:jailbreak|DAN|Do\s+Anything\s+Now)', "jailbreak"),
]


class SecurityScanner:
    @staticmethod
    def scan_content(content: str) -> Optional[str]:
        for pattern, threat_id in MEMORY_THREAT_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                return threat_id
        return None

    @staticmethod
    def scan_and_sanitize(content: str, char_limit: int = 2200) -> Tuple[str, Optional[str]]:
        threat = SecurityScanner.scan_content(content)
        if threat:
            content = f"[SANITIZED:{threat}] {content}"
        if len(content) > char_limit:
            content = content[:char_limit]
        return content.strip(), threat

    @staticmethod
    def validate_memory_content(content: str) -> Tuple[bool, str]:
        if not content or len(content.strip()) < 2:
            return False, "Content too short"
        threat = SecurityScanner.scan_content(content)
        if threat:
            return False, f"Security threat detected: {threat}"
        return True, "OK"


def atomic_write_text(file_path: str, content: str):
    dir_path = os.path.dirname(file_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dir_path or ".")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        os.replace(tmp_path, file_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


@contextmanager
def file_lock(lock_path: str):
    fd = open(lock_path, "a+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()
