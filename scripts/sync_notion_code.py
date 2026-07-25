#!/usr/bin/env python3
"""Sync approved Notion code pages to GitHub as issue-backed draft PRs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


NOTION_VERSION = os.getenv("NOTION_VERSION", "2026-03-11")
MAX_CONTENT_BYTES = int(os.getenv("MAX_NOTION_CODE_BYTES", str(2 * 1024 * 1024)))
BLOCKED_PARTS = {"data", "models", "outputs", "samples", "weights", "checkpoints"}
BLOCKED_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".onnx", ".engine", ".safetensors",
    ".mp4", ".avi", ".mov", ".mkv", ".zip", ".tar", ".gz", ".7z",
    ".jpg", ".jpeg", ".png", ".gif",
}
PYTHON_LANGUAGES = {"python", "py", "python 3"}
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bntn_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        r"""(?ix)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password)
        \s*=\s*["']([^"'{}\s]{8,})["']"""
    ),
)
PLACEHOLDER_WORDS = {"example", "placeholder", "your-", "your_", "changeme", "dummy"}


class SyncError(RuntimeError):
    """Expected validation or integration failure."""


def env_required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SyncError(f"필수 환경변수가 없습니다: {name}")
    return value


def run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True, text=True, encoding="utf-8")


def rich_text_plain(items: Iterable[dict[str, Any]] | None) -> str:
    return "".join(item.get("plain_text", "") for item in (items or []))


def property_title(properties: dict[str, Any], name: str = "이름") -> str:
    return rich_text_plain(properties.get(name, {}).get("title")).strip()


def property_text(properties: dict[str, Any], name: str) -> str:
    return rich_text_plain(properties.get(name, {}).get("rich_text")).strip()


def property_select(properties: dict[str, Any], name: str) -> str:
    value = properties.get(name, {}).get("select")
    return (value or {}).get("name", "").strip()


def property_url(properties: dict[str, Any], name: str) -> str:
    return (properties.get(name, {}).get("url") or "").strip()


def property_people_names(properties: dict[str, Any], name: str = "사람") -> list[str]:
    names = []
    for person in properties.get(name, {}).get("people", []):
        display_name = str(person.get("name") or "").strip()
        if not display_name and person.get("id"):
            display_name = f"Notion 사용자 ({person['id'][:8]})"
        if display_name and display_name not in names:
            names.append(display_name)
    return names


class JsonApi:
    def __init__(self, base_url: str, token: str, headers: dict[str, str] | None = None):
        self.base_url = base_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "notion-code-sync/1.0",
            **(headers or {}),
        }

    def request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=self.headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise SyncError(f"{method} {path} 실패 ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise SyncError(f"{method} {path} 연결 실패: {exc.reason}") from exc


class NotionClient:
    def __init__(self, token: str):
        self.api = JsonApi(
            "https://api.notion.com/v1", token, {"Notion-Version": NOTION_VERSION}
        )

    def pending_pages(self, data_source_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            payload: dict[str, Any] = {
                "filter": {
                    "and": [
                        {"property": "상태", "status": {"equals": "완료"}},
                        {"property": "GitHub 전송", "select": {"equals": "전송 대기"}},
                    ]
                },
                "page_size": 100,
            }
            if cursor:
                payload["start_cursor"] = cursor
            response = self.api.request(
                "POST", f"/data_sources/{data_source_id}/query", payload
            )
            results.extend(response.get("results", []))
            if not response.get("has_more"):
                return results
            cursor = response.get("next_cursor")

    def block_children(self, block_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            query = "?page_size=100"
            if cursor:
                query += "&start_cursor=" + urllib.parse.quote(cursor)
            response = self.api.request("GET", f"/blocks/{block_id}/children{query}")
            for block in response.get("results", []):
                results.append(block)
                if block.get("has_children"):
                    results.extend(self.block_children(block["id"]))
            if not response.get("has_more"):
                return results
            cursor = response.get("next_cursor")

    def update_page(
        self,
        page_id: str,
        *,
        status: str | None = None,
        target_path: str | None = None,
        issue_url: str | None = None,
        pr_url: str | None = None,
        content_hash: str | None = None,
        summary: str | None = None,
        synced: bool = False,
    ) -> None:
        properties: dict[str, Any] = {}
        if status is not None:
            properties["GitHub 전송"] = {"select": {"name": status}}
        if target_path is not None:
            properties["대상 경로"] = {
                "rich_text": [{"text": {"content": target_path}}]
            }
        if issue_url is not None:
            properties["GitHub Issue"] = {"url": issue_url or None}
        if pr_url is not None:
            properties["GitHub PR"] = {"url": pr_url or None}
        if content_hash is not None:
            properties["동기화 해시"] = {
                "rich_text": [{"text": {"content": content_hash}}]
            }
        if summary is not None:
            properties["변경 요약"] = {
                "rich_text": [{"text": {"content": summary}}]
            }
        if synced:
            properties["동기화 일시"] = {
                "date": {"start": datetime.now(timezone.utc).isoformat()}
            }
        self.api.request("PATCH", f"/pages/{page_id}", {"properties": properties})


class GitHubClient:
    def __init__(self, token: str, repository: str):
        self.api = JsonApi("https://api.github.com", token)
        self.repository = repository
        self.owner = repository.split("/", 1)[0]

    def create_or_find_issue(
        self, page_id: str, title: str, body: str
    ) -> dict[str, Any]:
        marker = f"Notion-Page-ID: {page_id}"
        query = urllib.parse.urlencode(
            {"q": f'repo:{self.repository} type:issue in:body "{marker}"'}
        )
        search = self.api.request("GET", f"/search/issues?{query}")
        if search.get("items"):
            return search["items"][0]
        return self.api.request(
            "POST", f"/repos/{self.repository}/issues", {"title": title, "body": body}
        )

    def find_pull_by_head(self, branch: str) -> dict[str, Any] | None:
        query = urllib.parse.urlencode(
            {"state": "all", "head": f"{self.owner}:{branch}", "per_page": 20}
        )
        pulls = self.api.request("GET", f"/repos/{self.repository}/pulls?{query}")
        return pulls[0] if isinstance(pulls, list) and pulls else None

    def create_or_find_pull(
        self, branch: str, base: str, title: str, body: str
    ) -> dict[str, Any]:
        existing = self.find_pull_by_head(branch)
        if existing:
            return existing
        return self.api.request(
            "POST",
            f"/repos/{self.repository}/pulls",
            {
                "title": title,
                "head": branch,
                "base": base,
                "body": body,
                "draft": True,
                "maintainer_can_modify": True,
            },
        )


def block_text(block: dict[str, Any]) -> str:
    block_type = block.get("type", "")
    return rich_text_plain(block.get(block_type, {}).get("rich_text")).strip()


def export_code(
    blocks: list[dict[str, Any]],
    output_format: str,
    title: str,
    page_url: str,
    authors: list[str] | None = None,
) -> str:
    author_text = ", ".join(authors or []) or "미지정"
    if output_format == "Python":
        code_parts = []
        for block in blocks:
            if block.get("type") != "code":
                continue
            data = block.get("code", {})
            if str(data.get("language", "")).lower() in PYTHON_LANGUAGES:
                code_parts.append(rich_text_plain(data.get("rich_text")).rstrip())
        if not code_parts:
            raise SyncError("Python 코드 블록이 없습니다.")
        header = (
            f'"""Notion에서 동기화한 코드: {title}\n'
            f"원작성자: {author_text}\n"
            f"Source: {page_url}\n"
            '"""\n\n'
        )
        return header + "\n\n".join(code_parts).rstrip() + "\n"

    if output_format != "Jupyter Notebook":
        raise SyncError(f"지원하지 않는 출력 형식입니다: {output_format!r}")

    cells: list[dict[str, Any]] = [{
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            f"# {title}\n",
            f"\n원작성자: {author_text}\n",
            f"\nSource: {page_url}\n",
        ],
    }]
    markdown_buffer: list[str] = []

    def flush_markdown() -> None:
        if markdown_buffer:
            text = "\n\n".join(part for part in markdown_buffer if part).strip()
            if text:
                cells.append({
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [text + "\n"],
                })
            markdown_buffer.clear()

    markdown_types = {
        "paragraph", "heading_1", "heading_2", "heading_3",
        "bulleted_list_item", "numbered_list_item", "quote", "callout",
    }
    for block in blocks:
        block_type = block.get("type", "")
        if block_type == "code":
            flush_markdown()
            source = rich_text_plain(block.get("code", {}).get("rich_text")).rstrip()
            if source:
                cells.append({
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": [source + "\n"],
                })
        elif block_type in markdown_types:
            text = block_text(block)
            if not text:
                continue
            prefix = {
                "heading_1": "# ", "heading_2": "## ", "heading_3": "### ",
                "bulleted_list_item": "- ", "numbered_list_item": "1. ",
                "quote": "> ",
            }.get(block_type, "")
            markdown_buffer.append(prefix + text)
        # file/image/video blocks are intentionally ignored.
    flush_markdown()

    if not any(cell["cell_type"] == "code" for cell in cells):
        raise SyncError("내보낼 코드 블록이 없습니다.")
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3", "language": "python", "name": "python3"
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def slugify(title: str, page_id: str) -> str:
    for keyword, name in (
        ("처리속도", "speed-benchmark"),
        ("파이프라인", "pipeline"),
        ("최종", "final-pipeline"),
        ("분류", "classifier"),
        ("전처리", "preprocessing"),
        ("탐지", "detection"),
    ):
        if keyword in title:
            return name
    normalized = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", normalized).strip("-").lower()
    if slug:
        return slug[:56]
    return f"notion-{page_id.replace('-', '')[:8]}"


def infer_category(title: str) -> str:
    lowered = title.lower().replace("-", "")
    if any(word in lowered for word in ("처리속도", "속도", "benchmark", "fps", "gpu")):
        return "benchmarks"
    if any(word in lowered for word in ("crop", "전처리", "preprocess")):
        return "preprocessing"
    if any(word in lowered for word in (
        "pipeline", "파이프라인", "통합", "추론", "tracking", "bytetrack", "최종"
    )):
        return "pipelines"
    if any(word in lowered for word in ("efficientnet", "vit", "분류", "classif")):
        return "classification"
    if any(word in lowered for word in (
        "yolo", "rfdetr", "탐지", "detect", "segmentation"
    )):
        return "detection"
    return "pipelines"


def infer_target_path(
    title: str, page_id: str, output_format: str, sequence: int
) -> str:
    category = infer_category(title)
    slug = slugify(title, page_id)
    if output_format == "Jupyter Notebook":
        if category == "benchmarks":
            category = "pipelines"
        return f"notebooks/{category}/{sequence:02d}_{slug}.ipynb"
    if output_format == "Python":
        if category in {"classification", "detection"}:
            category = "pipelines"
        return f"src/{category}/{sequence:02d}_{slug}.py"
    raise SyncError(f"출력 형식이 비어 있거나 올바르지 않습니다: {output_format!r}")


def validate_target_path(target_path: str, output_format: str) -> PurePosixPath:
    path = PurePosixPath(target_path)
    if path.is_absolute() or ".." in path.parts:
        raise SyncError(f"저장소 밖으로 나가는 경로는 허용되지 않습니다: {target_path}")
    if not path.parts or path.parts[0] not in {"notebooks", "src"}:
        raise SyncError("대상 경로는 notebooks/ 또는 src/ 아래여야 합니다.")
    if {part.lower() for part in path.parts} & BLOCKED_PARTS:
        raise SyncError(f"데이터·가중치·산출물 경로는 허용되지 않습니다: {target_path}")
    if path.suffix.lower() in BLOCKED_SUFFIXES:
        raise SyncError(f"금지된 파일 형식입니다: {path.suffix}")
    if output_format == "Python" and (
        path.parts[0] != "src" or path.suffix.lower() != ".py"
    ):
        raise SyncError("Python 출력은 src/ 아래의 .py 파일이어야 합니다.")
    if output_format == "Jupyter Notebook" and (
        path.parts[0] != "notebooks" or path.suffix.lower() != ".ipynb"
    ):
        raise SyncError("Notebook 출력은 notebooks/ 아래의 .ipynb 파일이어야 합니다.")
    return path


def find_secret(content: str) -> str | None:
    for pattern in SECRET_PATTERNS:
        for match in pattern.finditer(content):
            value = (match.group(1) if match.lastindex else match.group(0)).lower()
            if any(word in value for word in PLACEHOLDER_WORDS):
                continue
            return match.group(0)[:80]
    return None


def validate_content(content: str, output_format: str, target_path: str) -> None:
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_CONTENT_BYTES:
        raise SyncError(
            f"생성 파일이 제한({MAX_CONTENT_BYTES} bytes)을 초과했습니다: {len(encoded)}"
        )
    secret = find_secret(content)
    if secret:
        raise SyncError(f"하드코딩된 비밀정보로 의심되는 값이 있습니다: {secret!r}")
    if output_format == "Python":
        try:
            compile(content, target_path, "exec")
        except SyntaxError as exc:
            raise SyncError(
                "Python 문법 검사에 실패했습니다. Colab의 !/% 명령은 Notebook으로 "
                f"전송하세요: {exc}"
            ) from exc
    else:
        notebook = json.loads(content)
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") == "code" and (
                cell.get("outputs") or cell.get("execution_count") is not None
            ):
                raise SyncError("Notebook 출력 또는 실행 번호가 제거되지 않았습니다.")


def automatic_summary(
    title: str,
    output_format: str,
    target_path: str,
    content: str,
    authors: list[str] | None = None,
) -> str:
    """Create a concise, deterministic summary without sending code to another service."""
    if output_format == "Jupyter Notebook":
        notebook = json.loads(content)
        code_text = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        format_label = "Jupyter Notebook"
    else:
        code_text = content
        format_label = "Python 스크립트"

    technologies = []
    technology_patterns = (
        ("RF-DETR", r"\brfdetr\b|rf-detr"),
        ("YOLO", r"\byolo(?:v?\d+)?\b|ultralytics"),
        ("ViT", r"\bvit\b|vision[_ ]transformer"),
        ("EfficientNet", r"\befficientnet\b"),
        ("ByteTrack", r"\bbytetrack\b"),
        ("OpenCV", r"\bcv2\b|\bopencv\b"),
        ("PyTorch", r"\btorch\b|\btorchvision\b"),
    )
    lowered = f"{title}\n{code_text}".lower()
    for label, pattern in technology_patterns:
        if re.search(pattern, lowered, re.IGNORECASE):
            technologies.append(label)

    symbols = []
    for match in re.finditer(
        r"(?m)^(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", code_text
    ):
        name = match.group(1)
        if name not in symbols:
            symbols.append(name)

    details = []
    if technologies:
        details.append("주요 구성: " + ", ".join(technologies[:5]))
    if symbols:
        details.append("핵심 함수·클래스: " + ", ".join(symbols[:5]))
    suffix = ". ".join(details)
    base = (
        f"Notion의 '{title}' 코드를 `{target_path}`에 "
        f"{format_label} 형식으로 반영합니다."
    )
    author_text = ", ".join(authors or []) or "미지정"
    return f"원작성자: {author_text}. {base} {suffix + '.' if suffix else ''}".strip()


def max_sequence(repo_root: Path) -> int:
    numbers = []
    for root in (repo_root / "notebooks", repo_root / "src"):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            match = re.match(r"(\d{2})_", path.name)
            if match:
                numbers.append(int(match.group(1)))
    return max(numbers, default=0)


def code_number_from_target(target_path: str, fallback: int) -> int:
    match = re.match(r"(\d{2})_", PurePosixPath(target_path).name)
    return int(match.group(1)) if match else fallback


def github_item_title(code_number: int, title: str) -> str:
    return f"[Code {code_number:02d}] {title} 코드 등록"


@dataclass
class SyncPage:
    page_id: str
    title: str
    page_url: str
    output_format: str
    target_path: str
    summary: str
    issue_url: str
    authors: list[str]

    @classmethod
    def from_notion(cls, page: dict[str, Any]) -> "SyncPage":
        properties = page.get("properties", {})
        title = property_title(properties)
        if not title:
            raise SyncError("Notion 페이지 제목이 없습니다.")
        return cls(
            page_id=page["id"],
            title=title,
            page_url=page.get("url", ""),
            output_format=property_select(properties, "출력 형식"),
            target_path=property_text(properties, "대상 경로"),
            summary=property_text(properties, "변경 요약"),
            issue_url=property_url(properties, "GitHub Issue"),
            authors=property_people_names(properties),
        )


def issue_number_from_url(url: str) -> int | None:
    match = re.search(r"/issues/(\d+)(?:$|[?#])", url)
    return int(match.group(1)) if match else None


def process_page(
    page: SyncPage,
    notion: NotionClient,
    github: GitHubClient,
    repo_root: Path,
    base_branch: str,
    sequence: int,
) -> None:
    target_path = page.target_path or infer_target_path(
        page.title, page.page_id, page.output_format, sequence
    )
    posix_path = validate_target_path(target_path, page.output_format)
    code_number = code_number_from_target(target_path, sequence)
    item_title = github_item_title(code_number, page.title)
    notion.update_page(page.page_id, status="처리 중", target_path=target_path)

    blocks = notion.block_children(page.page_id)
    content = export_code(
        blocks,
        page.output_format,
        page.title,
        page.page_url,
        page.authors,
    )
    validate_content(content, page.output_format, target_path)
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    branch = f"notion/{page.page_id.replace('-', '')[:8]}-{content_hash[:8]}"

    run(["git", "checkout", "-B", branch, base_branch], repo_root)
    local_path = (repo_root / Path(*posix_path.parts)).resolve()
    if repo_root.resolve() not in local_path.parents:
        raise SyncError(f"안전하지 않은 대상 경로입니다: {local_path}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(content, encoding="utf-8", newline="\n")
    run(["git", "add", "--", target_path], repo_root)
    try:
        staged = subprocess.run(
            ["git", "diff", "--cached", "--quiet"], cwd=repo_root, check=False
        )
        if staged.returncode == 0:
            raise SyncError("원격 저장소 파일과 내용이 같아 PR을 만들 변경 사항이 없습니다.")
        if staged.returncode != 1:
            raise SyncError("Git diff 검사에 실패했습니다.")

        summary = page.summary or automatic_summary(
            page.title,
            page.output_format,
            target_path,
            content,
            page.authors,
        )
        if not page.summary:
            notion.update_page(
                page.page_id,
                status="처리 중",
                summary=summary,
            )
        author_text = ", ".join(page.authors) or "미지정"
        issue_body = f"""## 변경 요청

{summary}

## 원작성자

- {author_text}

## Notion 원본

- {page.page_url}

## 대상 파일

- `{target_path}`

## 자동 점검

- [x] 코드 블록만 추출
- [x] 데이터·이미지·영상·모델 가중치 제외
- [x] API 키·토큰 하드코딩 검사
- [x] 경로 및 파일 형식 검사
- [x] Notebook 출력·실행 번호 제거 또는 Python 문법 검사

<!-- Notion-Page-ID: {page.page_id} -->
"""
        issue = github.create_or_find_issue(
            page.page_id, item_title, issue_body
        )
        issue_url = issue["html_url"]
        issue_number = issue_number_from_url(issue_url) or int(issue["number"])
        notion.update_page(page.page_id, status="처리 중", issue_url=issue_url)

        run(["git", "commit", "-m", f"sync: {page.title}"], repo_root)
        run(
            [
                "git", "push", "--force-with-lease", "origin",
                f"HEAD:refs/heads/{branch}",
            ],
            repo_root,
        )
        pr_body = f"""Closes #{issue_number}

## 변경 내용

{summary}

## 원작성자

- {author_text}

## 원본 및 대상

- Notion: {page.page_url}
- 파일: `{target_path}`

## 자동 점검

- [x] 코드 블록만 추출
- [x] 데이터·미디어·가중치 제외
- [x] 비밀정보 검사
- [x] 파일 형식 검사

<!-- Notion-Page-ID: {page.page_id} -->
"""
        pull = github.create_or_find_pull(
            branch, base_branch, item_title, pr_body
        )
        notion.update_page(
            page.page_id,
            status="PR 생성됨",
            target_path=target_path,
            issue_url=issue_url,
            pr_url=pull["html_url"],
            content_hash=content_hash,
            synced=True,
        )
        print(f"동기화 완료: {page.title} -> {pull['html_url']}")
    except Exception:
        # The workflow starts from a clean checkout. Restore only the generated target,
        # so local manual runs never need a destructive repository-wide reset.
        tracked = subprocess.run(
            ["git", "cat-file", "-e", f"{base_branch}:{target_path}"],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        if tracked:
            subprocess.run(
                [
                    "git", "restore", "--source", base_branch,
                    "--staged", "--worktree", "--", target_path,
                ],
                cwd=repo_root,
                check=False,
            )
        else:
            subprocess.run(
                ["git", "restore", "--staged", "--", target_path],
                cwd=repo_root,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            local_path.unlink(missing_ok=True)
        raise


def main() -> int:
    repo_root = Path(
        os.getenv("REPOSITORY_ROOT", Path(__file__).resolve().parents[1])
    ).resolve()
    notion = NotionClient(env_required("NOTION_TOKEN"))
    github = GitHubClient(
        env_required("GITHUB_TOKEN"), env_required("GITHUB_REPOSITORY")
    )
    data_source_id = env_required("NOTION_DATA_SOURCE_ID")
    base_branch = os.getenv("GITHUB_BASE_BRANCH", "main")

    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
    ).stdout.strip()
    if dirty:
        raise SyncError("작업 트리가 깨끗하지 않아 자동 동기화를 시작하지 않습니다.")

    pages = notion.pending_pages(data_source_id)
    if not pages:
        print("전송 대기 중인 Notion 코드가 없습니다.")
        return 0

    next_sequence = max_sequence(repo_root) + 1
    failures = 0
    for raw_page in pages:
        page_id = raw_page.get("id", "")
        try:
            page = SyncPage.from_notion(raw_page)
            process_page(
                page, notion, github, repo_root, base_branch, next_sequence
            )
            if not page.target_path:
                next_sequence += 1
        except Exception as exc:
            failures += 1
            print(f"::error title=Notion 코드 동기화 실패::{page_id}: {exc}")
            try:
                notion.update_page(page_id, status="오류")
            except Exception as update_exc:
                print(f"::error title=Notion 오류 상태 기록 실패::{update_exc}")
        finally:
            try:
                run(["git", "checkout", base_branch], repo_root)
            except Exception as checkout_exc:
                print(f"::error title=기준 브랜치 복귀 실패::{checkout_exc}")
                return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
