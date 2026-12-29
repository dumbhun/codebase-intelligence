
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from app.parser import (
    parse_cpp,
    extract_functions,
    extract_calls
)


OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "code_chunks.json"


def clone_github_repo(repo_url):
    """Clone a public GitHub repository into a temporary directory."""

    parsed = urlparse(repo_url.strip())

    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or not parsed.path.strip("/")
    ):
        raise ValueError("Enter a valid public GitHub HTTPS URL.")

    parts = parsed.path.strip("/").split("/")
    if len(parts) < 2:
        raise ValueError("Invalid GitHub repository URL.")

    owner, repo = parts[:2]
    repo = repo.removesuffix(".git")

    if not owner or not repo:
        raise ValueError("Invalid GitHub repository URL.")

    temp_dir = Path(tempfile.mkdtemp(prefix="codebase_"))
    repo_path = temp_dir / repo

    try:
        subprocess.run(
            [
                "git", "clone",
                "--depth", "1",
                f"https://github.com/{owner}/{repo}.git",
                str(repo_path)
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180
        )
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return repo_path, temp_dir


def collect_source_files(repo_path):
    extensions = {".cpp", ".h", ".hpp", ".cc", ".cxx"}

    ignored_dirs = {
        ".git", "build", "cmake-build-debug",
        "cmake-build-release", "third_party",
        "node_modules", "venv", ".venv"
    }

    files = []

    for file in repo_path.rglob("*"):
        if not file.is_file() or file.suffix.lower() not in extensions:
            continue

        if any(part in ignored_dirs for part in file.relative_to(repo_path).parts):
            continue

        files.append(file)

    return sorted(files)


def build_code_chunks(repo_path):
    files = collect_source_files(repo_path)
    chunks = []

    for file in files:
        try:
            content = file.read_text(encoding="utf-8")
            root = parse_cpp(content)

            functions = extract_functions(
                root,
                content,
                str(file.relative_to(repo_path))
            )

            for function in functions:
                chunks.append({
                    "name": function["name"],
                    "parameters": function["parameters"],
                    "file": function["file"],
                    "start_line": function["start_line"],
                    "end_line": function["end_line"],
                    "code": function["code"],
                    "calls": extract_calls(function["node"])
                })

        except (OSError, UnicodeError) as exc:
            print(f"Skipping {file}: {exc}")

    return chunks


def save_chunks(chunks, output_path=OUTPUT_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)

    print(f"Saved {len(chunks)} functions to {output_path}")


def ingest_github_repo(repo_url):
    repo_path, temp_dir = clone_github_repo(repo_url)

    try:
        chunks = build_code_chunks(repo_path)
        if not chunks:
            raise ValueError("No supported C++ functions found.")

        return chunks, temp_dir

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
