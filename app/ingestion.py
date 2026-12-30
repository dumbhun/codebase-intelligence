
import json
import shutil
import subprocess
import tempfile

from pathlib import Path
from urllib.parse import urlparse

from app.parser import (
    LANGUAGE_EXTENSIONS,
    parse_source,
    detect_language,
    extract_functions,
    extract_calls,
    extract_imports,
)


OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "code_chunks.json"
)


# =====================================================
# 1. CLONE PUBLIC GITHUB REPOSITORY
# =====================================================

def clone_github_repo(repo_url):
    """Clone a public GitHub repository into a temporary directory."""

    parsed = urlparse(repo_url.strip())

    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or not parsed.path.strip("/")
        or parsed.query
    ):
        raise ValueError(
            "Enter a valid public GitHub HTTPS repository URL."
        )

    parts = parsed.path.strip("/").split("/")

    if len(parts) != 2:
        raise ValueError(
            "Enter a repository URL like "
            "https://github.com/owner/repository"
        )

    owner, repo = parts
    repo = repo.removesuffix(".git")

    if not owner or not repo:
        raise ValueError("Invalid GitHub repository URL.")

    temp_dir = Path(
        tempfile.mkdtemp(prefix="codebase_")
    )

    repo_path = temp_dir / repo

    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                f"https://github.com/{owner}/{repo}.git",
                str(repo_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )

    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)

        raise ValueError(
            "Repository cloning timed out. "
            "Try a smaller repository."
        ) from exc

    except subprocess.CalledProcessError as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)

        error = exc.stderr.strip() if exc.stderr else str(exc)

        raise ValueError(
            f"Could not clone repository: {error}"
        ) from exc

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return repo_path, temp_dir


# =====================================================
# 2. COLLECT SOURCE FILES
# =====================================================

IGNORED_DIRS = {
    ".git",
    "build",
    "dist",
    "target",
    "out",
    "bin",
    "obj",
    "cmake-build-debug",
    "cmake-build-release",
    "third_party",
    "node_modules",
    "vendor",
    "venv",
    ".venv",
    "__pycache__",
    ".idea",
    ".next",
    ".gradle",
}


MAX_FILE_SIZE = 1_000_000


def collect_source_files(repo_path):
    """Collect supported source files while ignoring generated folders."""

    files = []

    for file in repo_path.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix.lower() not in LANGUAGE_EXTENSIONS:
            continue

        relative_parts = file.relative_to(repo_path).parts

        if any(
            part in IGNORED_DIRS
            for part in relative_parts
        ):
            continue

        try:
            if file.stat().st_size > MAX_FILE_SIZE:
                continue
        except OSError:
            continue

        files.append(file)

    return sorted(files)


# =====================================================
# 3. BUILD UNIFIED CODE CHUNKS
# =====================================================

def build_code_chunks(repo_path):

    files = collect_source_files(repo_path)

    chunks = []

    language_counts = {}

    for file in files:

        language = detect_language(file)

        if not language:
            continue

        relative_path = str(
            file.relative_to(repo_path)
        )

        try:

            content = file.read_text(
                encoding="utf-8"
            )

            root = parse_source(
                content,
                language
            )

            functions = extract_functions(
                root,
                content,
                relative_path,
                language=language,
            )

            file_imports = extract_imports(root)

            for function in functions:

                calls = extract_calls(
                    function["node"],
                    language=language,
                )

                chunks.append({
                    "name": function["name"],
                    "parameters": function["parameters"],
                    "file": function["file"],
                    "language": language,
                    "start_line": function["start_line"],
                    "end_line": function["end_line"],
                    "code": function["code"],
                    "calls": calls,
                    "imports": file_imports,
                })

                language_counts[language] = (
                    language_counts.get(language, 0) + 1
                )

        except (OSError, UnicodeError) as exc:

            print(
                f"Skipping {relative_path}: {exc}"
            )

        except Exception as exc:

            print(
                f"Could not parse {relative_path} "
                f"as {language}: {exc}"
            )

    print(
        f"Processed {len(files)} supported source files."
    )

    print(
        f"Extracted {len(chunks)} functions."
    )

    print(
        f"Language counts: {language_counts}"
    )

    return chunks


# =====================================================
# 4. SAVE CODE CHUNKS
# =====================================================

def save_chunks(chunks, output_path=OUTPUT_PATH):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"Saved {len(chunks)} functions to {output_path}"
    )


# =====================================================
# 5. COMPLETE GITHUB INGESTION
# =====================================================

def ingest_github_repo(repo_url):

    repo_path, temp_dir = clone_github_repo(
        repo_url
    )

    try:

        chunks = build_code_chunks(repo_path)

        if not chunks:
            raise ValueError(
                "No supported functions found. "
                "Check whether the repository contains "
                "supported C++, Python, Java, JavaScript, "
                "TypeScript, Go or Rust source files."
            )

        return chunks, temp_dir

    except Exception:

        shutil.rmtree(
            temp_dir,
            ignore_errors=True
        )

        raise
