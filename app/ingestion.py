import json
from pathlib import Path

from app.parser import (
    parse_cpp,
    extract_functions,
    extract_calls
)


BASE_DIR = Path(__file__).resolve().parent.parent

REPO_PATH = BASE_DIR / "data" / "cpp-storage-engine"

OUTPUT_PATH = BASE_DIR / "data" / "code_chunks.json"


# ---------------------------------
# 1. REMOVE DUPLICATE FILES
# ---------------------------------

def remove_duplicate_files(files):

    files = [Path(file) for file in files]

    # Collect filenames present inside src/
    src_names = {
        file.name
        for file in files
        if "src" in file.relative_to(REPO_PATH).parts
    }

    filtered_files = []

    for file in files:

        relative = file.relative_to(REPO_PATH)

        # Remove root-level copies of files present in src/
        if len(relative.parts) == 1 and file.name in src_names:
            print("Skipping root duplicate:", relative)
            continue

        filtered_files.append(file)

    # Process src files first so they are preferred
    filtered_files.sort(
        key=lambda file: (
            "src" not in file.relative_to(REPO_PATH).parts,
            str(file)
        )
    )

    # Remove byte-identical files
    unique_files = {}

    for file in filtered_files:

        try:
            content = file.read_bytes()
        except OSError as e:
            print("Could not read:", file, e)
            continue

        if content in unique_files:
            print(
                "Skipping identical file:",
                file.relative_to(REPO_PATH)
            )
            continue

        unique_files[content] = file

    return list(unique_files.values())


# ---------------------------------
# 2. FIND SOURCE FILES
# ---------------------------------

def collect_source_files():

    files = []

    extensions = {
        ".cpp",
        ".h",
        ".hpp",
        ".cc",
        ".cxx"
    }

    ignored_dirs = {
        ".git",
        "build",
        "cmake-build-debug",
        "cmake-build-release",
        "third_party"
    }

    for file in REPO_PATH.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix.lower() not in extensions:
            continue

        relative = file.relative_to(REPO_PATH)

        if any(part in ignored_dirs for part in relative.parts):
            continue

        files.append(file)

    return remove_duplicate_files(sorted(files))


# ---------------------------------
# 3. EXTRACT CODE CHUNKS
# ---------------------------------

def build_code_chunks():

    files = collect_source_files()

    print("Total unique source files:", len(files))

    chunks = []

    for file in files:

        print("\nParsing:", file.relative_to(BASE_DIR))

        try:
            content = file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as e:
            print("Skipping unreadable file:", file, e)
            continue

        root = parse_cpp(content)

        functions = extract_functions(
            root,
            content,
            str(file.relative_to(BASE_DIR))
        )

        for function in functions:

            calls = extract_calls(function["node"])

            chunks.append({
                "name": function["name"],
                "parameters": function["parameters"],
                "file": function["file"],
                "start_line": function["start_line"],
                "end_line": function["end_line"],
                "code": function["code"],
                "calls": calls
            })

    return chunks


# ---------------------------------
# 4. SAVE CODE CHUNKS
# ---------------------------------

def save_chunks(chunks):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

        json.dump(
            chunks,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nCode chunks saved successfully!")

    print("Total functions extracted:", len(chunks))

    print("Saved to:", OUTPUT_PATH)


# ---------------------------------
# 5. MAIN EXECUTION
# ---------------------------------

def main():

    if not REPO_PATH.exists():
        print("Repository not found:", REPO_PATH)
        return

    print("Starting codebase ingestion...")

    chunks = build_code_chunks()

    save_chunks(chunks)


if __name__ == "__main__":
    main()