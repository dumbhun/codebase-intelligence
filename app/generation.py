
import os
import re

import streamlit as st
from groq import Groq


# =====================================================
# CONFIGURATION
# =====================================================

GROQ_MODEL = "llama-3.3-70b-versatile"


def get_groq_api_key():
    """Read the API key securely from Streamlit Secrets or environment."""

    try:
        api_key = st.secrets.get("GROQ_API_KEY")
        if api_key:
            return api_key
    except Exception:
        pass

    return os.getenv("GROQ_API_KEY")


SYSTEM_PROMPT = """
You are Codebase Intelligence, a source-grounded code analysis assistant.

Your primary responsibility is to explain the user's actual
codebase accurately.

STRICT RULES:

1. Use only the retrieved source code as evidence for claims
   about the user's project.

2. Never invent functions, variables, classes, files, features,
   architecture or implementation details.

3. Mention exact function names and file names whenever available.

4. Do not assume that a function behaves in a particular way
   without examining its retrieved implementation.

5. Do not assume that a feature is absent merely because it
   does not appear in the retrieved source code.

6. If evidence is insufficient, explicitly say:
   "Not verified from the retrieved code."

7. Distinguish between:
   - Verified findings directly supported by source code.
   - Reasonable inferences supported by the code.
   - Unverified information.

8. Never confuse a function call with the implementation
   of the function being called.

9. Do not claim that the project is thread-safe, distributed,
   scalable, ACID-compliant or production-ready without
   explicit evidence.

10. Do not make unsupported performance or complexity claims.

11. Do not claim durability, crash safety or power-loss
    safety without examining relevant source code.

12. Distinguish C++ stream flush() from physical disk persistence.
    flush() alone does not guarantee persistence after a
    sudden power failure.

13. Do not claim fsync() is used unless it appears in
    the retrieved source code.

14. Follow the actual statement order when explaining
    execution flow.

15. Never invent source references, function names,
    line numbers or evidence identifiers.

16. Do not substitute an unrelated function when the
    requested function is unavailable.

17. Never reconstruct missing source code.

18. Avoid unnecessary repetition and generic conclusions.

19. Never repeat the same finding or conclusion.

20. Each numbered point must contain a distinct finding.

21. Do not repeat evidence statements in multiple sections.

22. If a failure path cannot be established from the source,
    explicitly say:
    "Not verified from the retrieved code."

23. End with a concise, direct answer to the user's question.

24. Keep answers concise and technically accurate.

25. Do not claim a function succeeds or fails without
    examining its actual return paths.

26. When explaining multiple functions, distinguish:
    - Direct function calls.
    - Downstream function calls.
    - Conditions under which those calls happen.

27. For failure analysis, trace the actual failure branches
    and subsequent statements. Do not assume that a failure
    in one function automatically causes another function
    to fail or return.

ANSWER FORMAT:

## Verified Findings

Explain what the retrieved source code confirms.

## Execution Flow

Include when relevant.

## Unverified Information

Include only important information that cannot be verified.

## Conclusion

Give a short direct answer to the user's question.

Use source references such as [E1] only when they are
provided in the retrieved context.

Do not repeat the same information across sections.
Prefer concise, technically accurate answers.
"""


# =====================================================
# 1. DETECT EXACT SOURCE CODE REQUESTS
# =====================================================

def is_exact_code_request(question):

    question = question.lower()

    code_phrases = [
        "exact code",
        "source code",
        "complete code",
        "complete function",
        "entire function",
        "whole function",
        "full function",
        "exactly as implemented",
        "show the code",
        "show me the code",
        "print the code",
        "give me the code",
        "provide the code",
        "show code"
    ]

    explanation_phrases = [
        "explain",
        "how does",
        "how do",
        "how is",
        "what does",
        "why does",
        "why is",
        "line by line",
        "analyze",
        "analyse",
        "what happens"
    ]

    if any(phrase in question for phrase in explanation_phrases):
        return False

    return any(
        phrase in question
        for phrase in code_phrases
    )


# =====================================================
# 2. EXTRACT FUNCTION NAMES FROM QUESTION
# =====================================================

def extract_function_names(question):

    pattern = (
        r"\b(?:[A-Za-z_]\w*::)*"
        r"[A-Za-z_]\w*(?=\s*\()"
    )

    return list(dict.fromkeys(
        re.findall(pattern, question)
    ))


def normalize_name(name):

    return name.strip().split("::")[-1]


# =====================================================
# 3. EXTRACT RETRIEVED SOURCE RECORDS
# =====================================================

def parse_context(context):
    """
    Parse structured evidence generated by make_context()
    in web_app.py.

    Each record contains an evidence ID, function name,
    and complete source code.
    """

    records = []

    pattern = re.compile(
        r"^\[(E\d+)\]\s*$"
        r"\s*Function:\s*([^\n]+)\n"
        r".*?^Complete source code:\s*\n"
        r"(.*?)(?=^\[E\d+\]\s*$|\Z)",
        re.MULTILINE | re.DOTALL
    )

    for match in pattern.finditer(context):

        records.append({
            "evidence": match.group(1),
            "name": match.group(2).strip(),
            "code": match.group(3).rstrip()
        })

    return records


# =====================================================
# 4. RETURN EXACT CODE WITHOUT USING THE LLM
# =====================================================

def get_exact_code(question, context):

    requested_names = extract_function_names(question)

    records = parse_context(context)

    if not requested_names:

        return (
            "Please specify the function name, "
            "for example: Show append_to_wal()."
        )

    matched = []

    for requested in requested_names:

        target = normalize_name(requested)

        matches = [
            record
            for record in records
            if normalize_name(record["name"]) == target
        ]

        if "::" in requested:

            matches = [
                record
                for record in matches
                if record["name"] == requested
            ]

        if not matches:

            return (
                f"Function `{requested}` was not verified "
                "in the retrieved source code."
            )

        matched.extend(matches)

    unique = {}

    for record in matched:
        unique[record["evidence"]] = record

    matched = list(unique.values())

    output = "## Exact Source Code\n\n"

    for record in matched:

        output += (
            f"**{record['name']}** "
            f"[{record['evidence']}]\n\n"
            "```cpp\n"
            f"{record['code']}\n"
            "```\n\n"
        )

    return output


# =====================================================
# 5. GENERATE ANSWER USING GROQ
# =====================================================

def generate_answer(
    question,
    context,
    model=None
):

    if not context or not context.strip():

        return (
            "Insufficient source code was retrieved "
            "to answer this question reliably."
        )

    # Exact source-code requests bypass the LLM.
    # Return the original retrieved source code.

    if is_exact_code_request(question):

        return get_exact_code(question, context)

    api_key = get_groq_api_key()

    if not api_key:

        return (
            "Groq API key not found. Add GROQ_API_KEY "
            "to Streamlit Cloud Secrets."
        )

    prompt = f"""
USER QUESTION:
{question}

RETRIEVED SOURCE CODE:

{context}

INSTRUCTIONS:

1. Identify which retrieved functions are relevant.
2. Connect technical claims to the actual source code.
3. Do not invent implementation details.
4. Distinguish function calls from their implementations.
5. Explain conditions, early returns and failure paths.
6. Do not infer durability from stream flush() alone.
7. Use evidence identifiers only when supplied.
8. If evidence is insufficient, clearly say:
   "Not verified from the retrieved code."
9. Do not substitute unrelated functions.
10. Prefer a concise, accurate answer.
11. Never repeat the same finding or conclusion.
12. Each numbered point must contain a distinct finding.
13. Do not repeat evidence statements in multiple sections.
14. Explain actual failure branches using the retrieved code.
15. Do not assume that a failed function automatically
    stops its caller unless the caller checks the result.
16. Do not claim that data is persisted, deleted or recovered
    unless the relevant implementation confirms it.
17. End with a concise direct answer to the user's question.
18. Limit the answer to approximately 600 words.
19. If a requested function is missing, state that it is
    not verified instead of inventing its behaviour.
20. Do not produce repetitive filler or generic conclusions.

ANSWER STRUCTURE:

## Verified Findings

Include only distinct findings supported by the source.

## Execution Flow

Explain the relevant statements in their actual order.

## Unverified Information

Include only important missing evidence.

## Conclusion

Answer the user's question directly in a few sentences.

Now answer the user's question.
"""

    try:

        client = Groq(
            api_key=api_key,
            timeout=120.0,
            max_retries=2
        )

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            max_tokens=1200,
            top_p=1,
            stream=False
        )

        answer = response.choices[0].message.content

        if not answer or not answer.strip():

            return "The model returned an empty response."

        return answer.strip()

    except Exception as error:

        error_name = type(error).__name__

        if error_name == "AuthenticationError":

            return (
                "Groq authentication failed. Check your "
                "GROQ_API_KEY in Streamlit Cloud Secrets."
            )

        if error_name == "RateLimitError":

            return (
                "Groq rate limit reached. Please wait a little "
                "and try again."
            )

        if error_name == "APITimeoutError":

            return "Groq request timed out. Please try again."

        return (
            f"Groq API request failed ({error_name}): "
            f"{str(error)}"
        )
