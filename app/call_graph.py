import re
from collections import defaultdict, deque


def normalize_name(name):
    """Convert Class::function into function."""
    return str(name).split("::")[-1].strip()


def function_id(func):
    """
    Identify a function using its name, file and starting line.
    This avoids treating every same-named function as identical.
    """
    return (
        func.get("file", ""),
        func.get("start_line", 0),
        func.get("name", "")
    )


def build_call_graph(functions):
    """
    Build a graph connecting callers to callees.

    The metadata's calls field contains function names,
    so same-named functions may still be ambiguous.
    """

    graph = defaultdict(set)
    name_index = defaultdict(list)

    for func in functions:
        name = normalize_name(func.get("name", ""))

        if name:
            name_index[name].append(func)
            graph[function_id(func)]

    for func in functions:
        caller_id = function_id(func)

        calls = func.get("calls", [])

        for call in calls:
            if isinstance(call, dict):
                call = call.get("name", "")

            called_name = normalize_name(call)

            if not called_name:
                continue

            possible_callees = name_index.get(
                called_name, []
            )

            for callee in possible_callees:
                callee_id = function_id(callee)

                if callee_id != caller_id:
                    graph[caller_id].add(callee_id)

    return graph


def expand_results(results, functions, depth=1):

    if not results:
        return []

    graph = build_call_graph(functions)

    # Build reverse graph to include callers too.
    reverse_graph = defaultdict(set)

    for caller, callees in graph.items():
        for callee in callees:
            reverse_graph[callee].add(caller)

    selected_ids = {
        function_id(result)
        for result in results
    }

    visited = set(selected_ids)

    queue = deque(
        (item_id, 0)
        for item_id in selected_ids
    )

    while queue:
        current, level = queue.popleft()

        if level >= depth:
            continue

        neighbours = (
            graph.get(current, set())
            | reverse_graph.get(current, set())
        )

        for neighbour in neighbours:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(
                    (neighbour, level + 1)
                )

    expanded = [dict(result) for result in results]

    for func in functions:
        item_id = function_id(func)

        if item_id in visited and item_id not in selected_ids:

            related = dict(func)

            related["similarity"] = 0.0
            related["retrieval_type"] = "call_graph"

            expanded.append(related)
            selected_ids.add(item_id)

    return expanded