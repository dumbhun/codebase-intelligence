
from tree_sitter_language_pack import get_parser

parser = get_parser("cpp")


def parse_cpp(content):
    tree = parser.parse(bytes(content, "utf8"))
    return tree.root_node


def get_name(node):
    for child in node.children:
        if child.type == "identifier":
            return child.text.decode("utf8")

        if child.type in ("qualified_identifier", "operator_name"):
            return child.text.decode("utf8")

    return None


def get_parameters(node):
    for child in node.children:
        if child.type == "function_declarator":
            for subchild in child.children:
                if subchild.type == "parameter_list":
                    return subchild.text.decode("utf8")

    return "()"


def extract_functions(root, content, file_path):
    functions = []

    def walk(node):
        if node.type == "function_definition":
            name = None
            parameters = "()"

            for child in node.children:
                if child.type == "function_declarator":
                    name = get_name(child)
                    parameters = get_parameters(node)
                    break

            if name:
                functions.append({
                    "name": name,
                    "parameters": parameters,
                    "file": file_path,
                    "start_line": node.start_point.row + 1,
                    "end_line": node.end_point.row + 1,
                    "code": node.text.decode("utf8"),
                    "node": node
                })

        for child in node.children:
            walk(child)

    walk(root)
    return functions


def extract_calls(function_node):
    calls = []

    def walk(node):
        if node.type == "call_expression":
            function_part = node.child_by_field_name("function")

            if function_part:
                name = function_part.text.decode("utf8")
                calls.append(name)

        for child in node.children:
            walk(child)

    walk(function_node)
    return calls

