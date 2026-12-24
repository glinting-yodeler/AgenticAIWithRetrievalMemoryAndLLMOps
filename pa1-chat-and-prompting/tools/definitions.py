"""
tools/definitions.py
Helper functions to convert Python tools to OpenAI schemas, and basic tool scaffolds.
"""
import ast
import inspect
import operator
from pathlib import Path
import re
from typing import get_origin, get_args, Optional

def _python_type_to_json_schema(annotation):
    """Converts Python type annotations to JSON Schema types."""
    if annotation is inspect._empty or annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list and args:
        return {"type": "array", "items": _python_type_to_json_schema(args[0])}
    if origin is dict:
        return {"type": "object"}

    return {"type": "string"}

def build_tool_from_function(func) -> dict:
    """
    Takes a Python function and builds an OpenAI tool definition.
    It reads the function's docstring for the description and parses type hints.
    """
    sig = inspect.signature(func)
    properties = {}
    required = []

    for name, param in sig.parameters.items():
        schema = _python_type_to_json_schema(param.annotation)
        properties[name] = schema
        if param.default is inspect._empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": (func.__doc__ or "").strip() or f"Call {func.__name__}",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }

# ---------------------------------------------------------
# Students: Implement your actual tools below
# ---------------------------------------------------------

def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression safely.
    Args:
        expression: The mathematical expression to evaluate (e.g. '17 + 25').
    """
    # TODO: Implement a safe eval or math parsing logic
    if not isinstance(expression, str) or not expression.strip():
        return "Error: invalid expression. Calculator requires a non-empty expression string."

    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        return "Error: invalid expression. Only numbers, spaces, parentheses, and +, -, *, / are supported."

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            return allowed_operators[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_operators:
            operand = evaluate(node.operand)
            return allowed_operators[type(node.op)](operand)
        raise ValueError("Only numbers and +, -, *, / operations are supported.")

    try:
        parsed = ast.parse(expression, mode="eval")
        result = evaluate(parsed)
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as exc:
        return f"Error: invalid expression. {exc}"

# Simple Knowledge Base for Document Lookup
KNOWLEDGE_BASE = {
    "Project Orion": "Project Orion is our Q4 initiative focused on migrating local databases to AWS.",
    "Data Center Code": "The emergency override code for the main data center is OMEGA-88-TANGO.",
    "Quarterly Earnings": "In Q2, the company saw a 14% increase in net profits, totaling $3.2 million."
}

def document_lookup(query: str, directory: Optional[str] = None) -> str:
    """
    Looks up information in the local knowledge base.
    Args:
        query: The search term or question to look up.
    """
    # TODO: Implement local dictionary or file lookup
    # Should first search folder provided
    # If no folder provided, search the KNOWLEDGE_BASE

    # Matching strategy: Keyword overlap
    def tokenize(text: str) -> set:
        return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))

    query_terms = tokenize(query)
    if not query_terms:
        return "not found"

    documents = {}

    if directory:
        folder = Path(directory)
        if folder.exists() and folder.is_dir():
            for path in folder.glob("*.txt"):
                try:
                    documents[path.name] = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    documents[path.name] = path.read_text()

    if not documents:
        documents = KNOWLEDGE_BASE

    best_name = None
    best_text = None
    best_score = 0

    for name, text in documents.items():
        searchable_text = f"{name} {text}"
        score = len(query_terms & tokenize(searchable_text))
        if score > best_score:
            best_name = name
            best_text = text
            best_score = score

    if best_score == 0:
        return "not found"

    return f"{best_name}: {best_text}"

# Expose definitions automatically
calculator_tool = build_tool_from_function(calculator)
lookup_tool = build_tool_from_function(document_lookup)

TOOLS_LIST = [calculator_tool, lookup_tool]
