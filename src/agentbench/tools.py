"""Tools shared by every agent. Same tools, same behaviour, so only the harness differs."""

import ast
import operator
import re
from collections.abc import Callable
from pathlib import Path

from langchain_core.tools import BaseTool, tool

_SNIPPET_CHARS = 200


def _load_documents(corpus_dir: Path) -> dict[str, str]:
    docs = {p.stem: p.read_text("utf-8") for p in sorted(corpus_dir.glob("*.md"))}
    if not docs:
        raise FileNotFoundError(f"No reports in {corpus_dir}. Run `agentbench corpus` first.")
    return docs


def _title(text: str) -> str:
    return text.splitlines()[0].lstrip("# ").strip()


_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


_MAX_EXPONENT = 100  # stops expressions like 9**9**9 from hanging the run


def safe_eval(expression: str) -> float:
    """Evaluate plain arithmetic. Anything other than numbers and + - * / ** ( ) is rejected."""

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = walk(node.right)
            if abs(exponent) > _MAX_EXPONENT:
                raise ValueError(f"exponent larger than {_MAX_EXPONENT} is not allowed")
            return walk(node.left) ** exponent
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / ** ( ) are allowed")

    return walk(ast.parse(expression.replace(",", ""), mode="eval"))


def build_tools(corpus_dir: Path) -> list[BaseTool]:
    """Create the four research tools bound to one corpus directory."""
    docs = _load_documents(corpus_dir)

    @tool
    def list_documents() -> str:
        """List every available annual report with its document id."""
        return "\n".join(f"{doc_id}: {_title(text)}" for doc_id, text in docs.items())

    @tool
    def search_documents(query: str, max_results: int = 5) -> str:
        """Keyword search over all reports. Returns matching document ids with a short snippet.

        Args:
            query: Words to look for, for example a company name or "Chief Executive Officer".
            max_results: Maximum number of reports to return.
        """
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
        if not terms:
            return "Empty query."
        scored = []
        for doc_id, text in docs.items():
            lowered = text.lower()
            score = sum(lowered.count(t) for t in terms)
            if score:
                first = min(lowered.find(t) for t in terms if t in lowered)
                snippet = text[max(0, first - 60) : first + _SNIPPET_CHARS].replace("\n", " ")
                scored.append((score, doc_id, snippet))
        if not scored:
            return "No matches."
        scored.sort(key=lambda s: (-s[0], s[1]))
        return "\n".join(f"{d}: ...{s}..." for _, d, s in scored[: max(1, max_results)])

    @tool
    def read_document(doc_id: str) -> str:
        """Read one complete annual report.

        Args:
            doc_id: Document id as returned by list_documents, for example "aster-health".
        """
        key = doc_id.strip().removesuffix(".md")
        if key not in docs:
            return f"Unknown doc_id '{doc_id}'. Use list_documents to see valid ids."
        return docs[key]

    @tool
    def calculate(expression: str) -> str:
        """Evaluate an arithmetic expression, for example "(1234.5 - 1000) / 1000 * 100".

        Args:
            expression: Numbers with + - * / ** and parentheses only.
        """
        try:
            return str(round(safe_eval(expression), 6))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
            return f"Error: {exc}"

    return [list_documents, search_documents, read_document, calculate]
