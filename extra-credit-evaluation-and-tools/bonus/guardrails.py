"""Import-safe code-level guardrails for the Part 2 multi-agent graph.

The installed Databricks SDK documents that agent serving endpoints currently
support only inference tables through AI Gateway. This fallback enforces PII
blocking and a per-user sliding-window rate limit before graph construction or
invocation. Importing this module performs no authentication or cloud work.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = ROOT / "ExtraCreditAssignment-1" / "agent" / "graph_multi.py"
RESULTS_DIR = ROOT / "ExtraCreditAssignment-1" / "bonus" / "results"

DEFAULT_PATTERNS = {
    "email": r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b",
    "cnic": r"\b\d{5}-\d{7}-\d\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
}
PII_MESSAGE = (
    "Request blocked because it contains personal information. "
    "Remove email or identity-number data and try again."
)
RATE_LIMIT_MESSAGE = "Request rate limit reached. Please wait before trying again."


@dataclass(frozen=True)
class GuardDecision:
    """One deterministic pre-execution policy decision."""

    allowed: bool
    reason: str | None
    message: str
    matched_policy: str | None = None


class SlidingWindowRateLimiter:
    """Thread-safe per-user request limiter with an injectable clock."""

    def __init__(
        self,
        max_requests: int = 2,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._calls: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, user_id: str) -> bool:
        """Consume one allowance for ``user_id`` when capacity remains."""

        normalized = user_id.strip()
        if not normalized:
            raise ValueError("user_id must not be blank")
        now = float(self._clock())
        cutoff = now - self.window_seconds
        with self._lock:
            recent = [stamp for stamp in self._calls.get(normalized, []) if stamp > cutoff]
            if len(recent) >= self.max_requests:
                self._calls[normalized] = recent
                return False
            recent.append(now)
            self._calls[normalized] = recent
            return True

    def reset(self) -> None:
        """Clear only this limiter's in-memory counters."""

        with self._lock:
            self._calls.clear()


def compile_pii_patterns(
    patterns: dict[str, str] | None = None,
) -> dict[str, re.Pattern[str]]:
    """Compile named PII expressions and reject empty policy names."""

    selected = patterns or DEFAULT_PATTERNS
    compiled: dict[str, re.Pattern[str]] = {}
    for name, expression in selected.items():
        normalized = name.strip()
        if not normalized:
            raise ValueError("PII policy names must not be blank")
        compiled[normalized] = re.compile(expression, flags=re.IGNORECASE)
    return compiled


def detect_pii(
    prompt: str,
    patterns: dict[str, re.Pattern[str]] | None = None,
) -> str | None:
    """Return the first matched PII policy name without returning matched data."""

    selected = patterns or compile_pii_patterns()
    return next((name for name, pattern in selected.items() if pattern.search(prompt)), None)


def guard(
    user_id: str,
    prompt: str,
    *,
    limiter: SlidingWindowRateLimiter,
    patterns: dict[str, re.Pattern[str]] | None = None,
) -> GuardDecision:
    """Evaluate PII first, then consume one per-user rate-limit allowance."""

    if not user_id.strip():
        raise ValueError("user_id must not be blank")
    if not prompt.strip():
        raise ValueError("prompt must not be blank")
    matched = detect_pii(prompt, patterns)
    if matched:
        return GuardDecision(
            allowed=False,
            reason="pii_blocked",
            message=PII_MESSAGE,
            matched_policy=matched,
        )
    if not limiter.allow(user_id):
        return GuardDecision(
            allowed=False,
            reason="rate_limited",
            message=RATE_LIMIT_MESSAGE,
            matched_policy="per_user_sliding_window",
        )
    return GuardDecision(allowed=True, reason=None, message="Request allowed.")


class GuardedMultiAgent:
    """Lazy graph entry point that cannot construct the graph for blocked input."""

    def __init__(
        self,
        graph_factory: Callable[[], Any],
        *,
        limiter: SlidingWindowRateLimiter | None = None,
        patterns: dict[str, re.Pattern[str]] | None = None,
        enabled: bool = True,
    ) -> None:
        self._graph_factory = graph_factory
        self._graph: Any | None = None
        self._limiter = limiter or SlidingWindowRateLimiter()
        self._patterns = patterns or compile_pii_patterns()
        self.enabled = enabled
        self.downstream_calls = 0

    def _get_graph(self) -> Any:
        if self._graph is None:
            self._graph = self._graph_factory()
        return self._graph

    def invoke(self, *, user_id: str, prompt: str) -> dict[str, Any]:
        """Return a safe rejection or invoke the graph exactly once."""

        decision = (
            guard(
                user_id,
                prompt,
                limiter=self._limiter,
                patterns=self._patterns,
            )
            if self.enabled
            else GuardDecision(True, None, "Guardrails disabled by configuration.")
        )
        if not decision.allowed:
            return {
                "guard": asdict(decision),
                "response": decision.message,
                "downstream_called": False,
            }

        from langchain_core.messages import HumanMessage

        self.downstream_calls += 1
        result = self._get_graph().invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": 40},
        )
        answer = str(result.get("final_answer") or "")
        return {
            "guard": asdict(decision),
            "response": answer,
            "downstream_called": True,
        }


def _load_graph_factory() -> Callable[[], Any]:
    spec = importlib.util.spec_from_file_location("part4_guarded_graph", GRAPH_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load multi-agent graph: {GRAPH_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.build_multi_graph


def run_demo(max_requests: int = 1) -> list[dict[str, Any]]:
    """Run one live allowed request plus PII and rate-limit short circuits."""

    enabled = os.getenv("EC_CODE_GUARDRAILS_ENABLED", "true").strip().lower()
    guarded = GuardedMultiAgent(
        _load_graph_factory(),
        limiter=SlidingWindowRateLimiter(max_requests=max_requests),
        enabled=enabled not in {"0", "false", "no"},
    )
    demonstrations = [
        (
            "allowed",
            "demo-user",
            "Calculate the percentage change from 100 to 125.",
        ),
        (
            "rate_limited",
            "demo-user",
            "Rank Meridian's FY2023 segments by revenue.",
        ),
        (
            "pii_blocked",
            "pii-user",
            "Please analyze the account for test.user@example.com.",
        ),
        (
            "cnic_blocked",
            "cnic-user",
            "Please look up synthetic identifier 00000-0000000-0.",
        ),
    ]
    output = []
    for label, user_id, prompt in demonstrations:
        result = guarded.invoke(user_id=user_id, prompt=prompt)
        result.update({"label": label, "user_id": user_id, "prompt": prompt})
        output.append(result)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--max-per-minute", type=int, default=1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.demo:
        print("No action selected. Use --demo.")
        return 0
    try:
        results = run_demo(max_requests=args.max_per_minute)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "guardrails_demo.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(results, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(f"Guardrail demonstration failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
