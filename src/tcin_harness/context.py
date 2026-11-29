"""Bounded, deterministic views over messages and observations visible to the actor."""

from __future__ import annotations

import json
import re
from collections import Counter

MODES = ("window", "goal-window-memo")
DEFAULT_MODE = "goal-window-memo"
WINDOW = 12
MAX_CHARS = 8192
CUE = re.compile(
    r"\b(?:must|never|only|without|keep|at most|at least|do not|don['’]t|limit|budget)\b"
    r"|\b(?:нельзя|только|без|сохран\w*|запрещ\w*|обязательн\w*|не\s+\w+|бюджет\w*)\b"
    r"|\d",
    re.IGNORECASE,
)


def clip(text: str, limit: int) -> str:
    """Retain both ends of a long field within an exact character budget."""
    if len(text) <= limit:
        return text
    marker = " [...] "
    left = (limit - len(marker)) // 2
    return text[:left] + marker + text[-(limit - len(marker) - left) :]


def visible_text(content) -> str:
    """Read public text parts and replace any image, including its bytes, by a marker."""
    if isinstance(content, list):
        return " ".join(part.get("text", "[image]") for part in content)
    return str(content or "")


def utterance(message) -> str:
    """Read user-authored text, omitting separately encoded file and image attachments."""
    content = message.get("content")
    if isinstance(content, list):
        return next(
            (part["text"] for part in content if part.get("type") == "text"), ""
        )
    return str(content or "")


def visible_message(message) -> str:
    """Render public text and issued tool arguments in one observable event."""
    text = visible_text(message.get("content"))
    calls = [call.get("function", {}) for call in message.get("tool_calls", [])]
    if calls:
        text += " " + json.dumps(calls, ensure_ascii=False)
    return f"{message['role']}: {clip(text, 1400)}"


def earlier_memo(older) -> str:
    """Extract bounded verbatim snippets, keeping recent constraints and tool counts."""
    constraints = []
    ordinary = []
    events = Counter()
    for message in older:
        if message["role"] == "assistant":
            events.update(
                str(c["function"]["name"])[:64]
                for c in message.get("tool_calls", [])
                if c.get("function", {}).get("name")
            )
        if message["role"] != "user":
            continue
        text = " ".join(utterance(message).split())
        if not text:
            continue
        match = CUE.search(text)
        if match:
            # Keep the clause containing the match even when it follows a long preamble.
            start = max(text.rfind(mark, 0, match.start()) for mark in ".!?;")
            left = max(start + 1, match.start() - 45)
            excerpt = text[left : match.end() + 125].strip()
            constraints.append(excerpt)
        else:
            ordinary.append(clip(text, 100))
    snippets = list(dict.fromkeys(reversed(constraints)))[:3]
    if ordinary:
        snippets.append(ordinary[-1])
    lines = ["Earlier user: " + " | ".join(snippets)] if snippets else []
    if events:
        lines.append(
            "Earlier calls: " + ", ".join(f"{k} x{v}" for k, v in events.most_common(5))
        )
    return "\n".join(lines)


def observable_context(
    history: list, event: dict, *, mode: str = DEFAULT_MODE, char_limit: int = MAX_CHARS
) -> str:
    """Build an advisor-only text view without consulting simulator, labels or state."""
    if mode not in MODES:
        raise ValueError(f"Unknown advisor context mode: {mode}")
    if char_limit < 512:
        raise ValueError("The observable context needs at least 512 characters")
    public = [m for m in history if m.get("role") in ("user", "assistant", "tool")]
    recent = public[-WINDOW:]
    sections = []
    if mode == DEFAULT_MODE:
        memo = earlier_memo(public[:-WINDOW])
        if memo:
            sections.append(clip(memo, min(800, char_limit // 4)))
        users = [m for m in public if m["role"] == "user"]
        if users:
            sections.append(
                "Goal: " + clip(utterance(users[0]), min(1100, char_limit // 10))
            )
            if len(users) > 1:
                sections.append(
                    "Current task: "
                    + clip(utterance(users[-1]), min(1100, char_limit // 10))
                )
    current = {key: event.get(key) for key in ("tool", "arguments", "observation")}
    last = "Current result: " + clip(
        json.dumps(current, ensure_ascii=False), min(2200, char_limit // 4)
    )
    space = char_limit - sum(map(len, sections)) - len(last) - len(sections) - 1
    window = "\n".join(visible_message(m) for m in recent)
    if window:
        # Prefer the most recent dialogue when an entire historical window cannot fit.
        sections.append(
            window if len(window) <= space else "[...] " + window[-(space - 6) :]
        )
    sections.append(last)
    return "\n".join(sections)
