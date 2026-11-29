"""Render model Markdown with escaped source HTML and opt-in local math spans."""

import html
import re

from markdown_it import MarkdownIt

_MATH = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|\$(?!\s)([^\n$]+?)(?<!\s)\$(?!\d)",
    re.DOTALL,
)


def _math(state, silent):
    match = _MATH.match(state.src, state.pos, state.posMax)
    if not match:
        return False
    if not silent:
        token = state.push("pilot_math", "span", 0)
        token.content = next(part for part in match.groups() if part is not None)
        token.markup = "block" if match.group(1) or match.group(2) else "inline"
    state.pos = match.end()
    return True


def _render_math(tokens, index, options, env):
    token = tokens[index]
    return f'<span class="math {token.markup}">{html.escape(token.content)}</span>'


def render_answer(text):
    """Render only Markdown-produced elements; disable remote image loads."""
    markdown = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable(
        "table"
    )
    markdown.inline.ruler.before("escape", "pilot_math", _math)
    markdown.renderer.rules["pilot_math"] = _render_math
    markdown.renderer.rules["image"] = lambda tokens, i, opts, env: html.escape(
        tokens[i].content
    )
    return markdown.render(text)
