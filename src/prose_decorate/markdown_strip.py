"""Deterministic Markdown -> plain prose pre-process.

Elements with one obvious spoken form, or none (code, images, tables,
footnotes, links, emphasis markers), are translated to plain text or dropped.
Blockquotes, em-dashes and ellipses stay for the decoration stage.
"""
from __future__ import annotations

import re

_FENCED_CODE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
_INDENTED_CODE_BLOCK = re.compile(
    r"(?m)(?:^(?:    |\t).*\n?)+"
)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
# Bare URLs, which TTS would read out character by character. The match stops
# before trailing punctuation, so a sentence-final period is not swallowed.
_BARE_URL = re.compile(r"https?://[^\s<>()\[\]]+[^\s<>()\[\].,;:!?]")
_REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
# `[label]: url` definition rows on their own line; footnote definitions
# (`[^n]:`) are left to _FOOTNOTE_DEF.
_REFERENCE_LINK_DEF = re.compile(r"(?m)^\[[^\]^]+\]:\s+\S.*$")
_INLINE_CODE = re.compile(r"`[^`\n]+`")
# GFM table rows, alignment rows included.
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_ALIGN = re.compile(r"^\s*\|?[\s:-]+\|[\s:-|]+\|?\s*$")
_FOOTNOTE_DEF = re.compile(r"^\[\^[^\]]+\]:.*$", re.MULTILINE)
_FOOTNOTE_REF_INLINE = re.compile(r"\[\^[^\]]+\]")
# Substack's superscript footnote refs extract as a digit glued to the word or
# punctuation before it (`interview1 where`, `distress.2 It`). Single digits
# only, so years and model numbers (`iPhone15`) survive.
_FOOTNOTE_REF_SUPERSCRIPT = re.compile(
    r"(?<=[a-z.,!?\"')\]])(\d)(?=\s|[.,;:?!\"')\]]|$)"
)
_HEADING_LINE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_HORIZONTAL_RULE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", re.MULTILINE)


def strip_markdown(text: str) -> str:
    """Plain prose for chunking and decoration. Idempotent on plain text,
    apart from whitespace normalization."""
    # Placeholders are plain words, not [brackets], so strip_tags never treats
    # them as tags.

    # Before inline code, so triple-backtick content is not matched as inline.
    text = _FENCED_CODE.sub("(code block omitted)", text)
    # Images keep their alt text; an empty alt collapses with the blank lines.
    text = _IMAGE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _REFERENCE_LINK.sub(r"\1", text)
    text = _REFERENCE_LINK_DEF.sub("", text)
    # After the link rewrites, so a `[text](url)` pair has already lost its URL.
    text = _BARE_URL.sub("(a link)", text)
    # Lossy, but a spoken aside beats reading backticks and identifiers aloud.
    text = _INLINE_CODE.sub("(some code)", text)
    text = _strip_tables(text)
    text = _FOOTNOTE_DEF.sub("", text)
    text = _FOOTNOTE_REF_INLINE.sub("", text)
    text = _FOOTNOTE_REF_SUPERSCRIPT.sub("", text)
    # The `#` prefix already marks a heading, so its delivery is added here
    # rather than left to the LLM.
    def _heading_repl(m):
        text_part = m.group(2).strip()
        # So `# **Bold Heading**` does not keep its asterisks.
        text_part = _EMPHASIS_RE.sub("", text_part)
        return f"[firmly] {text_part} [back to narration] [very long pause]"
    text = _HEADING_LINE.sub(_heading_repl, text)
    # Emphasis is stripped here, not by the LLM: a passthrough chunk would
    # otherwise send `**` to Fish, which reads it aloud. The LLM still decides
    # on emphasis tags from the meaning.
    text = _EMPHASIS_RE.sub("", text)
    text = _HORIZONTAL_RULE.sub("", text)
    # At most one blank line between paragraphs.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_tables(text: str) -> str:
    """Replace each run of table lines (alignment row included) with one
    "(table omitted)" line."""
    lines = text.split("\n")
    out: list[str] = []
    in_table = False
    for line in lines:
        is_table = bool(_TABLE_LINE.match(line) or _TABLE_ALIGN.match(line))
        if is_table:
            if not in_table:
                out.append("(table omitted)")
                in_table = True
            continue
        in_table = False
        out.append(line)
    return "\n".join(out)


# The model still normalizes typography at temperature 0 (curly to straight
# quotes, dashes to hyphens), so the drift guard folds the input the same way.
_SMART_FOLD = {
    "\u2018": "'", "\u2019": "'",   # ‘ ’
    "\u201c": '"', "\u201d": '"',   # “ ”
    "\u2013": "-", "\u2014": "-",   # – —
    "\u2026": "...",                 # …
    "\u00a0": " ",                   # non-breaking space
}

# The system prompt tells the LLM to drop emphasis markers, so the drift guard
# strips them on both sides. Every `*` and `_` run goes, identifiers included:
# harmless for a comparison that looks only at words, and a narrower pattern
# misses asymmetric emphasis like `*Summary:*`.
_EMPHASIS_RE = re.compile(r"[*_]+")


def _fold_typography(text: str) -> str:
    for src, dst in _SMART_FOLD.items():
        text = text.replace(src, dst)
    return text


def normalize_whitespace(text: str) -> str:
    """Canonical prose for comparison: soft wraps joined, paragraph breaks
    kept. No case change, NFC or punctuation strip, so only changed words count.
    """
    text = _fold_typography(text)
    text = _EMPHASIS_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    # Collapse 3+ newlines first, so only paragraph breaks remain as \n\n.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Protect paragraph breaks with a placeholder while joining soft newlines.
    text = text.replace("\n\n", "\x00PARA\x00")
    text = re.sub(r"\s*\n\s*", " ", text)
    text = text.replace("\x00PARA\x00", "\n\n")
    # Re-collapse spaces the soft-newline pass doubled.
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


_TAG_RE = re.compile(r"\[[^\[\]\n]+\]")


def strip_tags(decorated: str) -> str:
    """Remove all `[bracket]` Fish s2-pro tags from decorated text."""
    return _TAG_RE.sub("", decorated)
