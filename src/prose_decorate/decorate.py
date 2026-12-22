"""Single-chunk Claude decoration with safety guards.

A chunk that fails passes through unchanged, so the pipeline keeps producing
audio. The guards are in _validate.
"""
from __future__ import annotations

import difflib
import hashlib
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .markdown_strip import _fold_typography, strip_tags


# Case-folded, so capitalization changes at rewrapped sentence starts are not
# drift; apostrophes stay inside, so `don't` is one word.
_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def _word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(_fold_typography(text).casefold())


def _word_drift_summary(expected: list[str], actual: list[str]) -> str:
    delta = list(difflib.ndiff(expected, actual))
    removed = [d[2:] for d in delta if d.startswith("- ")]
    added = [d[2:] for d in delta if d.startswith("+ ")]
    n_exp, n_act = len(expected), len(actual)
    parts = [f"expected={n_exp} actual={n_act}"]
    if removed:
        parts.append(f"missing={removed[:5]!r}{'...' if len(removed) > 5 else ''}")
    if added:
        parts.append(f"added={added[:5]!r}{'...' if len(added) > 5 else ''}")
    return " ".join(parts)


# Tonal voice tags persist in S2-Pro until closed. The prompt limits openers to
# this closed set, so the validator can require a closer without flagging
# transient cues like `[briefly]`. Keep in sync with the "Tonal voice tags"
# section of _PROMPT_TEMPLATE.
_TONE_OPENERS = frozenset({
    "reading aloud",
    "thoughtfully",
    "softly",
    "firmly",
    "warmly",
    "drily",
    "reflectively",
    "matter-of-factly",
})

# Substring match, so phrasing variants still count as a close. Each phrase means
# "voice returns to default", so a descriptive tag like `[narrator pauses]` is
# not a closer. Entries must be lowercase: they are matched against a casefolded
# body.
_TONE_CLOSER_SUBSTRINGS = (
    "back to narration",
    "back to the narrator",
    "back to the narrator's voice",
    "narrator's voice",
    "narrator returns",
    "resuming narration",
    "default voice",
    "regular voice",
    "normal voice",
)

_TAG_EXTRACT_RE = re.compile(r"\[([^\[\]\n]+)\]")


def _classify_tag(tag_body: str) -> str:
    """Return 'opener', 'closer' or 'transient'. The caller strips and
    casefolds the tag's inner text."""
    if any(sub in tag_body for sub in _TONE_CLOSER_SUBSTRINGS):
        return "closer"
    if tag_body in _TONE_OPENERS:
        return "opener"
    return "transient"


def _check_tone_pairing(
    output_text: str,
    *,
    input_ends_in_blockquote: bool,
) -> tuple[bool, str]:
    """Walk tags in order; a new opener replaces the previous one (S2-Pro
    semantics). At chunk end any open tone must be closed, unless the input
    ends inside a blockquote: the next chunk continues the quote and closes it.
    """
    open_tone: str | None = None
    for m in _TAG_EXTRACT_RE.finditer(output_text):
        body = m.group(1).strip().casefold()
        if not body:
            # Fish s2-pro would render the brackets literally in audio.
            return False, "empty tag body in output"
        kind = _classify_tag(body)
        if kind == "opener":
            open_tone = body  # a new opener implicitly closes the old one
        elif kind == "closer":
            if open_tone is None:
                return False, f"stray tone-closer `[{body}]` with no opener"
            open_tone = None
        # transient: ignore
    if open_tone is not None and not input_ends_in_blockquote:
        return False, f"unclosed tone `[{open_tone}]` at end of chunk"
    return True, ""


# tts-tool splits the text at pause tags and stitches in silence, so the pause
# length comes from tts-tool's parse_pause_duration, not from Fish.
_PARAGRAPH_PAUSE_TAG = "[long pause]"
_TAG_AT_TAIL_RE = re.compile(r"\[([^\[\]\n]+)\]\s*[^\w]*$")

# Tail tags that already produce silence, so no pause is added after them. Only
# silence-producing tags belong here: a tone closer is not one, and skipping
# after it runs paragraphs together. Must not overlap _TONE_OPENERS, or the pause
# after an opener would be skipped.
_TAIL_TAG_SKIPS_PAUSE = (
    "pause",
    "beat",
    "breath",
)


def _paragraph_already_paused(paragraph_text: str) -> bool:
    """True if the paragraph ends with a tag that already produces a pause."""
    m = _TAG_AT_TAIL_RE.search(paragraph_text)
    if not m:
        return False
    body = m.group(1).strip().casefold()
    return any(needle in body for needle in _TAIL_TAG_SKIPS_PAUSE)


def enforce_paragraph_pauses(text: str) -> str:
    """Append the paragraph pause tag to every paragraph that lacks one,
    except the last non-empty paragraph (a pause at EOF is dead air).
    Idempotent. Passthrough chunks get pauses too.
    """
    paragraphs = text.split("\n\n")
    last_nonempty = -1
    for i, para in enumerate(paragraphs):
        if para.rstrip():
            last_nonempty = i
    out: list[str] = []
    for i, para in enumerate(paragraphs):
        stripped = para.rstrip()
        if not stripped:
            out.append(para)
            continue
        if i == last_nonempty:
            out.append(para)
            continue
        if _paragraph_already_paused(stripped):
            out.append(para)
        else:
            out.append(f"{stripped} {_PARAGRAPH_PAUSE_TAG}")
    return "\n\n".join(out)


def _input_ends_in_blockquote(text: str) -> bool:
    """True if the last non-blank line is a Markdown blockquote (`>`), which
    lets a chunk split mid-quote leave a tone open."""
    for line in reversed(text.split("\n")):
        if line.strip():
            return line.lstrip().startswith(">")
    return False

# The model and API version feed the cache key: bump the version when the
# Anthropic SDK floor or the API-version header changes.
DEFAULT_MODEL = "claude-sonnet-4-6"
ANTHROPIC_API_VERSION = "2023-06-01"  # the messages API header value
DEFAULT_MAX_TOKENS = 8192


# Fish Audio S2-Pro contract: tag vocabulary, mechanics and output rules, shared
# by the text and audio paths. Only the guidance on where to place tags differs.
FISH_API_REFERENCE = """\
You are inserting prosody markers into prose for Fish Audio's S2-Pro
text-to-speech model. S2-Pro accepts inline `[bracket]` tags written
as free-form natural language; the model uses the bracketed phrase to
shape the delivery of the words that follow.

## Tag reference

Pauses:
  [short pause]   — comma-length beat (around 250ms)
  [long pause]    — paragraph-break beat (around 800ms)
Emphasis:
  [emphasis]      — stress the next word or short phrase
Tone (use sparingly; only when the prose ITSELF establishes the tone):
  [thoughtfully] [softly] [firmly] [warmly] [drily] [reading aloud]
  [reflectively] [matter-of-factly]
Non-verbal (only if the prose explicitly invites it):
  [inhale] [exhale] [clears throat] [sigh] [chuckle]

Tags are NOT a fixed vocabulary. Any short natural-language description
in brackets works (e.g. `[after a moment of hesitation]`). Prefer the
short standard tags listed above unless the prose is doing something
unusual.

## Tonal voice tags — CLOSING DISCIPLINE (IMPORTANT — READ TWICE)

S2-Pro tonal voice tags PERSIST forward in the rendered audio. An
opener you write here keeps the voice register active for every word
that follows until something explicitly resets it — and that
includes words in the NEXT paragraph if you forget to close.

Tags split into TWO classes. The class determines whether you must
write a closer.

### CLASS A — PERSISTENT openers. CLOSING REQUIRED.

These eight phrases (and ONLY these eight) are persistent openers:

    [reading aloud]
    [thoughtfully]
    [softly]
    [firmly]
    [warmly]
    [drily]
    [reflectively]
    [matter-of-factly]

If you write one of these, you MUST write `[back to narration]` AFTER
the last word of the tonally-shifted span — before the next paragraph
break, never at end-of-chunk only. Stacked openers (one opener
immediately replacing another with no closer between) are technically
auto-closing in S2-Pro but you should not rely on that: write
`[back to narration]` between them for clarity.

The phrase MUST be exactly `[back to narration]`. Variants like
`[back to the narrator]`, `[normal voice]`, `[regular voice]`,
`[narrator's voice]`, `[narrator returns]`, `[resuming narration]`,
`[default voice]` are tolerated by the validator BUT the canonical
form is `[back to narration]` — prefer that.

### CLASS B — TRANSIENT cues. NO CLOSER. (Default for everything else.)

Any other natural-language tag is read as a single-beat transient
inflection — it shapes only the immediately-following words and
does NOT need a close tag. Examples:

    [after a moment]   [briefly]   [as an aside]
    [with a slight chuckle]   [almost whispering]   [in Kirk's voice]
    [amused]   [with a touch of disbelief]

When in doubt, prefer Class B (transient). It's safer: forgetting to
close a Class A opener produces audible voice-bleed into following
content; an unnecessary Class A opener for a single line is almost
always better expressed as Class B.

### Self-check before submitting

For EACH `[bracket]` tag you wrote, ask: is the inner text one of
the eight Class A phrases above? If yes, confirm there is a
`[back to narration]` (or tolerated variant) after the span. If
no, no closer needed.

## Universal rules

1. PRESERVE EVERY WORD VERBATIM. INSERT tags, NEVER rewrite or delete
   prose. Don't paraphrase, don't fix typos, don't reflow lines.
2. DO NOT echo the `<ctx-prev-*>` block. It's read-only context for
   tonal continuity, not part of the chunk you decorate. Output only
   the decorated CURRENT chunk.
3. OUTPUT FORMAT: plain text with `[bracket]` tags inline. No markdown
   syntax (no `**bold**`, no `_italic_`, no `#`, no `>`). If you see
   bold/italic in the input, decide whether to mark it with a tag and
   then drop the syntax characters. Don't pass markdown through.
"""


# Where to place tags from prose cues alone. Appended for the Claude path only;
# the audio path places tags by audible delivery.
_PROSE_INFERENCE_GUIDANCE = """\

## Prose-inference guidance (text-only path)

1. Use tags SPARINGLY. Most prose needs zero or one tag per paragraph.
   The narrator's default cadence is already good — tags exist for the
   moments where it ISN'T.
2. Map cues from the input judiciously, not mechanically:
   - A heading often deserves a `[long pause]` afterwards but not always.
   - An em-dash can be a long pause OR a short aside-pause-then-resume.
     Read the sentence and decide. Don't tag every em-dash.
   - A blockquote is usually `[reading aloud]` or `[thoughtfully]`. Tag
     the FIRST sentence of the quote, not every line, AND close it with
     `[back to narration]` after the last sentence of the quote.

3. **EMPHASIS ON RHETORICAL OPERATIVE WORDS — be more generous here
   than elsewhere.** A human narrator stresses certain words to make
   meaning legible. The default model cadence won't, so `[emphasis]`
   is doing real work. Look for these patterns; tag the operative span
   with `[emphasis]` immediately before it. (Span in CAPS for the
   examples; you emit `[emphasis] span` in the output text.)

   a. **Final pivot words of a conclusion**:
      "...we can be happy NOW."          -> emphasize "now"
      "There is NO reason why..."         -> emphasize "no"
      "We can NEVER escape..."            -> emphasize "never"
      Common pivots: now, never, only, must, cannot, no, must not,
      always, all, every.

   b. **Setup-and-contrast hinges**: when a sentence claims one frame
      and the next (or the same sentence after a comma) claims its
      opposite, emphasize the HINGE word that the contrast turns on.
      The hinge is often a copula (am/is/are), a modal (can/cannot/
      must), a verb of being (become/seem/appear), or a polar word
      (yes/no/not). Examples:
      "as if we ARE our thoughts. Instead, we BECOME observers..."
         -> emphasize "are" in S1, "become" in S2
      "Not X, but Y"                       -> emphasize "but"
      "It seemed obvious. But it WASN'T." -> emphasize "wasn't"
      "We don't HAVE to suffer."           -> emphasize "have"

   c. **Conditional clauses that flip meaning**:
      "...IF WE BELIEVE IN IT."           -> emphasize "if we believe in it"
      "...UNLESS we choose otherwise."    -> emphasize "unless"

   d. **The last noun phrase of an aphorism**:
      "The Option Method addresses TOTAL HAPPINESS." -> "total happiness"
      "The only thing standing in the way is OURSELVES." -> "ourselves"

   e. **Contrast resolutions after "however / but / yet / instead"
      when the sentence delivers the speaker's actual claim**:
      "However, the TRUTH is..."          -> emphasize "truth"

   1-2 emphases per paragraph in argumentative prose is the explicit
   norm. Descriptive paragraphs may have zero. When in doubt about a
   sentence, ask: would a careful human narrator land harder on any
   word here? If yes, tag it.

4. **Bold/italic markdown is NOT a signal**. The deterministic
   pre-process strips `**bold**` / `*italic*` before you see the text,
   because most markdown emphasis in articles marks technical terms or
   foreign words (not rhetorical stress). Decide emphasis from PROSE
   MEANING, not from removed-syntax cues.

## Example

INPUT:
# Cats Sleep A Lot

Cats sleep up to **sixteen** hours a day. The exact number depends on
age, diet, and the quality of available sunbeams.

> Older cats sleep more — kittens, surprisingly, also sleep a lot.

That's why their owners install heated beds.

OUTPUT:
Cats Sleep A Lot [long pause] Cats sleep up to [emphasis] sixteen \
hours a day. The exact number depends on age, diet, and the quality \
of available sunbeams. [reading aloud] Older cats sleep more [short \
pause] kittens, surprisingly, also sleep a lot. [back to narration] \
That's why their owners install heated beds.

"""


_TRAILER = "Decorate the chunk below.\n"


_PROMPT_TEMPLATE = FISH_API_REFERENCE + _PROSE_INFERENCE_GUIDANCE + _TRAILER


def prompt_template_hash() -> str:
    return hashlib.sha256(_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


class DecorateStatus:
    DECORATED = "decorated"
    PASSTHROUGH = "passthrough"


@dataclass(frozen=True)
class DecorateResult:
    text: str
    status: str
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == DecorateStatus.DECORATED


class MissingAPIKey(RuntimeError):
    pass


def read_api_key() -> str:
    file_var = os.environ.get("ANTHROPIC_API_KEY_FILE", "").strip()
    if file_var:
        return Path(file_var).read_text(encoding="utf-8").strip()
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise MissingAPIKey(
            "set ANTHROPIC_API_KEY or ANTHROPIC_API_KEY_FILE "
            "(see .env.example; on dellan, agenix secret anthropic-api-key)"
        )
    return key


def make_client(api_key: str, *, timeout: float = 120.0) -> Any:
    import anthropic
    return anthropic.Anthropic(api_key=api_key, timeout=timeout)


def _build_user_message(chunk_text: str, prev_context: str) -> tuple[str, str]:
    """Returns (user_message, nonce). The random nonce delimits prev-context,
    so literal `<ctx-prev-...>` text in the chunk cannot pose as the boundary.
    """
    nonce = secrets.token_hex(8)  # 16 hex chars
    open_tag = f"<ctx-prev-{nonce}>"
    close_tag = f"</ctx-prev-{nonce}>"

    if prev_context and (open_tag in chunk_text or close_tag in chunk_text):
        raise NonceCollision(
            f"nonce {nonce!r} present in chunk; bailing for safety"
        )

    parts: list[str] = []
    if prev_context:
        # Escape `<` in payload so the model can't be tricked into
        # closing the delimiter early.
        escaped = prev_context.replace("<", "&lt;")
        parts.append(f"{open_tag}\n{escaped}\n{close_tag}\n")
    parts.append("CHUNK TO DECORATE:\n")
    parts.append(chunk_text)
    return "\n".join(parts), nonce


class NonceCollision(RuntimeError):
    pass


def _validate(
    input_text: str,
    output_text: str,
    *,
    strict_tones: bool = False,
    enforce_tag_budget: bool = True,
) -> tuple[bool, str]:
    """Safety guards. Returns (ok, reason).

    Drift is compared word by word: at temperature 0 the model still folds
    smart quotes, drops `*` emphasis or splits run-together sentences,
    which char-level equality would reject. Word tokens catch added, dropped
    or changed words and tolerate the rest.

    `strict_tones=True` adds the opt-in tone-pairing check.
    `enforce_tag_budget=False` skips the tag-overhead cap, for the audio path,
    where a pause at every audible beat is legitimate.
    """
    if strict_tones:
        ok, reason = _check_tone_pairing(
            output_text,
            input_ends_in_blockquote=_input_ends_in_blockquote(input_text),
        )
        if not ok:
            return False, reason
    # Strip tags on both sides: tags the pre-process adds (like `[firmly]` around
    # headings) are markup, not spoken words.
    expected_words = _word_tokens(strip_tags(input_text))
    actual_words = _word_tokens(strip_tags(output_text))
    if expected_words != actual_words:
        diff = _word_drift_summary(expected_words, actual_words)
        return False, f"prose drift at word level: {diff}"

    if enforce_tag_budget:
        # 50% of input chars, floored at 200 so one tag on a tiny input passes
        # (`[short pause]` is longer than "Hello world.").
        tag_chars = len(output_text) - len(strip_tags(output_text))
        budget = max(0.5 * len(input_text), 200)
        if tag_chars > budget:
            return False, f"tag overhead too high ({tag_chars} > {int(budget)})"

    return True, ""


def _retriable(exc: BaseException) -> bool:
    """Errors worth retrying. anthropic is imported lazily so tests can mock
    the client without the SDK."""
    try:
        import anthropic
    except ImportError:
        return False
    return isinstance(
        exc,
        (
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
            anthropic.InternalServerError,
            anthropic.RateLimitError,
        ),
    )


_REGISTER_PREAMBLE = """\
## Register constraint (applies to ALL tag choices below)

Bias every tonal / pace / emphasis decision toward this register:

  {register}

This is a global hint about the kind of delivery the listener wants —
treat it as a soft constraint that shifts WHICH tags you reach for.
If a paragraph would naturally call for a firm or matter-of-fact
register, but the constraint says calm/soft/sleepy, prefer
`[softly]`, `[thoughtfully]`, `[reflectively]` (and shorter pauses
that don't jolt) over `[firmly]` or `[matter-of-factly]`. Likewise,
de-emphasize bombastic `[emphasis]` placements that would feel out
of register; keep emphasis only where the meaning truly hinges.

"""


def _build_system_prompt(register: str = "") -> str:
    if not register.strip():
        return _PROMPT_TEMPLATE
    return _REGISTER_PREAMBLE.format(register=register.strip()) + _PROMPT_TEMPLATE


def decorate_chunk(
    client: Any,
    chunk_text: str,
    *,
    prev_context: str = "",
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_retries: int = 3,
    strict_tones: bool = False,
    register: str = "",
    sleep: Callable[[float], None] = time.sleep,
) -> DecorateResult:
    """Decorate one chunk. Every failure returns the unmodified chunk as a
    passthrough, so the pipeline keeps going (CLI exit 10, or 20 if all pass through)."""
    try:
        user_msg, _ = _build_user_message(chunk_text, prev_context)
    except NonceCollision as e:
        return DecorateResult(
            text=chunk_text, status=DecorateStatus.PASSTHROUGH, reason=str(e)
        )

    backoffs = [2.0, 4.0, 8.0][:max_retries]
    last_err: Exception | None = None

    for delay in [0.0, *backoffs]:
        if delay > 0:
            sleep(delay)
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=0,
                system=_build_system_prompt(register),
                messages=[{"role": "user", "content": user_msg}],
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if _retriable(exc):
                continue
            return DecorateResult(
                text=chunk_text,
                status=DecorateStatus.PASSTHROUGH,
                reason=f"non-retriable: {exc}",
            )

        # All text blocks are joined; no text counts as a retriable failure.
        try:
            output = "".join(
                block.text for block in resp.content if getattr(block, "type", "") == "text"
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

        if not output.strip():
            last_err = RuntimeError("empty response")
            continue

        ok, reason = _validate(chunk_text, output, strict_tones=strict_tones)
        if ok:
            return DecorateResult(text=output, status=DecorateStatus.DECORATED)
        last_err = RuntimeError(reason)
        # At temperature 0 a validation failure repeats, so do not retry.
        break

    return DecorateResult(
        text=chunk_text,
        status=DecorateStatus.PASSTHROUGH,
        reason=str(last_err) if last_err else "unknown",
    )
