"""Answer extraction, normalization and voting; no model dependencies."""
import re
from collections import Counter
from fractions import Fraction

ANSWER_IS = re.compile(r"The answer is", re.IGNORECASE)

# Presentation that may sit between "The answer is" and the value:
# ":", markdown bold/quotes, LaTeX wrappers, hedges and currency symbols.
_LEAD = re.compile(
    r"(?:[\s:*_`\"'(\[]|\\\(|\\boxed\{|approximately|approx\.?|about|around|roughly|~|≈"
    r"|[$£€¥₹])*",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"\.(?:\s|$)|\n")
# Digits with correctly grouped thousands separators, or plain digits.
_NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_DENOMINATOR = re.compile(r"\s*/\s*(\d+)(?![\d./])")
_UNEVALUATED = re.compile(r",\d|\s*/|\s*[-+*x×]\s*\d")


def _answer_tail(text: str) -> str | None:
    """Text after the LAST 'The answer is' (models sometimes restate or correct it)."""
    matches = list(ANSWER_IS.finditer(text))
    return text[matches[-1].end():] if matches else None


def parse_arithmetic(text: str) -> str | None:
    """Return the final numeric answer as a canonical string, or None to abstain.

    Equivalent forms share one vote: "1000", "1,000.0", "$1e3" -> "1000";
    "0.5" and "1/2" -> "1/2". For "The answer is 3.75 * 60 = 225" the value
    after the last "=" is used. Dates (12/25/2020) and unevaluated expressions
    (5 / 0.5) abstain instead of being read as fractions.
    """
    tail = _answer_tail(text)
    if tail is None:
        return None
    tail = tail[_LEAD.match(tail).end():]
    end = _SENTENCE_END.search(tail)
    sentence = tail[:end.start()] if end else tail
    if "=" in sentence:
        sentence = sentence.rsplit("=", 1)[1]
        sentence = sentence[_LEAD.match(sentence).end():]
    number = _NUMBER.match(sentence)
    if not number:
        return None
    value_text = number.group().replace(",", "")
    rest = sentence[number.end():]
    try:
        value = Fraction(value_text)
        denominator = _DENOMINATOR.match(rest) if value_text.lstrip("+-").isdigit() else None
        if denominator:
            value /= Fraction(denominator.group(1))
        elif _UNEVALUATED.match(rest):
            return None
        return str(value)
    except (ValueError, ZeroDivisionError):
        return None


def parse_commonsense(text: str) -> str | None:
    """Return the final short-text answer, normalized so that surface variants
    ("A screwdriver.", '"screwdriver"', "**Screwdriver**") share one vote."""
    tail = _answer_tail(text)
    if tail is None:
        return None
    lines = tail.strip().splitlines()
    if not lines:
        return None
    answer = lines[0].casefold().strip(" \t:*_`\"'.,;!?()[]")
    answer = re.sub(r"^(?:a|an|the)\s+", "", answer)
    return " ".join(answer.split()) or None


def trim_after_first_answer(text: str) -> str:
    """Cut a completion after its first answer line.

    With a plain few-shot prompt the model often keeps going and writes further
    "Q: ... A: ..." pairs of its own; those must not be parsed as the answer.
    """
    m = ANSWER_IS.search(text)
    if not m:
        return text.strip()

    q_idx = text.find("\nQ:", m.start())
    if q_idx != -1:
        return text[:q_idx].strip()

    nl = text.find("\n", m.start())
    if nl != -1:
        return text[:nl].strip()

    return text.strip()


def majority_vote(parsed: list[str | None]) -> tuple[str | None, dict[str, int]]:
    """Plurality vote over parsed answers. None entries abstain.

    Ties are broken by first appearance, so the result is deterministic for a
    fixed sample order. Returns (winner, counts); (None, {}) if all abstain.
    """
    xs = [x for x in parsed if x is not None]
    if not xs:
        return None, {}
    c = Counter(xs)
    best = max(c.values())
    for x in xs:
        if c[x] == best:
            return x, dict(c)
