"""Pace, pause and disfluency measurements. Pure functions, no audio libraries."""
import re

LONG_PAUSE = 1.0
FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "hmm"}


def _clean(text: str) -> str:
    return re.sub(r"[^a-z0-9']", "", text.lower())


def analyze(words, spans) -> dict:
    """words: objects with text/start/end. spans: (start, end) of detected speech."""
    words = [w for w in words if _clean(w.text)]  # drop stray "-" and "..." tokens
    if not words or not spans:
        return {"word_count": 0}

    total = spans[-1][1] - spans[0][0]
    voiced = sum(end - start for start, end in spans)

    pauses = []
    for (_, gap_start), (gap_end, _) in zip(spans, spans[1:]):
        middle = (gap_start + gap_end) / 2
        before = [w for w in words if (w.start + w.end) / 2 <= middle]
        after = [w for w in words if (w.start + w.end) / 2 > middle]
        pauses.append(
            {
                "at": round(gap_start, 2),
                "length": round(gap_end - gap_start, 2),
                "before_word": after[0].text if after else None,
                "mid_sentence": bool(before and after)
                and not before[-1].text.endswith((".", "?", "!")),
            }
        )

    tokens = [_clean(w.text) for w in words]
    return {
        "word_count": len(words),
        "duration_s": round(total, 2),
        "words_per_minute": round(len(words) / total * 60),
        "articulation_wpm": round(len(words) / voiced * 60),
        "pauses": pauses,
        "long_mid_sentence_pauses": [
            p for p in pauses if p["mid_sentence"] and p["length"] >= LONG_PAUSE
        ],
        "fillers": [
            {"at": round(w.start, 2), "word": t} for w, t in zip(words, tokens) if t in FILLERS
        ],
        "repetitions": [
            {"at": round(words[i].start, 2), "word": tokens[i]}
            for i in range(1, len(tokens))
            if tokens[i] == tokens[i - 1]
        ],
    }
