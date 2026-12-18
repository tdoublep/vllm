"""Build the benchmark's sessions once: 96 documents of ~16k tokens, each from a
different PG-19 test book, cut into numbered ~300-token sections, plus 4 seeded
questions per session. Writes docs.json next to this file.

Usage: python prepare_docs.py [--seed 0]
"""

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from vllm.tokenizers import get_tokenizer

NUM_SESSIONS = 96
DOC_TOKENS = 16_000
SECTION_TOKENS = 300
QUESTIONS = 4

QUESTION_TEMPLATES = [
    "Where in the document do '{a}' and '{b}' appear, and how are those two "
    "passages connected?",
    "What does the document say about '{a}'? Compare it with what it says "
    "about '{b}'.",
    "Find the passages that mention '{a}' and '{b}'. Which comes first, and "
    "what happens in each?",
    "Summarise what the document tells us about '{a}', and explain whether "
    "'{b}' is related to it.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default="Qwen/Qwen4-35B-A3B")
    args = ap.parse_args()

    path = hf_hub_download(
        "emozilla/pg19-test",
        "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
        repo_type="dataset",
    )
    books = pd.read_parquet(path)
    tok = get_tokenizer(args.tokenizer, trust_remote_code=True)
    rng = random.Random(args.seed)
    order = list(range(len(books)))
    rng.shuffle(order)

    sessions = []
    used: dict[int, list[tuple[int, int]]] = {}
    # Second pass: another non-overlapping slice from books that are long enough.
    for i in order + order:
        if len(sessions) == NUM_SESSIONS:
            break
        text = books.iloc[i]["text"]
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < DOC_TOKENS + 2_000:
            continue
        free = [
            s
            for s in range(1_000, len(ids) - DOC_TOKENS - 500, 1_000)
            if all(s + DOC_TOKENS <= a or s >= b for a, b in used.get(i, []))
        ]
        if not free:
            continue
        start = rng.choice(free)
        sections = []
        for s in range(start, start + DOC_TOKENS, SECTION_TOKENS):
            sections.append(tok.decode(ids[s : s + SECTION_TOKENS]).strip())
        # Candidate terms: capitalised words that occur in one or two sections,
        # so the model has something specific to look up.
        where: dict[str, set[int]] = {}
        for n, sec in enumerate(sections):
            for w in set(re.findall(r"\b[A-Z][a-z]{3,}\b", sec)):
                where.setdefault(w, set()).add(n)
        terms = sorted(w for w, ns in where.items() if len(ns) <= 2)
        if len(terms) < 2 * QUESTIONS:
            continue
        used.setdefault(i, []).append((start, start + DOC_TOKENS))
        picked = rng.sample(terms, 2 * QUESTIONS)
        questions = [
            rng.choice(QUESTION_TEMPLATES).format(a=picked[2 * q], b=picked[2 * q + 1])
            for q in range(QUESTIONS)
        ]
        sessions.append(
            {
                "session": len(sessions),
                "book": int(i),
                "start_token": start,
                "sections": sections,
                "questions": questions,
            }
        )
    assert len(sessions) == NUM_SESSIONS, len(sessions)
    out = Path(__file__).with_name("docs.json")
    out.write_text(json.dumps({"seed": args.seed, "sessions": sessions}))
    n_tok = [
        len(tok.encode("\n".join(s["sections"]), add_special_tokens=False))
        for s in sessions[:5]
    ]
    print(f"wrote {out}: {len(sessions)} sessions, first doc sizes {n_tok} tokens")


if __name__ == "__main__":
    main()
