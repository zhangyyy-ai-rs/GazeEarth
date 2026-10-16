"""Pinned MME-RealWorld answer extraction, including upstream edge cases.

Source: MME-Benchmarks/MME-RealWorld, evaluation/eval_your_results.py
Commit: bee58edb82c883843ae93be61c2ae3b452c781d1
https://github.com/MME-Benchmarks/MME-RealWorld/blob/
bee58edb82c883843ae93be61c2ae3b452c781d1/evaluation/eval_your_results.py

The evaluator's Output is the pipeline's extracted final `answer`, not raw CoT.
Do not add outcome-dependent fallbacks or change upstream substring behavior.
"""
from __future__ import annotations

import re

MME_PROTOCOL = "mme-official-bee58ed-final-answer-v1"


def extract_characters_regex(s, choices):
    s = s.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is"
        "The correct option is",
        "Best answer:"
        "Best option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")

    if len(s.split()) > 10 and not re.search("[ABCDE]", s):
        return ""
    matches = re.search(r'[ABCDE]', s)
    if matches is None:
        for choice in choices:
            if s.lower() in choice.lower():
                return choice[1]
        return ""
    return matches[0]


def mme_official_match(pred: str, gt: str, options: list[str]) -> tuple[bool, str]:
    """Reconstruct official '(A) text' choices from the adapter's bare texts."""
    if len(options) != 5 or gt not in tuple("ABCDE"):
        raise ValueError("Official MME evaluation requires five choices and a single A--E reference")
    choices = [f"({chr(65 + i)}) {option}" for i, option in enumerate(options)]
    return extract_characters_regex(pred, choices) == gt, "mme_official_choice"
