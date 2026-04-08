"""
Dataset loader for the HC3 (Human ChatGPT Comparison Corpus) dataset.

Source: Hello-SimpleAI/HC3 on HuggingFace Datasets
  - human_answers : human-written responses
  - chatgpt_answers: ChatGPT-generated responses

Three-class label scheme:
    0 — human       : from human_answers
    1 — ai_assisted : synthetic mix (first 40% of human + last 60% of ChatGPT answer)
    2 — ai_generated: from chatgpt_answers

Three difficulty tasks (one per HC3 domain):
    easy   → reddit_eli5  (casual Reddit vs. formal AI — very distinct)
    medium → finance      (formal financial writing vs. AI — closer styles)
    hard   → wiki_csai    (encyclopedic text vs. AI — near-identical style)

Feature vector (10 floats, higher = more AI-like):
    0  avg_word_length      — AI uses longer, more formal words
    1  pronoun_deficit       — AI avoids "I / me / my"
    2  avg_sentence_length   — AI writes longer sentences
    3  sentence_uniformity   — AI has more uniform sentence lengths
    4  hedge_phrase_density  — AI uses "Furthermore", "In conclusion", etc.
    5  list_structure_score  — AI loves bullet points and numbered lists
    6  contraction_deficit   — AI avoids contractions (don't → do not)
    7  formal_transition_den — AI uses "Therefore", "With respect to", etc.
    8  special_punct_density — AI uses more colons, semicolons, em-dashes
    9  text_length_bucket    — AI gives more complete, longer answers

Masked features per task (set to 0.5 = unknown):
    easy  : [] — all 10 visible
    medium: [1, 6] — personal/contraction signals hidden
    hard  : [1, 3, 4, 6, 7] — most linguistic signals hidden; only
                               surface statistics remain
"""

from __future__ import annotations

import re
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Task configurations
# ---------------------------------------------------------------------------

TASK_CONFIGS: dict[str, dict] = {
    "easy": {
        "hc3_subset": "reddit_eli5",
        "episode_length": 50,
        "fraud_rate": None,   # balanced sampling
        "masked_features": [],
        "text_max_words": None,   # full text
        "description": (
            "Casual Reddit ELI5 answers vs. formal ChatGPT output. "
            "Strong stylistic contrast — all linguistic signals visible."
        ),
    },
    "medium": {
        "hc3_subset": "finance",
        "episode_length": 100,
        "fraud_rate": None,
        "masked_features": [1, 6],
        "text_max_words": None,
        "description": (
            "Formal financial writing vs. AI financial analysis. "
            "Personal pronoun and contraction signals hidden."
        ),
    },
    "hard": {
        "hc3_subset": "wiki_csai",
        "episode_length": 150,
        "fraud_rate": None,
        "masked_features": [1, 3, 4, 6, 7],
        "text_max_words": 120,   # truncate to 120 words — less context
        "description": (
            "Wikipedia-style CSAI text vs. AI — near-identical register. "
            "Text truncated to 120 words; most linguistic signals hidden."
        ),
    },
}

# Label constants
LABEL_HUMAN = 0
LABEL_AI_ASSISTED = 1
LABEL_AI_GENERATED = 2

LABEL_NAMES = {0: "human", 1: "ai_assisted", 2: "ai_generated"}
ACTION_NAMES = {0: "accept", 1: "flag", 2: "reject"}

# ---------------------------------------------------------------------------
# Linguistic markers
# ---------------------------------------------------------------------------

_HEDGE_PHRASES = [
    "it is important to note", "it should be noted", "it is worth noting",
    "it is crucial", "it is essential", "it is vital",
    "furthermore", "moreover", "additionally", "in addition",
    "in conclusion", "to summarize", "in summary", "to conclude",
    "on the other hand", "however", "nevertheless", "nonetheless",
    "as a result", "consequently", "therefore", "thus", "hence",
    "that being said", "with that said", "in other words",
]

_FORMAL_TRANSITIONS = [
    "therefore", "thus", "hence", "accordingly", "thereby",
    "with respect to", "with regard to", "in terms of",
    "in the context of", "it is crucial", "it is essential",
    "as aforementioned", "as previously mentioned",
]

_PERSONAL_PRONOUNS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "i'm", "i've", "i'd", "i'll", "i'd", "we're", "we've", "we'd",
}

_CONTRACTIONS = ["n't", "'re", "'ve", "'ll", "'m", "'d", "'s"]


# ---------------------------------------------------------------------------
# Text sample dataclass
# ---------------------------------------------------------------------------

@dataclass
class TextSample:
    """One text sample with its ground-truth label (hidden from agent)."""

    text: str
    label: int          # 0=human, 1=ai_assisted, 2=ai_generated
    domain: str         # e.g. "reddit_eli5", "finance"
    question: str = ""  # original question (context for LLM)

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _truncate(self, task: str) -> str:
        max_w = TASK_CONFIGS[task]["text_max_words"]
        if max_w is None:
            return self.text
        words = self.text.split()
        return " ".join(words[:max_w]) + ("…" if len(words) > max_w else "")

    def to_feature_vector(self, task: str = "easy") -> list[float]:
        """
        Return 10-float feature vector for the given task.
        Masked features are set to 0.5 (neutral / unknown).
        """
        text = self._truncate(task)
        feats = _extract_features(text)

        masked = TASK_CONFIGS.get(task, TASK_CONFIGS["easy"])["masked_features"]
        for idx in masked:
            feats[idx] = 0.5
        return feats

    def to_human_readable(self, task: str = "easy") -> str:
        """
        Return a structured classification prompt for LLM agents.
        Visible information depends on task difficulty.
        """
        cfg = TASK_CONFIGS[task]
        text = self._truncate(task)
        masked = set(cfg["masked_features"])

        word_count = len(text.split())
        lines = [
            f"[CONTENT AUTHENTICITY CHECK — {task.upper()} TASK]",
            f"Domain  : {self.domain}",
            f"Length  : {word_count} words",
        ]

        if self.question:
            q = self.question[:120] + "…" if len(self.question) > 120 else self.question
            lines.append(f"Context : {q}")

        lines.append("")
        lines.append("Text:")
        lines.append("─" * 50)
        lines.append(text[:1200] + ("…" if len(text) > 1200 else ""))
        lines.append("─" * 50)

        # Statistical signals (visible depends on task)
        feats = _extract_features(text)
        sig_lines = []

        if 4 not in masked and 7 not in masked:
            hedge_count = round(feats[4] * 6)
            formal_count = round(feats[7] * 4)
            sig_lines.append(f"AI hedge phrases detected : {hedge_count}")
            sig_lines.append(f"Formal transitions        : {formal_count}")
        if 1 not in masked:
            pronoun_score = round((1 - feats[1]) * 100)
            sig_lines.append(f"Personal pronoun rate     : {pronoun_score}% (high=human)")
        if 6 not in masked:
            contraction_score = round((1 - feats[6]) * 100)
            sig_lines.append(f"Contraction rate          : {contraction_score}% (high=human)")
        if 3 not in masked:
            uniformity = round(feats[3] * 100)
            sig_lines.append(f"Sentence uniformity       : {uniformity}% (high=AI)")
        if 5 not in masked:
            lists = round(feats[5] * 5)
            sig_lines.append(f"List structures detected  : {lists}")

        if sig_lines:
            lines.append("")
            lines.append("Statistical signals:")
            lines.extend(f"  {s}" for s in sig_lines)
        else:
            lines.append("")
            lines.append("[Statistical signals hidden for this task]")

        lines.append("")
        lines.append("Classify as EXACTLY ONE of: human / ai-assisted / ai-generated")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Feature extraction (pure Python, no ML dependencies)
# ---------------------------------------------------------------------------

def _extract_features(text: str) -> list[float]:
    """Compute 10 linguistic features, each normalized to [0, 1]."""
    text = text.strip()
    if not text:
        return [0.5] * 10

    # Tokenize
    words = re.findall(r"\b[\w']+\b", text)
    # Sentence split on . ! ? (simple but robust)
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

    n_words = max(len(words), 1)
    n_sents = max(len(sentences), 1)
    text_lower = text.lower()

    # 0: Average word length (AI = longer, more formal words)
    avg_word_len = sum(len(w.rstrip("',;:.!?")) for w in words) / n_words
    f0 = min(avg_word_len / 9.0, 1.0)

    # 1: Personal pronoun DEFICIT (AI avoids I/me/my)
    pronoun_count = sum(1 for w in words if w.lower() in _PERSONAL_PRONOUNS)
    pronoun_ratio = pronoun_count / n_words
    f1 = 1.0 - min(pronoun_ratio * 25.0, 1.0)

    # 2: Average sentence length (AI = longer)
    avg_sent_len = n_words / n_sents
    f2 = min(avg_sent_len / 40.0, 1.0)

    # 3: Sentence uniformity (AI = consistent length, low variance)
    sent_lens = [max(len(s.split()), 1) for s in sentences]
    mean_sl = sum(sent_lens) / len(sent_lens)
    std_sl = (sum((l - mean_sl) ** 2 for l in sent_lens) / len(sent_lens)) ** 0.5
    f3 = 1.0 - min(std_sl / 18.0, 1.0)  # low std = high uniformity = AI

    # 4: Hedge phrase density (AI = more hedges)
    hedge_count = sum(1 for p in _HEDGE_PHRASES if p in text_lower)
    f4 = min(hedge_count / 5.0, 1.0)

    # 5: List/structure presence (AI loves bullet points and numbered lists)
    list_lines = sum(
        1 for line in text.split("\n")
        if re.match(r"^\s*[-*•]|^\s*\d+[.)]\s", line.strip())
    )
    f5 = min(list_lines / 4.0, 1.0)

    # 6: Contraction DEFICIT (AI writes "do not" instead of "don't")
    contraction_count = sum(text_lower.count(c) for c in _CONTRACTIONS)
    contraction_ratio = contraction_count / n_words
    f6 = 1.0 - min(contraction_ratio * 20.0, 1.0)

    # 7: Formal transition density (AI = "Therefore", "With respect to")
    formal_count = sum(1 for t in _FORMAL_TRANSITIONS if t in text_lower)
    f7 = min(formal_count / 4.0, 1.0)

    # 8: Special punctuation density (AI = more colons, semicolons, em-dashes)
    special = text.count(":") + text.count(";") + text.count("—") + text.count("–")
    f8 = min(special / max(n_sents, 1) / 1.5, 1.0)

    # 9: Text length bucket (AI = longer, more complete answers)
    f9 = min(n_words / 400.0, 1.0)

    return [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _make_ai_assisted(human_text: str, ai_text: str) -> str:
    """
    Synthesise an 'AI-assisted' sample: first 40% of human text fused with
    last 60% of AI text from the same question.  Simulates a student who
    drafted a paragraph themselves then let AI complete/polish it.
    """
    h_words = human_text.split()
    a_words = ai_text.split()

    cut_h = max(1, int(len(h_words) * 0.40))
    cut_a = max(1, int(len(a_words) * 0.40))  # start AI from 40% in

    human_part = " ".join(h_words[:cut_h])
    ai_part = " ".join(a_words[cut_a:])

    # Join with a natural bridging phrase
    bridges = [
        " Expanding on this, ",
        " To elaborate further, ",
        " Building on that point, ",
        " Additionally, ",
        " Moreover, ",
    ]
    bridge = random.choice(bridges)
    return human_part.rstrip(".") + "." + bridge + ai_part


def load_samples(
    task: str,
    seed: int = 42,
    max_per_class: int = 500,
) -> list[TextSample]:
    """
    Load text samples for the given task from HC3.
    Returns a balanced list of TextSample objects.

    Falls back to an embedded mini-dataset if the HuggingFace
    `datasets` library is not available.
    """
    cfg = TASK_CONFIGS[task]
    subset = cfg["hc3_subset"]

    try:
        from datasets import load_dataset  # type: ignore[import]
        ds = load_dataset("Hello-SimpleAI/HC3", subset, split="train", trust_remote_code=True)
        return _build_samples(ds, subset, seed=seed, max_per_class=max_per_class)
    except Exception as exc:
        print(f"  [dataset] HuggingFace load failed ({exc}), using fallback mini-dataset.")
        return _fallback_samples(subset, seed=seed)


def _build_samples(
    ds,
    domain: str,
    seed: int,
    max_per_class: int,
) -> list[TextSample]:
    rng = random.Random(seed)
    human_samples: list[TextSample] = []
    ai_samples: list[TextSample] = []
    mixed_samples: list[TextSample] = []

    for row in ds:
        h_texts = [t for t in row["human_answers"] if len(t.split()) >= 20]
        a_texts = [t for t in row["chatgpt_answers"] if len(t.split()) >= 20]
        q = row.get("question", "")

        for t in h_texts:
            human_samples.append(TextSample(text=t, label=LABEL_HUMAN, domain=domain, question=q))

        for t in a_texts:
            ai_samples.append(TextSample(text=t, label=LABEL_AI_GENERATED, domain=domain, question=q))

        # Create AI-assisted from pairs of the same question
        if h_texts and a_texts:
            mixed_text = _make_ai_assisted(rng.choice(h_texts), rng.choice(a_texts))
            mixed_samples.append(
                TextSample(text=mixed_text, label=LABEL_AI_ASSISTED, domain=domain, question=q)
            )

    # Balance classes
    n = min(max_per_class, len(human_samples), len(ai_samples), len(mixed_samples))
    n = max(n, 10)

    rng.shuffle(human_samples)
    rng.shuffle(ai_samples)
    rng.shuffle(mixed_samples)

    all_samples = human_samples[:n] + ai_samples[:n] + mixed_samples[:n]
    rng.shuffle(all_samples)

    print(
        f"  [{domain}] Loaded {n} × 3 = {len(all_samples)} samples "
        f"(human / ai_assisted / ai_generated)"
    )
    return all_samples


# ---------------------------------------------------------------------------
# Fallback mini-dataset (no internet required)
# ---------------------------------------------------------------------------

_FALLBACK_HUMAN = [
    "I honestly had no idea about this until my friend explained it. Like, he sat me down and basically said: dude, the reason you keep seeing 'NY Times bestseller' on everything is because there are like hundreds of categories. It's not one list. You could be #1 in 'Regional Fiction Southwest' and slap that on your cover.",
    "Okay so I went through this exact confusion last year when I was trying to understand monetary policy. It's genuinely confusing because they use the same words for different things. My econ professor made us draw it out and honestly it still didn't click until I tried to explain it to my roommate.",
    "Growing up I always thought vaccines were just shots you got as a kid and then forgot about. My mom was a nurse though and she'd explain it differently — she'd say think of it like training your immune system before the real fight. That metaphor finally made it click for me.",
    "I've been working in software for a while now and the thing about debugging that nobody tells you is that 90% of the time the bug is in the last place you look because that's literally where you stop. You feel dumb every time but honestly everyone does this.",
    "The first time I tried to understand compound interest I got it wrong for like three years. I kept thinking the interest compounds on the principal but it actually compounds on whatever you have at the moment. Seems obvious in retrospect but man did I feel silly when it clicked.",
    "My take on this (and I could be wrong) is that humans are really bad at evaluating exponential growth intuitively. We're wired for linear thinking because that's what mattered for survival on the savanna. Big number bad, bigger number more bad — that's about as far as our instincts go.",
    "I remember asking my dad this exact question as a kid. He worked in manufacturing and he explained it using the factory as an example, which actually worked really well for me. The key thing he said was: don't confuse the cost of making something with the price someone pays for it.",
    "Not an expert but I read a lot about this. The thing that surprised me most was how much of what we call 'historical fact' is actually interpretation. Like the dates and names are real, but which events get emphasized and why is totally a product of who's writing the history.",
]

_FALLBACK_AI = [
    "There are several important factors to consider when examining this phenomenon. Firstly, it is worth noting that the New York Times maintains multiple distinct bestseller lists, each covering different categories and formats. Consequently, a book can achieve the number one position on a specialized list while not appearing on the general fiction or nonfiction charts. Furthermore, publishers have developed sophisticated strategies to optimize placement across these various lists.",
    "Monetary policy is a complex and multifaceted domain that encompasses a wide range of tools and mechanisms used by central banks to influence economic conditions. The primary instruments include interest rate adjustments, open market operations, and reserve requirement modifications. It is crucial to understand that these tools operate through distinct transmission channels that affect different sectors of the economy in varied ways.",
    "Vaccines function through a sophisticated mechanism that leverages the adaptive immune system's capacity for immunological memory. Upon administration, the vaccine introduces antigens — either attenuated pathogens, inactivated organisms, or antigenic subunits — that stimulate an immune response without causing disease. Subsequently, memory B and T cells are generated, enabling rapid and robust responses upon future exposure to the actual pathogen.",
    "Software debugging is a systematic process that requires both analytical rigor and creative problem-solving skills. Effective debugging involves several key stages: problem identification, hypothesis formation, controlled testing, and solution verification. It is important to note that modern debugging tools, including integrated development environment debuggers, logging frameworks, and profiling utilities, have significantly enhanced the efficiency of this process.",
    "Compound interest operates on a fundamentally different principle than simple interest, and understanding this distinction is essential for financial literacy. With compound interest, the interest earned in each period is added to the principal, and subsequent interest calculations are applied to this enlarged base. Consequently, the growth is exponential rather than linear, resulting in substantially different long-term outcomes.",
    "Human cognition exhibits well-documented limitations when processing probabilistic and exponential information. Research in cognitive psychology has consistently demonstrated that individuals tend to underestimate exponential growth due to a cognitive bias known as exponential growth bias. Furthermore, availability heuristics and representativeness biases contribute to systematic errors in risk assessment and probabilistic reasoning.",
    "The relationship between production costs and market pricing involves several interconnected economic principles. It is important to distinguish between cost-based pricing, value-based pricing, and competitive pricing strategies, as each reflects different underlying assumptions about market dynamics. Moreover, the concept of price elasticity of demand plays a crucial role in determining the optimal pricing point for any given product or service.",
    "Historical analysis requires careful consideration of the distinction between primary sources, secondary interpretations, and historiographical traditions. It is worth noting that historical narratives are inherently constructed through a process of selection, emphasis, and interpretation. Consequently, what is presented as objective historical fact often reflects the cultural, political, and epistemological assumptions of the historians who produced it.",
]


def _fallback_samples(domain: str, seed: int = 42) -> list[TextSample]:
    rng = random.Random(seed)
    samples: list[TextSample] = []

    for h, a in zip(_FALLBACK_HUMAN, _FALLBACK_AI):
        samples.append(TextSample(text=h, label=LABEL_HUMAN, domain=domain))
        samples.append(TextSample(text=a, label=LABEL_AI_GENERATED, domain=domain))
        mixed = _make_ai_assisted(h, a)
        samples.append(TextSample(text=mixed, label=LABEL_AI_ASSISTED, domain=domain))

    rng.shuffle(samples)
    print(f"  [fallback] Loaded {len(samples)} hardcoded samples for domain '{domain}'.")
    return samples


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class TextSampleSampler:
    """
    Produces episodes by sampling from the loaded text samples.
    Maintains balanced class distribution per episode.
    """

    def __init__(
        self,
        samples: list[TextSample],
        episode_length: int = 50,
        seed: int | None = None,
    ) -> None:
        self._all = samples
        self._episode_length = episode_length
        self._rng = random.Random(seed)
        self._episode: list[TextSample] = []
        self._idx = 0

        # Separate by class for balanced sampling
        self._by_label: dict[int, list[TextSample]] = {0: [], 1: [], 2: []}
        for s in samples:
            self._by_label[s.label].append(s)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)

        n_per_class = max(1, self._episode_length // 3)
        episode: list[TextSample] = []
        for label, pool in self._by_label.items():
            if pool:
                episode.extend(self._rng.choices(pool, k=n_per_class))

        # Top up to exact length
        while len(episode) < self._episode_length:
            episode.append(self._rng.choice(self._all))

        self._rng.shuffle(episode)
        self._episode = episode[: self._episode_length]
        self._idx = 0

    def next(self) -> Optional[TextSample]:
        if self._idx >= len(self._episode):
            return None
        s = self._episode[self._idx]
        self._idx += 1
        return s

    @property
    def done(self) -> bool:
        return self._idx >= len(self._episode)
