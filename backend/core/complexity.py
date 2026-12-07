
import re
from dataclasses import asdict, dataclass
from enum import Enum


class ComplexityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class ComplexityResult:
    score: float
    level: ComplexityLevel
    factors: list[str]
    signals: dict[str, float]


class ComplexityEstimator:
    """
    Transparent, rule-based baseline complexity estimator.

    Uses multiple request characteristics rather than relying
    on a single keyword or prompt length.
    """

    REASONING_PATTERNS = (
        r"\bcompare\b",
        r"\bcontrast\b",
        r"\bderive\b",
        r"\bprove\b",
        r"\boptimize\b",
        r"\barchitecture\b",
        r"\btrade[- ]?offs?\b",
        r"\bstep[- ]by[- ]step\b",
        r"\bwhy\b",
        r"\bhow does\b",
    )

    MULTI_STEP_PATTERNS = (
        r"\bfirst\b",
        r"\bthen\b",
        r"\bfinally\b",
        r"\bafter that\b",
        r"\bstep \d+\b",
        r"\bmultiple\b",
        r"\bseveral\b",
    )

    CODE_PATTERNS = (
        r"```",
        r"\bdef\s+\w+\s*\(",
        r"\bclass\s+\w+",
        r"\bimport\s+\w+",
        r"\bfunction\s+\w+",
        r"\bSELECT\s+.+\s+FROM\b",
    )

    @staticmethod
    def _count_matches(patterns: tuple[str, ...], text: str) -> int:
        return sum(
            len(re.findall(pattern, text, flags=re.IGNORECASE))
            for pattern in patterns
        )

    def estimate(
        self,
        prompt: str,
        task_type: str | None = None,
    ) -> ComplexityResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must not be empty")

        text = prompt.strip()
        normalized = text.lower()

        # Signal 1: Prompt length, capped at 20 points.
        length_score = min(len(text) / 150, 20)

        # Signal 2: Structural complexity.
        sentences = [
            part for part in re.split(r"[.!?]+", text)
            if part.strip()
        ]
        sentence_score = min(max(len(sentences) - 1, 0) * 2, 10)

        # Signal 3: Reasoning indicators.
        reasoning_count = self._count_matches(
            self.REASONING_PATTERNS, normalized
        )
        reasoning_score = min(reasoning_count * 4, 20)

        # Signal 4: Multi-step instructions.
        step_count = self._count_matches(
            self.MULTI_STEP_PATTERNS, normalized
        )
        step_score = min(step_count * 3, 12)

        # Signal 5: Code and technical structure.
        code_count = self._count_matches(
            self.CODE_PATTERNS, text
        )
        code_score = min(code_count * 5, 15)

        # Signal 6: Explicit task hint.
        task_scores = {
            "general": 0,
            "summarization": 2,
            "knowledge": 5,
            "reasoning": 10,
            "coding": 12,
        }
        task_score = task_scores.get(
            str(task_type).lower() if task_type else "general",
            0,
        )

        signals = {
            "prompt_length": round(length_score, 2),
            "sentence_structure": round(sentence_score, 2),
            "reasoning_indicators": round(reasoning_score, 2),
            "multi_step_instructions": round(step_score, 2),
            "code_structure": round(code_score, 2),
            "task_hint": float(task_score),
        }

        score = min(round(sum(signals.values()), 2), 100)

        if score < 20:
            level = ComplexityLevel.LOW
        elif score < 45:
            level = ComplexityLevel.MEDIUM
        else:
            level = ComplexityLevel.HIGH

        factors = [
            name
            for name, value in signals.items()
            if value > 0
        ]

        return ComplexityResult(
            score=score,
            level=level,
            factors=factors,
            signals=signals,
        )
