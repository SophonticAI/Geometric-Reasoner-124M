"""Data types for SocialBench Mini problems."""

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class SocialProblem:
    """A social intelligence evaluation problem.

    Unlike convergent/divergent problems which have True/False answers,
    social problems use multiple-choice with designed rankings.
    """

    id: str
    scenario: str  # Full social situation text
    question: str  # "What do you say?"
    options: list[str]  # Response options (2-4)
    ranking: list[int]  # Designed rank per option (0=best)
    option_tags: list[str]  # Social intelligence tags per option
    reasoning: list[str]  # Social reading chain (for CoT training)
    sub_metric: str  # "S1", "S2", "S3"
    metadata: dict = field(default_factory=dict)

    @property
    def best_option_index(self) -> int:
        """Index of the best-ranked option (rank 0)."""
        return self.ranking.index(0)

    @property
    def best_option_letter(self) -> str:
        """Letter (A, B, C, D) of the best-ranked option."""
        return chr(65 + self.best_option_index)

    @property
    def n_options(self) -> int:
        return len(self.options)

    def to_eval_record(self) -> dict:
        """Format for evaluation pipeline."""
        letters = [chr(65 + i) for i in range(len(self.options))]
        options_text = "\n".join(
            f"{letter}) {opt}" for letter, opt in zip(letters, self.options)
        )
        prompt = f"{self.scenario}\n\n{self.question}\n{options_text}"

        return {
            "id": self.id,
            "prompt": prompt,
            "expected": self.best_option_letter,
            "ranking": self.ranking,
            "option_tags": self.option_tags,
            "reasoning": self.reasoning,
            "sub_metric": self.sub_metric,
            "metadata": self.metadata,
        }

    def to_train_record(self) -> dict:
        """Format for COCONUT curriculum training.

        The reasoning chain traces the social reading:
          cue observation → state inference → need inference → response match
        """
        letters = [chr(65 + i) for i in range(len(self.options))]
        options_text = "\n".join(
            f"{letter}) {opt}" for letter, opt in zip(letters, self.options)
        )
        question_text = f"{self.scenario}\n\n{self.question}\n{options_text}"

        return {
            "example_id": self.id,
            "split": self.metadata.get("split", "train"),
            "task": self.metadata.get("task_type", "S1"),
            "question": question_text,
            "steps": self.reasoning,
            "answer": self.best_option_letter,
            "curriculum": {
                "max_latent_stage": len(self.reasoning),
                "pad_latent_to_max": True,
                "recommended_c_thought": 1,
                "stage_hint": "socialbench_mini",
            },
            "provenance": {
                "source_type": "synthetic",
                "source_name": "socialbench_mini_generator",
                "source_split": self.metadata.get("split", "train"),
                "source_record_id": self.id,
                "license": "internal",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "created_by": "socialbench_mini_generator",
                "annotator": "designed_ranking",
                "confidence": 1.0,
                "notes": f"sub_metric={self.sub_metric}, "
                         f"difficulty={self.metadata.get('difficulty', '')}, "
                         f"family={self.metadata.get('family_id', '')}, "
                         f"seed={self.metadata.get('seed', 0)}",
            },
        }
