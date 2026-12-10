"""Core data structures for problem generation."""

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Problem:
    """A generated reasoning problem with symbolic verification."""
    id: str
    prompt: str                        # Natural-language prompt (question + premises)
    expected: str                      # "True" or "False"
    proof_chain: list[str]             # Ordered reasoning steps
    metadata: dict = field(default_factory=dict)

    # For training data export
    def to_train_record(self) -> dict:
        """Export in train_coconut.py-compatible format.

        Appends an explicit answer-judgment step to the proof chain so the
        model learns the mapping between the derived conclusion and True/False.
        Without this, the model often traces the chain correctly but outputs
        the wrong boolean (e.g., derives "Max is not feisty" then says "### True").
        """
        all_steps = list(self.proof_chain) + [f"The answer is {self.expected}."]

        return {
            "example_id": self.id,
            "split": self.metadata.get("split", "train"),
            "task": self.metadata.get("task_type", self.metadata.get("bench", "convergemini")),
            "question": self.prompt,
            "steps": all_steps,
            "answer": self.expected,
            "curriculum": {
                "max_latent_stage": len(all_steps),
                "pad_latent_to_max": True,
                "recommended_c_thought": 1,
                "stage_hint": "mini_bench_diverse",
            },
            "provenance": {
                "source_type": "synthetic",
                "source_name": "mini_bench_generator",
                "source_split": self.metadata.get("split", "train"),
                "source_record_id": self.id,
                "license": "CC-BY-4.0",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "created_by": "mini_bench_generator",
                "annotator": "symbolic_verifier",
                "confidence": 1.0,
                "notes": f"task_type={self.metadata.get('task_type', '')}, "
                         f"difficulty={self.metadata.get('difficulty', '')}, "
                         f"vocab_family={self.metadata.get('vocab_family', '')}, "
                         f"seed={self.metadata.get('seed', 0)}",
            },
        }

    def to_eval_record(self) -> dict:
        """Export for evaluation."""
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected": self.expected,
            "proof_chain": self.proof_chain,
            "metadata": self.metadata,
        }
