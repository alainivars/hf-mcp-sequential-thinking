from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
    ValidationInfo,
)
from typing import Optional, ClassVar

from src.sequential_thinking.settings import settings


class SynthesisResult(BaseModel):
    """Structured output of the Synthesizer: the full response plus a summary.

    Produced by the Synthesizer's single LLM call via PydanticAI structured
    output, so ``low_size_context`` responses can return ``short_summary``
    without an extra call or a truncation heuristic.
    """

    full: str = Field(
        ...,
        description=(
            "The complete synthesized response for the thought, including "
            "actionable guidance for the next thinking step."
        ),
    )
    short_summary: str = Field(
        ...,
        description=(
            "A 2-3 sentence distillation of 'full', suitable for a "
            "low-context response or a result-file summary line."
        ),
    )


class ThoughtData(BaseModel):
    """
    Represents the data structure for a single thought within the sequential
    thinking process. Serves as the input schema for the 'sequentialthinking' tool.
    """

    thought: str = Field(
        ...,
        description="Content of the current thought or step. Should be specific enough to imply the desired action (e.g., 'Analyze X', 'Critique Y', 'Plan Z', 'Research A').",
        min_length=1,
    )
    thought_number: int = Field(
        ..., description="Sequence number of this thought (starting from 1).", ge=1
    )
    total_thoughts: int = Field(
        ...,
        description="Estimated total number of thoughts required for the entire process.",
        ge=1,  # Basic positive check; minimum value is enforced by validator.
    )
    next_thought_needed: bool = Field(
        ..., description="Indicates if another thought step is expected after this one."
    )
    is_revision: bool = Field(
        False, description="Flags if this thought revises a previous one."
    )
    revises_thought: Optional[int] = Field(
        None,
        description="The 'thought_number' being revised, required if is_revision is True.",
        ge=1,
    )
    branch_from_thought: Optional[int] = Field(
        None,
        description="The 'thought_number' from which this thought initiates a branch.",
        ge=1,
    )
    branch_id: Optional[str] = Field(
        None,
        description="A unique identifier for the branch, required if branch_from_thought is set.",
    )
    needs_more_thoughts: bool = Field(
        False,
        description="Flags if more thoughts are needed beyond the current 'total_thoughts' estimate.",
    )
    output_path: Optional[str] = Field(
        default=None,
        description=(
            "Absolute path of the result file written for this thought when "
            "low_size_context mode was used; None otherwise. Set by the "
            "server after the artifact write, not by the caller."
        ),
    )

    # Pydantic model configuration
    model_config = ConfigDict(
        validate_assignment=True,
        extra="forbid",
        frozen=True,  # Thoughts are immutable once validated.
        arbitrary_types_allowed=True,
        json_schema_extra={
            "examples": [
                {
                    "thought": "Analyze the core assumptions of the previous step.",
                    "thought_number": 2,
                    "total_thoughts": 5,  # Example reflects minimum
                    "next_thought_needed": True,
                    "is_revision": False,
                    "revises_thought": None,
                    "branch_from_thought": None,
                    "branch_id": None,
                    "needs_more_thoughts": False,
                    "output_path": None,
                },
                {
                    "thought": "Critique the proposed solution for potential biases.",
                    "thought_number": 4,
                    "total_thoughts": 5,  # Example reflects minimum
                    "next_thought_needed": True,
                    "is_revision": False,
                    "revises_thought": None,
                    "branch_from_thought": None,
                    "branch_id": None,
                    "needs_more_thoughts": False,
                    "output_path": None,
                },
            ]
        },
    )

    # --- Validators ---
    MIN_TOTAL_THOUGHTS: ClassVar[int] = (
        5  # Class constant for minimum required total thoughts.
    )

    @field_validator("total_thoughts")
    @classmethod
    def validate_total_thoughts_minimum(cls, v: int) -> int:
        """Ensures 'total_thoughts' meets the defined minimum requirement."""
        if v < cls.MIN_TOTAL_THOUGHTS:
            settings.logger_team.info(
                f"Input total_thoughts ({v}) is below suggested minimum {cls.MIN_TOTAL_THOUGHTS}. "
                f"Adjusting to {cls.MIN_TOTAL_THOUGHTS}."
            )
            return cls.MIN_TOTAL_THOUGHTS
        return v

    @field_validator("revises_thought")
    @classmethod
    def validate_revises_thought(
        cls, v: Optional[int], info: ValidationInfo
    ) -> Optional[int]:
        """Validates 'revises_thought' logic."""
        is_revision = info.data.get("is_revision", False)
        if v is not None and not is_revision:
            raise ValueError("revises_thought can only be set when is_revision is True")
        # Ensure the revised thought number is valid and precedes the current thought
        if (
            v is not None
            and "thought_number" in info.data
            and v >= info.data["thought_number"]
        ):
            raise ValueError("revises_thought must be less than thought_number")
        return v

    @field_validator("branch_id")
    @classmethod
    def validate_branch_id(
        cls, v: Optional[str], info: ValidationInfo
    ) -> Optional[str]:
        """Validates 'branch_id' logic."""
        branch_from_thought = info.data.get("branch_from_thought")
        if v is not None and branch_from_thought is None:
            raise ValueError(
                "branch_id can only be set when branch_from_thought is set"
            )
        return v

    @model_validator(mode="after")
    def validate_thought_numbers(self) -> "ThoughtData":
        """Performs model-level validation on thought numbering."""
        # Allow thought_number > total_thoughts for dynamic adjustment downstream.
        # revises_thought validation is handled by its field_validator.
        if (
            self.branch_from_thought is not None
            and self.branch_from_thought >= self.thought_number
        ):
            raise ValueError("branch_from_thought must be less than thought_number")
        # Check for self.thought_number <= self.total_thoughts removed;
        # allows dynamic extension before needs_more_thoughts logic applies.
        # Minimum total_thoughts is handled by its own validator.
        return self
