"""Global settings for ChronosTutor."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class TimeConfig:
    """Time-related runtime settings."""

    total_time_budget_seconds: int = 1800


@dataclass(frozen=True)
class PacingThresholdConfig:
    """Mode switch thresholds from project requirements."""

    accelerated_time_progress: float = 0.5
    accelerated_mastery_max: float = 0.3

    remedial_time_progress_max: float = 0.5
    remedial_mastery_max: float = 0.2

    wrap_up_time_progress: float = 0.8
    wrap_up_mastery_max: float = 0.5


@dataclass(frozen=True)
class BKTConfig:
    """Initial Bayesian Knowledge Tracing parameters."""

    guess_prob: float = 0.2
    slip_prob: float = 0.1
    learn_rate: float = 0.3
    alpha: float = 0.7


@dataclass(frozen=True)
class LLMConfig:
    """LLM runtime configuration for sub-agents."""

    api_key: str = os.getenv("OPENAI_API_KEY", "")
    base_url: str = os.getenv(
        "OPENAI_BASE_URL",
        "https://llm-center.ali.modelbest.cn/llm/v1/chat/completions",
    )
    model_name: str = os.getenv("MODEL_NAME", "deepseek-v4-flash")
    timeout_seconds: int = int(os.getenv("OPENAI_TIMEOUT_SECONDS", "60"))


TIME_CONFIG = TimeConfig()
PACING_THRESHOLDS = PacingThresholdConfig()
BKT_CONFIG = BKTConfig()
LLM_CONFIG = LLMConfig()
