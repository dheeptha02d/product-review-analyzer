
from pathlib import Path


# Locate the prompts directory
PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_system_prompt(version):

    prompt_file = PROMPT_DIR / f"{version}.txt"

    if not prompt_file.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {prompt_file}"
        )

    return prompt_file.read_text(encoding="utf-8")


def build_user_prompt(review):

    return f"""
Analyze the following customer review.

Customer review:
{review}
"""
