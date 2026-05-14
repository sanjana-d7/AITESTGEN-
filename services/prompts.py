"""Shared instructions so T5 and Qwen emit a parseable layout."""

# Kept short on purpose: Flan-T5-small truncates long inputs (~512 tokens). Put markers up front.
OUTPUT_FORMAT = """You are a QA engineer. Output plain text only (no markdown fences).

Your reply MUST include these exact lines: TEST_CASE_START, TEST_CASE_END, DESCRIPTION_START, DESCRIPTION_END.

If the USER STORY contains multiple distinct stories (several "As a ..." goals or clearly separate scenarios), you MUST output one TEST_CASE_START...TEST_CASE_END block per story, with IDs TC-01, TC-02, TC-03, ... in order. Do not stop after the first story.

Use this shape (repeat TEST_CASE_START...TEST_CASE_END for more cases):

TEST_CASE_START
ID: TC-01
TITLE: short name
PRECONDITIONS: None
STEPS:
- first step
- second step
EXPECTED: what should happen
TEST_CASE_END

DESCRIPTION_START
TITLE: suite title
SUMMARY: 2-4 sentences on what the tests validate together.
DESCRIPTION_END

USER STORY:
"""


def story_prompt(user_story: str) -> str:
    """Build the full user message for generation."""
    return OUTPUT_FORMAT + (user_story or "").strip() + "\n"


def story_prompt_t5(user_story: str) -> str:
    """Compact, Flan-T5-friendly prompt. Small seq2seq models paraphrase long 'As a…' text unless the task is blunt."""
    story = (user_story or "").strip()
    # ~512 token encoder cap — keep story bounded so instructions stay visible
    if len(story) > 1400:
        story = story[:1400] + "\n[… story truncated for model input …]\n"
    return (
        "Task: Write black-box QA test cases and one suite description.\n"
        "Rules: Do NOT repeat, summarize, or paraphrase the story. "
        "The very first line of your answer must be exactly: TEST_CASE_START\n"
        "If the story lists several 'As a ...' lines, write one TEST_CASE block per line (TC-01, TC-02, ...).\n"
        "Use lines: ID: TITLE: PRECONDITIONS: STEPS: (bullets with -) EXPECTED: "
        "TEST_CASE_END DESCRIPTION_START TITLE: SUMMARY: DESCRIPTION_END.\n\n"
        "USER STORY:\n"
        f"{story}\n\n"
        "YOUR OUTPUT (tests only, start with TEST_CASE_START):\n"
    )
