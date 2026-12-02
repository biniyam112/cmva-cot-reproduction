"""Fixed prompts shared by every condition (agents, baselines). Changing these invalidates cached generations."""

AGENT_SYSTEM = (
    "You are a friendly conversational partner. "
    "Reply to the user's message in one or two short sentences."
)


def chat_prompt(tok, question: str, system: str = AGENT_SYSTEM) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # Qwen3: CoT only ever comes from our own conditions
    )
