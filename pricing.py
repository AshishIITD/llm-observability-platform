"""Token cost calculator for all major LLM providers."""

# Cost per 1M tokens (input, output) in USD — updated June 2026
PRICING = {
    # OpenAI
    "gpt-4o":               (2.50,  10.00),
    "gpt-4o-mini":          (0.15,   0.60),
    "gpt-4-turbo":          (10.00, 30.00),
    "gpt-3.5-turbo":        (0.50,   1.50),
    "o1":                   (15.00, 60.00),
    "o1-mini":              (3.00,  12.00),
    # Anthropic
    "claude-opus-4-6":      (15.00, 75.00),
    "claude-sonnet-4-6":    (3.00,  15.00),
    "claude-haiku-4-5":     (0.80,   4.00),
    # Google
    "gemini-1.5-pro":       (3.50,  10.50),
    "gemini-1.5-flash":     (0.075,  0.30),
    # Meta (via API)
    "llama-3.1-70b":        (0.52,   0.75),
    "llama-3.1-8b":         (0.18,   0.18),
    # Mistral
    "mistral-large":        (4.00,  12.00),
    "mistral-7b":           (0.25,   0.25),
}


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculate USD cost for a given model and token counts."""
    model_key = model.lower().strip()
    # Fuzzy match
    for key in PRICING:
        if key == model_key:
            input_price, output_price = PRICING[key]
            cost = (prompt_tokens / 1_000_000) * input_price + (completion_tokens / 1_000_000) * output_price
            return round(cost, 8)
    # Fuzzy match (partial)
    for key in PRICING:
        if key in model_key or model_key in key:
            input_price, output_price = PRICING[key]
            cost = (prompt_tokens / 1_000_000) * input_price + (completion_tokens / 1_000_000) * output_price
            return round(cost, 8)
    # Unknown model: use gpt-4o-mini as conservative estimate
    input_price, output_price = PRICING["gpt-4o-mini"]
    return round((prompt_tokens / 1_000_000) * input_price + (completion_tokens / 1_000_000) * output_price, 8)


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Estimate token count using tiktoken."""
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~4 chars per token
        return len(text) // 4
