import dspy


def init_dspy():
    lm = dspy.LM(
        model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
        max_tokens=1024,  # Increased for longer SQL queries
        temperature=0.1,
    )

    # Use ChatAdapter instead of JSONAdapter for more reliable parsing
    dspy.settings.configure(lm=lm, adapter=dspy.ChatAdapter())
