import os


def ask_question(question: str, report) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is not installed. Run: pip install openai"
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it in your environment before using the chatbot."
        )

    client = OpenAI(api_key=api_key)
    prompt = f"""Dataset Cleaning Report:
{report}

User Question:
{question}
"""
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-5"),
        instructions="You are a data cleaning assistant. Answer using the supplied report and do not invent dataset facts.",
        input=prompt,
    )
    return response.output_text
