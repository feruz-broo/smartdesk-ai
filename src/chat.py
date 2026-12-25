"""Step 4: chat logic for the Streamlit app.

No Streamlit here, so it is easy to test. app.py only draws what this returns.

For now every question is answered on its own: the chat history is shown on
screen but not sent to the model. Memory between turns comes with LangGraph.
"""

from collections.abc import Callable

from openai import OpenAIError
from pydantic import BaseModel

from src.answer import Answer, answer_question


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    citations: list[str] = []
    cost_usd: float = 0.0
    error: bool = False


def reply_to(question: str, ask: Callable[[str], Answer] = answer_question) -> ChatMessage:
    """Answer one question. Errors become a chat message, not a crash."""
    try:
        answer = ask(question)
    except RuntimeError as error:  # our own messages, e.g. "DEEPSEEK_API_KEY is empty"
        return ChatMessage(role="assistant", content=f"Cannot answer: {error}", error=True)
    except OpenAIError as error:  # show only the error type: provider text may echo request data
        return ChatMessage(
            role="assistant",
            content=f"Cannot answer: DeepSeek error ({type(error).__name__}). Try again later.",
            error=True,
        )
    return ChatMessage(
        role="assistant",
        content=answer.text,
        citations=answer.citations,
        cost_usd=answer.cost_usd,
    )


def total_cost(messages: list[ChatMessage]) -> float:
    return sum(message.cost_usd for message in messages)


def count_questions(messages: list[ChatMessage]) -> int:
    return sum(1 for message in messages if message.role == "user")
