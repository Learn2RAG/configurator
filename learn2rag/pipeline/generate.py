from typing import Any, AsyncGenerator, Sequence
import logging
from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from qdrant_client.http.models import ScoredPoint
from .chat import ASSISTANT_ROLES, Message
from .llm import create_chat_model_from_env as get_llm
from .judges import judge_answer_relevance

logger = logging.getLogger(__name__)

context_template ="""
-----
Source: {source}
Content:
{content}
"""

DEFAULT_HISTORY_LENGTH = 5
'''Number of previous answers used if `history_length` is not configured'''


def select_history(history: Sequence[Message], opt_config: dict[str, Any]) -> list[BaseMessage]:
    """
    Turns the conversation history into messages for the prompt.

    Only the last `history_length` answers are kept, together with the questions they
    belong to, because how much history a model can handle depends on the model.
    Roles other than user and assistant are dropped: a client must not be able to
    inject system instructions through the history.
    """
    history_length = opt_config.get("history_length", DEFAULT_HISTORY_LENGTH)
    if history_length <= 0:
        return []

    answers = 0
    start = len(history)
    for index in range(len(history) - 1, -1, -1):
        if history[index].role in ASSISTANT_ROLES:
            if answers == history_length:
                break
            answers += 1
        start = index

    messages: list[BaseMessage] = []
    for message in history[start:]:
        if message.role in ASSISTANT_ROLES:
            messages.append(AIMessage(content=message.content))
        elif message.role == 'user':
            messages.append(HumanMessage(content=message.content))
        else:
            logger.debug("Dropped a history message with role %r", message.role)

    logger.info(
        "history_selected messages=%d of=%d answers=%d history_length=%s",
        len(messages),
        len(history),
        answers,
        history_length,
    )
    return messages


def build_prompt(opt_config: dict[str, Any]) -> ChatPromptTemplate:
    system_message = SystemMessagePromptTemplate.from_template(opt_config["prompt"])
    user_message = HumanMessagePromptTemplate.from_template("{question}")
    # The history is inserted as messages instead of a template, so that braces
    # in earlier answers are not mistaken for template placeholders.
    return ChatPromptTemplate.from_messages([system_message, MessagesPlaceholder('history'), user_message])


def build_context(search_results: Sequence[ScoredPoint]) -> str:
    return "\n\n".join([
        context_template.format(source=result.payload['source'], content=result.payload['content'])
        for result in search_results if result.payload
    ])


async def generate(query: str, search_results: Sequence[ScoredPoint], opt_config: dict[str, Any], history: Sequence[Message] = ()) -> Any:
    llm = get_llm()
    assert llm is not None
    if hasattr(search_results, "points"):
        search_results = search_results.points
    context = build_context(search_results)

    chain = build_prompt(opt_config) | llm
    answer = (await chain.ainvoke({
            "context": context,
            "question": query,
            "history": select_history(history, opt_config),
        })).content
    if opt_config.get("answer_relevance_judge", False):  #Answer relevance judge
        assert isinstance(answer, str)
        answer_relevance_score = await judge_answer_relevance(
            question = query,
            answer = answer,
        )
        logging.info("Answer relevance score: %s", answer_relevance_score)
        if answer_relevance_score < opt_config["judge_threshold"]:
            logging.info("Retrying answer relevance")
            answer = (await chain.ainvoke({
                "context": context,
                "question": query,
                "history": select_history(history, opt_config),
            })).content
            assert isinstance(answer, str)
    return answer


async def generate_stream(query: str, search_results: list[ScoredPoint], opt_config: dict[str, Any], history: Sequence[Message] = ()) -> AsyncGenerator[str, None]:
    llm = get_llm()
    assert llm is not None

    if hasattr(search_results, "points"):
        search_results = search_results.points
    context = build_context(search_results)

    messages = build_prompt(opt_config).format_messages(
        context=context,
        question=query,
        history=select_history(history, opt_config),
    )

    async for chunk in llm.astream(messages):
        text_chunk = chunk.text() if hasattr(chunk, 'text') else chunk.content
        if isinstance(text_chunk, str) and text_chunk:
            yield text_chunk
