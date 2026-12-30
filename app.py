"""SmartDesk AI chat. UI only: the logic is in src/chat.py and src/graph/.

Run from the project root:
    streamlit run app.py

A knowledge question is two model calls (find the intent, answer), three if the query
had to be rewritten: usually about $0.001. The router chooses the model (src/router.py).
"""

import time

import streamlit as st

from src import access, chat, config, health
from src.chat import ChatMessage, count_questions, total_cost

st.set_page_config(page_title="SmartDesk AI", page_icon="🛠️")
st.secrets.load_if_toml_exists()  # online the keys come from Streamlit Secrets, not from .env


def sign_in() -> None:
    """Nothing below runs, and nothing is paid, until the visitor is let in."""
    mode = access.access_mode()
    if mode == "open" or st.session_state.get("allowed"):
        return
    st.title("SmartDesk AI")
    if mode == "closed":
        st.error(
            "The demo is not set up yet: the owner has to set APP_PASSWORD "
            f"(at least {config.APP_PASSWORD_MIN_CHARS} characters)."
        )
        st.stop()
    with st.form("sign_in"):
        typed = st.text_input("Demo password", type="password", max_chars=200)
        sent = st.form_submit_button("Open the demo")
    if sent and access.password_ok(typed):
        st.session_state.allowed = True
        st.rerun()
    if sent:
        time.sleep(config.WRONG_PASSWORD_PAUSE_SECONDS)  # guessing becomes slow
        st.error("Wrong password.")
    st.stop()


sign_in()


@st.cache_resource
def service() -> chat.ChatService:
    return chat.open_service()  # one graph for all; chats are kept apart by thread_id


# session_state survives reruns and belongs to one browser tab, so every user
# has their own user_id and thread_id. A page reload starts as a new user.
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.user_id = chat.new_id()
    st.session_state.thread_id = chat.new_id()


def new_chat() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = chat.new_id()


def decide(key: str, approve: bool) -> None:
    reply = service().decide(
        st.session_state.thread_id,
        st.session_state.user_id,
        key,
        approve,
        details=st.session_state.get(f"details-{key}", ""),
    )
    st.session_state.messages.append(reply)


def show(message: ChatMessage) -> None:
    with st.chat_message(message.role):
        if message.error:
            st.error(message.content)
        else:
            st.markdown(message.content)
        if draft := message.ticket_draft:
            with st.container(border=True):
                st.text(f"Subject: {draft['subject']}")
                st.text(f"Category: {draft['category']}   Priority: {draft['priority']}")
                st.text(draft["description"])
        for source in message.sources:
            with st.expander(f"📄 {source.title} · {source.citation_id}"):
                if source.section and source.section != source.title:
                    st.caption(f"Section: {source.section}")
                st.text(source.excerpt)  # plain text: a document must not draw links or pictures
        if message.details:
            with st.expander("Details"):
                st.text(message.details)


st.title("SmartDesk AI")
st.caption("IT helpdesk assistant. Answers come only from the company knowledge base.")
st.caption(
    "Demo with made-up data. Chats and tickets are deleted when the app restarts. "
    "Do not write real passwords or personal data."
)

for message in st.session_state.messages:
    show(message)

last = st.session_state.messages[-1] if st.session_state.messages else None
waiting = last is not None and last.ticket_draft is not None
if waiting:
    if last.ticket_question:
        st.text_input(  # optional: Approve works without it
            f"{last.ticket_question} (optional, never write a password)",
            key=f"details-{last.idempotency_key}",
            max_chars=config.TICKET_DETAILS_MAX_CHARS,
        )
    left, right = st.columns(2)
    left.button(
        "Approve", key="approve", type="primary", on_click=decide, args=(last.idempotency_key, True)
    )
    right.button("Reject", key="reject", on_click=decide, args=(last.idempotency_key, False))

question = st.chat_input(
    "Approve or reject the draft first" if waiting else "Describe your IT problem",
    max_chars=config.CHAT_MAX_QUESTION_CHARS,
    disabled=waiting,
)
if question and question.strip():
    user_message = ChatMessage(role="user", content=question.strip())
    st.session_state.messages.append(user_message)
    show(user_message)

    writing = st.empty()  # the answer while it is written; the finished one replaces it
    with writing.chat_message("assistant"), st.spinner("Working on it..."):
        live = chat.LiveText(st.empty().markdown)
        reply = service().ask(
            st.session_state.thread_id,
            st.session_state.user_id,
            user_message.content,
            on_text=live.show,
        )
        st.session_state.messages.append(reply)
        live.finish()
    writing.empty()
    if reply.ticket_draft:
        st.rerun()  # draw the buttons and lock the input
    show(reply)

# The sidebar is drawn last, so the numbers already include the new answer.
with st.sidebar:
    st.button("New chat", key="new_chat", on_click=new_chat, type="primary", icon="➕")
    st.caption(f"Questions in this chat: {count_questions(st.session_state.messages)}")
    st.caption(f"Model cost in this chat: <= ${total_cost(st.session_state.messages):.5f}")
    st.caption("The assistant remembers this chat: the last messages and a summary of older ones.")
    used = service().limits.used_share() if service().limits else 0.0
    if used >= config.LIMIT_WARNING_SHARE:
        st.warning(f"{used:.0%} of the daily limit of the demo is used.")
    if st.button("Check services", key="check_services"):
        for result in health.check_services():
            state = f"ok, {result.latency_seconds:.1f} s" if result.ok else result.problem
            st.caption(f"{'✅' if result.ok else '⚪'} {result.provider}: {state}")
