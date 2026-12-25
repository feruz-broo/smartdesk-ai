"""SmartDesk AI chat (Step 4). UI only: the logic is in src/chat.py.

Run from the project root:
    streamlit run app.py

Each question is one paid DeepSeek call, or two if it had to be rewritten
(about $0.001 or less).
"""

import streamlit as st

from src import config
from src.chat import ChatMessage, count_questions, reply_to, total_cost

st.set_page_config(page_title="SmartDesk AI", page_icon="🛠️")

# History lives only in this browser session: a page reload or "New chat" clears it.
if "messages" not in st.session_state:
    st.session_state.messages = []


def new_chat() -> None:
    st.session_state.messages = []


def show(message: ChatMessage) -> None:
    with st.chat_message(message.role):
        if message.error:
            st.error(message.content)
        else:
            st.markdown(message.content)
        if message.citations:
            st.caption("Sources: " + ", ".join(message.citations))


st.title("SmartDesk AI")
st.caption("IT helpdesk assistant. Answers come only from the company knowledge base.")

for message in st.session_state.messages:
    show(message)

question = st.chat_input("Describe your IT problem", max_chars=config.CHAT_MAX_QUESTION_CHARS)
if question and question.strip():
    user_message = ChatMessage(role="user", content=question.strip())
    st.session_state.messages.append(user_message)
    show(user_message)

    with st.spinner("Searching the knowledge base..."):
        reply = reply_to(user_message.content)
    st.session_state.messages.append(reply)
    show(reply)

# The sidebar is drawn last, so the numbers already include the new answer.
with st.sidebar:
    st.button("New chat", on_click=new_chat, type="primary", icon="➕")
    st.caption(f"Questions in this chat: {count_questions(st.session_state.messages)}")
    st.caption(f"DeepSeek cost in this chat: <= ${total_cost(st.session_state.messages):.5f}")
    st.caption("Each question is answered on its own: earlier messages are not sent yet.")
