# app.py
import os
import time
import tempfile
from typing import Optional

import streamlit as st

# ---- LangChain core ----
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory, CombinedMemory, VectorStoreRetrieverMemory
from langchain.prompts import PromptTemplate

# ---- OpenAI LLM + embeddings ----
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ---- Vector store (local persistent) ----
from langchain_community.vectorstores import Chroma

# ---- Whisper (optional, guarded import) ----
_HAS_WHISPER = True
try:
    import whisper  # noqa: F401
except Exception:
    _HAS_WHISPER = False


# ==========================
# Streamlit App
# ==========================
st.set_page_config(page_title="🧠 AI Agent with Memory (Chroma only)", layout="centered")
st.title("🧠 Custom AI Agent with Memory (ChromaDB)")

with st.sidebar:
    st.subheader("Settings")

    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="Paste your key (starts with sk-). Required for chat and embeddings."
    )
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    session_id = st.text_input(
        "Session ID",
        value="default-session",
        help="Use different IDs to keep separate memories."
    )

    temperature = st.slider("Creativity (temperature)", 0.0, 1.2, 0.6, 0.1)

    model_name = st.selectbox(
        "Model",
        # Feel free to change defaults if your account lacks access to some models
        ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo"],
        index=0,
        help="Pick based on your cost/latency preferences."
    )

    st.markdown("---")
    chroma_dir = st.text_input(
        "Chroma persist directory",
        value="./.memory_chroma",
        help="Local folder where long-term memory is stored."
    )

    st.caption("Tip: change Session ID to isolate conversations (each gets its own memory collection).")


# ==========================
# Prompt + Builders
# ==========================
PROMPT_TEMPLATE = """You are a helpful, concise assistant that remembers important details.
Use both the recent chat history and the retrieved long-term memory to answer.

Chat history:
{history}

Relevant long-term memory:
{relevant_memories}

User: {input}
Assistant:"""

def _build_chain(
    session_id: str,
    model: str,
    temperature: float,
    chroma_dir: str,
) -> ConversationChain:
    """
    Builds a ConversationChain with:
      - Short-term buffer memory of the dialog
      - Long-term semantic memory via Chroma (persistent)
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set. Add it in the sidebar.")

    # LLM
    llm = ChatOpenAI(model=model, temperature=temperature)

    # Short-term memory (recent turns)
    short_term = ConversationBufferMemory(memory_key="history", return_messages=True)

    # Long-term semantic memory using Chroma
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma(
        collection_name=f"lc_mem_{session_id}",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    long_term = VectorStoreRetrieverMemory(
        retriever=retriever,
        memory_key="relevant_memories",
        return_messages=False
    )

    # Combine memories
    memory = CombinedMemory(memories=[short_term, long_term])

    chain = ConversationChain(
        llm=llm,
        memory=memory,
        prompt=PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["history", "relevant_memories", "input"]
        ),
        verbose=False,
    )

    # Hook: after each turn, store a compact summary so future retrieval works better
    def _save_turn(inputs, outputs):
        try:
            txt = f"User: {inputs.get('input','')}\nAssistant: {outputs.get('text','')}"
            if txt.strip():
                vectorstore.add_texts([txt])
                vectorstore.persist()
        except Exception:
            # Never fail the UI on memory save
            pass

    chain._save_turn_hook = _save_turn  # type: ignore[attr-defined]
    return chain


@st.cache_resource(show_spinner=False)
def _get_chain_cached(session_id: str, model: str, temperature: float, chroma_dir: str):
    return _build_chain(session_id, model, temperature, chroma_dir)


@st.cache_resource(show_spinner=False)
def _get_whisper_model():
    if not _HAS_WHISPER:
        raise RuntimeError("Whisper not installed. Run: pip install whisper  (and install ffmpeg).")
    # "base" is a good default; change to "small"/"medium"/"large" for accuracy vs. speed
    return whisper.load_model("base")


def _transcribe_audio(file_bytes: bytes) -> str:
    if not _HAS_WHISPER:
        raise RuntimeError("Voice mode unavailable: whisper is not installed.")
    import whisper  # local import to avoid linter issues
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        path = tmp.name
    model = _get_whisper_model()
    result = model.transcribe(path)
    return result.get("text", "").strip()


# ==========================
# Chat UI
# ==========================
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"|"assistant", "content": str}, ...]

# Show chat so far
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Input mode selector
voice_supported = _HAS_WHISPER
mode = st.radio(
    "Input mode",
    ["Text", "Voice"] if voice_supported else ["Text"],
    horizontal=True
)

user_text: Optional[str] = None
if mode == "Text":
    user_text = st.chat_input("Type your message")
else:
    audio = st.file_uploader("Upload audio (wav/mp3/m4a)", type=["wav", "mp3", "m4a"])
    if audio and st.button("Transcribe & send"):
        with st.spinner("Transcribing..."):
            try:
                user_text = _transcribe_audio(audio.read())
                if not user_text:
                    st.warning("No speech detected in the audio.")
            except Exception as e:
                st.error(f"Voice transcription error: {e}")

# Handle a new user turn
if user_text:
    if not api_key:
        st.warning("Add your OpenAI API key in the sidebar.")
        st.stop()

    # Append user message to UI
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Get (or build) chain
    try:
        chain = _get_chain_cached(session_id, model_name, temperature, chroma_dir)
    except Exception as e:
        with st.chat_message("assistant"):
            st.error(f"Setup error: {e}")
        st.stop()

    # Run LLM
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            start = time.time()
            output = chain.predict(input=user_text)
            # Persist a compact summary into vector memory
            if hasattr(chain, "_save_turn_hook"):
                chain._save_turn_hook({"input": user_text}, {"text": output})  # type: ignore[attr-defined]
            elapsed = time.time() - start

            placeholder.markdown(output)
            st.caption(f"Response time: {elapsed:.1f}s")
            st.session_state.messages.append({"role": "assistant", "content": output})

        except Exception as e:
            placeholder.error(f"Generation error: {e}")

st.markdown("---")
st.caption(
    "This app stores long-term memory locally using ChromaDB (in the folder you set). "
    "Use different Session IDs to isolate memories for different users or topics."
)
