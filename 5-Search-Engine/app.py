import streamlit as st
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_community.utilities import (
    ArxivAPIWrapper,
    WikipediaAPIWrapper
)

from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchRun
)

from langchain_community.callbacks import StreamlitCallbackHandler

from langchain_classic.agents import (
    AgentExecutor,
    create_tool_calling_agent
)

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import HumanMessage, AIMessage


# Load environment variables
load_dotenv()


# --------------------------------------------------
# 1. Create Search Tools
# --------------------------------------------------

arxiv_wrapper = ArxivAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=200
)

arxiv = ArxivQueryRun(
    api_wrapper=arxiv_wrapper
)


api_wrapper = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=200
)

wiki = WikipediaQueryRun(
    api_wrapper=api_wrapper
)


search = DuckDuckGoSearchRun(
    name="Search"
)


tools = [search, arxiv, wiki]


# --------------------------------------------------
# 2. Streamlit UI
# --------------------------------------------------

st.title("🔎 LangChain - Chat with Search")

st.write(
    "Ask questions and get answers using web search, "
    "Arxiv and Wikipedia."
)


# --------------------------------------------------
# 3. Sidebar Settings
# --------------------------------------------------

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    value=os.getenv("GROQ_API_KEY", ""),
    type="password"
)


# --------------------------------------------------
# 4. Initialize Chat History
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hi, I'm a chatbot who can search the web. How can I help you?"
        }
    ]


# Display previous messages

for msg in st.session_state.messages:

    st.chat_message(msg["role"]).write(msg["content"])


# --------------------------------------------------
# 5. Chat Input
# --------------------------------------------------

prompt = st.chat_input(
    placeholder="What is machine learning?"
)


if prompt:

    if not api_key:

        st.error("Please enter your Groq API key in the sidebar.")

        st.stop()


    # Display and store user message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    st.chat_message("user").write(prompt)


    # --------------------------------------------------
    # 6. Initialize Groq LLM
    # --------------------------------------------------

    llm = ChatGroq(
        groq_api_key=api_key,
        model="openai/gpt-oss-120b",
        temperature=0,
        streaming=True
    )


    # --------------------------------------------------
    # 7. Create Agent Prompt
    # --------------------------------------------------

    prompt_template = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a helpful AI assistant.

            You can use the following tools:
            1. Search - Search the internet.
            2. Arxiv - Search research papers.
            3. Wikipedia - Search Wikipedia.

            Use the tools whenever external information is needed.

            If the question is general and does not require
            external information, answer directly.

            Give clear and understandable answers.
            """
        ),

        MessagesPlaceholder(
            variable_name="chat_history",
            optional=True
        ),

        ("human", "{input}"),

        MessagesPlaceholder(
            variable_name="agent_scratchpad"
        )

    ])


    # --------------------------------------------------
    # 8. Create Tool Calling Agent
    # --------------------------------------------------

    agent = create_tool_calling_agent(
        llm,
        tools,
        prompt_template
    )


    # --------------------------------------------------
    # 9. Create Agent Executor
    # --------------------------------------------------

    search_agent = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )


    # --------------------------------------------------
    # 10. Prepare Chat History
    # --------------------------------------------------

    chat_history = []

    for msg in st.session_state.messages[:-1]:

        if msg["role"] == "user":

            chat_history.append(
                HumanMessage(content=msg["content"])
            )

        elif msg["role"] == "assistant":

            chat_history.append(
                AIMessage(content=msg["content"])
            )


    # --------------------------------------------------
    # 11. Run Agent and Display Response
    # --------------------------------------------------

    with st.chat_message("assistant"):

        st_cb = StreamlitCallbackHandler(
            st.container(),
            expand_new_thoughts=False
        )

        try:

            response = search_agent.invoke(
                {
                    "input": prompt,
                    "chat_history": chat_history
                },
                config={
                    "callbacks": [st_cb]
                }
            )

            answer = response["output"]

            st.write(answer)


            # Save assistant response

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )


        except Exception as e:

            st.error("Something went wrong while running the agent.")

            with st.expander("Error details"):
                st.exception(e)

