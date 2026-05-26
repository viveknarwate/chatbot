import streamlit as st
from dotenv import load_dotenv
import os
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)

# Load environment
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")

if not api_key:
    st.error("MISTRAL_API_KEY not set in environment.")
    st.stop()

# Initialize model
model = ChatMistralAI(
    model="mistral-small",
    temperature=0.9,
    api_key=api_key,
)

# Page setup
st.title("Mistral Chatbot")
st.write("Choose a personality and chat with the bot.")

# Chat type selector
chat_type_name = st.radio(
    "Select chatbot personality:",
    ["Love", "Angry", "Sad", "Neutral"],
    horizontal=True,
)

# Map to system message
chat_type_prompts = {
    "Love": "You are a loving bot, always kind and warm.",
    "Angry": "You are an angry bot, a bit rude and sarcastic.",
    "Sad": "You are a sad bot, gentle and melancholic.",
    "Neutral": "You are a neutral bot, calm and balanced.",
}
system_prompt = chat_type_prompts[chat_type_name]

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = [SystemMessage(content=system_prompt)]

# Display chat history
for msg in st.session_state.messages:
    if isinstance(msg, SystemMessage):
        continue  # don’t show system message
    role = "Human" if isinstance(msg, HumanMessage) else "Bot"
    st.chat_message(role).write(msg.content)

# Input at the bottom
if user_input := st.chat_input("You:"):
    st.session_state.messages.append(HumanMessage(content=user_input))

    response = model.invoke(st.session_state.messages)
    st.session_state.messages.append(AIMessage(content=response.content))

    # Re‑run once to flush the AI message