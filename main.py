# build a simple chatbot with langgraph

from langgraph.graph import StateGraph, START,END
from typing import TypedDict,Annotated
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage,HumanMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

llm = ChatOllama(model="qwen3:8b")

class ChatbotState(TypedDict):
    chatbot_message: Annotated[list[BaseMessage],add_messages]

def chat_node(state: ChatbotState):

    message = state['chatbot_message']

    response = llm.invoke(f"Answer the below user query: {message}")
    
    return {'chatbot_message':[response]}


checkpointer = MemorySaver()
graph = StateGraph(ChatbotState)

graph.add_node("chat_node",chat_node)
graph.add_edge(START,"chat_node")
graph.add_edge("chat_node",END)

workflow = graph.compile(checkpointer=checkpointer)
# response = workflow.invoke({'chatbot_message':[HumanMessage("who are you?")]})
# print(response['chatbot_message'][-1].content)

thread_id = 1

while True:
    user_input = input("Enter you message")

    if user_input.strip().lower() in ['bye','exit','quit']:
        break

    config = {'configurable':{'thread_id':thread_id}}
    response = workflow.invoke({'chatbot_message':[HumanMessage(user_input)]},config = config)
    print("AI: ",response['chatbot_message'][-1].content)


# response = llm.invoke("how are you feeling today.answer in single line")
# print(response.content)