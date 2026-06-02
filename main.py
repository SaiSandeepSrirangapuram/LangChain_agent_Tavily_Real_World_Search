from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Import the Google GenAI chat model instead of OpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by the agent"""
    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )

# Initialize Gemini (gemini-1.5-pro is recommended for tool calling and structured outputs)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

tools = [TavilySearch()]

# Create the agent using the Gemini LLM
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-course!")
    # NEW CODE
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details?"
                )
            ]
        }
    )
    
    # Extract the clean Pydantic object
    final_output = result["structured_response"]
    
    # Print it nicely
    print("\n" + "="*50)
    print("🤖 AGENT ANSWER:")
    print("="*50)
    print(final_output.answer)
    
    print("\n🔗 SOURCES:")
    for source in final_output.sources:
        print(f"- {source.url}")


if __name__ == "__main__":
    main()