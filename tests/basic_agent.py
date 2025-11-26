from langchain.agents import create_agent

def get_weather(city: str) -> str:
        """Get weathher for a given city."""
        return f"It's always sunny in {city}!"

agent = create_agent(
        model="ollama3.2:1b",
        tools=[get_weather],
        system_prompt="You are a helpful assistant",
)

# run the agent
agent.invoke({
    "messages": [{"role": "user", "content": "what is the weather in sf"}]
    })


