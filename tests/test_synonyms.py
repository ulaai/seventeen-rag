from langchain_ollama import ChatOllama

# load LLM
llm = ChatOllama(model="llama3.2:1b")

# Test if the model understands basic English
test_questions = [
    "Complete: I wear, you wear, he ______",
    "What's the difference between 'wear' and 'wears'?",
    "Which is correct: 'he wear glasses' or 'he wears glasses'?",
    "Simple present tense: I ____, you ____, he ____ (wear)"
]

for q in test_questions:
    response = llm.invoke(q)
    print(f"Q: {q}")
    print(f"A: {response.content}\n")
