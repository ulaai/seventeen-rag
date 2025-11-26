from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from vector import retriever

# load LLM
llm = ChatOllama(model="llama3.2:1b")

# define system prompt

template = """
You are a helpful assistant for answering questions about the K-pop group Seventeen.
Use the following context to answer the user's question. The context contains factual information about Seventeen.

Context:
{context}

Question:
{question}

Extract and provide only the factual answer from the context. Do not explain or cite sources.

"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | llm

while True:
	print("\n\n--------------")
	question = input("ask your question\nQuestion:")

	context = retriever.invoke(question)

	result = chain.invoke({"question": question, "context": context})

	print(result.content)
