from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# read the CSV file
df = pd.read_csv("x.csv")
print(df.head(1))

embedding = OllamaEmbeddings(model="llama3.2:1b")

db_loc = "chroma_db"
add_doc = not os.path.exists(db_loc)

if add_doc:
	documents = []
	for i, row in df.iterrows():
		doc = Document(
			page_content = row["question"] + " " + row["answer"],
			metadata={"rating": i}
			)
		documents.append(doc)

# initialize chroma vector store
# run locally with data persistence
vector_store = Chroma(
	collection_name = "qna",
	embedding_function = embedding,
	persist_directory = db_loc
	)
if add_doc:
	vector_store.add_documents(documents=documents)

# initialize retriever
retriever = vector_store.as_retriever(
		search_kwargs = {"k":10} # retrieve top k results
	)

# print("Testing vector store...")
# test_results = vector_store.similarity_search("seventeen", k=3)
# print(f"Found {len(test_results)} documents for test query")
# for i, doc in enumerate(test_results):
#     print(f"Doc {i}: {doc.page_content}")