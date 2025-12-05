from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from main import agent
from vector import retriever

app = FastAPI(title="Seventeen RAG API")

class QueryRequest(BaseModel):
    question: str
    user_id: str = "1"

class QueryResponse(BaseModel):
    answer: str
    source_documents: list

@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        config = {"configurable": {"thread_id": request.user_id}}

        response = agent.invoke({"messages":[{"role": "user", "content": request.question}]})

        answer = response['messages'][-1].content if 'messages' in response else str(response)

        docs = retriever.invoke(request.question)
        sources = [doc.page_content for doc in docs[:3]]

        return QueryResponse(answer=answer, source_documents=sources)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "Seventeen RAG"}
