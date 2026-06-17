# core_logic.py
import os
import chromadb
from groq import Groq
from dotenv import load_dotenv

# Force environment variables to load BEFORE the Groq client initializes
load_dotenv()

# Initialize the Groq client securely
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def execute_rag_pipeline(user_query, collection, query_vector=None):
    """
    Main RAG pipeline function that retrieves context from a dynamic ChromaDB 
    collection and uses the Groq API to generate an accurate response.
    """
    try:
        if query_vector is not None:
            results = collection.query(
                query_embeddings=[query_vector], 
                n_results=8
            )
        else:
            results = collection.query(
                query_texts=[user_query], 
                n_results=8
            )
            
        retrieved_chunks = results.get('documents', [[]])[0]
        context = "\n\n".join(retrieved_chunks)
        
    except Exception as db_error:
        return f"Database retrieval error: {str(db_error)}"
    
    system_instruction = (
        "You are an advanced multilingual AI assistant specialized in analyzing uploaded documents. "
        "Analyze the provided context thoroughly and answer the user's question clearly, accurately, and comprehensively. "
        "Strictly base your answer ONLY on the provided context. If the context does not contain the answer, "
        "state that the information is not available in the document.\n"
        "MATCH THE LANGUAGE OF THE USER'S QUERY PERFECTLY (e.g., if they ask in Tamil, respond in fluent Tamil).\n"
        "CRITICAL GUARDRAIL: Do not repeat sentences, do not copy the prompt structure, and do not fall into an infinite loop. Keep your language natural and moving forward."
    )
    
    formatted_user_query = f"Context:\n{context}\n\nQuestion: {user_query}"
    
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": formatted_user_query}
            ],
            temperature=0.4
        )
        return response.choices[0].message.content
        
    except Exception as api_error:
        return f"Groq API engine error: {str(api_error)}"