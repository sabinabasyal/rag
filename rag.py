#!/Users/basyal/Desktop/projects/PythonProject/.venv/bin/python3
from chromadb.utils import embedding_functions
import ollama
import chromadb
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(SCRIPT_DIR, "chroma")

raw_text = """
John Smith was born in New York in 1985. He studied computer science at MIT from 2003 to 2007.
After graduation, he worked at Google for 5 years as a software engineer.
In 2012, John moved to San Francisco and started his own company called TechVision.
The company focused on artificial intelligence and machine learning solutions.
TechVision grew rapidly and by 2015 had over 100 employees. The company's main product
was an AI-powered customer service chatbot that could handle complex queries.
In 2018, John decided to sell TechVision to Amazon for $500 million. After the acquisition,
he became the VP of AI Research at Amazon, where he currently leads a team of 50 researchers.
John is married to Sarah Chen, whom he met at MIT. They have two children, Emma and Lucas.
The family lives in Seattle, Washington, where John commutes to Amazon's headquarters daily.
"""

chat_bot = ollama.Client(host="http://localhost:11434")

# Using absolute path to ensure database is found
client = chromadb.PersistentClient(path=CHROMA_PATH)

# Clear old data so we get a fresh answer
try:
    client.delete_collection(name="info")
except:
    pass

ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text", url="http://localhost:11434/api/embeddings"
)

collection = client.get_or_create_collection(
    name="info",
    embedding_function=ollama_ef,
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=20, separators=["\n"]
)

chunks = text_splitter.split_text(raw_text)

print("🚀 Initializing RAG System...")
for i, chunk in enumerate(chunks):
    collection.add(
        documents=[chunk], ids=[f"chunk_{i}"], metadatas=[{"chunk_index": i}]
    )

query = "What company did John Smith start and who did he sell it to for how much?"

print(f"🔍 Querying: '{query}'")
# Increased to 5 so it gets enough context to know John is John Smith
results = collection.query(query_texts=[query], n_results=5)

retrieved_docs = results['documents'][0]
context = "\n\n".join(retrieved_docs)


prompt = f"""You are a helpful assistant. Answer the question based on the context provided. Use the information in the context to form your answer. If context does not have enough information just say "I don't know"

Context: {context}

Question: {query}

Answer:"""

print("🧠 Thinking...")
response = chat_bot.generate(
        model="llama3.2:3b",
        prompt=prompt,
        options={
            "temperature": 0.1
        }
    )

answer = response['response']

print(f"\n🤖 AI ANSWER: \n{answer}")
