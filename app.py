import streamlit as st
import chromadb
from openai import OpenAI
import PyPDF2
import os
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=OPENAI_API_KEY)

chroma_client = chromadb.Client()

st.set_page_config(page_title="PDF Q&A Bot", page_icon="📚", layout="wide")

def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks

def create_vector_store(chunks, collection_name="pdf_collection"):
    try:
        chroma_client.delete_collection(collection_name)
    except:
        pass
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name="text-embedding-3-small"
    )
    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=openai_ef
    )    
    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    
    return collection

def get_answer(question, collection, context_chunks=3):
    results = collection.query(
        query_texts=[question],
        n_results=context_chunks
    )
    
    context = "\n\n".join(results['documents'][0])
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context. If the answer cannot be found in the context, say so."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nPlease answer the question based on the context provided."}
    ]
    
    response = client.chat.completions.create(
        model="gpt-5-nano",
        messages=messages)
    
    return response.choices[0].message.content

st.title("📚 PDF Q&A Bot")
st.markdown("Upload a PDF and ask questions about its content!")

uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if "processed" not in st.session_state:
    st.session_state.processed = False
if "collection" not in st.session_state:
    st.session_state.collection = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if uploaded_file is not None:
    if not st.session_state.processed:
        with st.spinner("Processing PDF..."):
            try:
                text = extract_text_from_pdf(uploaded_file)                
                chunks = chunk_text(text)
                
                st.session_state.collection = create_vector_store(chunks)
                st.session_state.processed = True
                
                st.success(f"PDF processed! Found {len(chunks)} text chunks.")
            except Exception as e:
                st.error(f"Error processing PDF: {str(e)}")
                st.info("Make sure the OPENAI_API_KEY is set correctly.")
    
    st.markdown("---")
    st.subheader("Ask Questions")
    
    for i, (q, a) in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)
    
    question = st.chat_input("Ask a question about the PDF...")
    
    if question:
        with st.chat_message("user"):
            st.write(question)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = get_answer(question, st.session_state.collection)
                    st.write(answer)
                    st.session_state.chat_history.append((question, answer))
                except Exception as e:
                    st.error(f"Error getting answer: {str(e)}")
else:
    st.info("Please upload a PDF file to get started.")
    
if st.session_state.processed:
    if st.sidebar.button("Clear and Upload New PDF"):
        st.session_state.processed = False
        st.session_state.collection = None
        st.session_state.chat_history = []
        st.rerun()
