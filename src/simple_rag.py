import yaml
from pathlib import Path 
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


with open(Path("../configurations.yaml"), "r") as f:
    config = yaml.safe_load(f)

def ingest_pdf(doc_path):
    "Ingest a pdf document"
    if Path(doc_path).exists():
        loader = UnstructuredPDFLoader(file_path=doc_path)
        data = loader.load()
        return data
    else:
        raise FileNotFoundError(f"The file at '{doc_path}' was not found")

def split_documents(documents):
    "split docs into smaller chunks"
    text_splitter = RecursiveCharacterTextSplitter(    
                                        chunk_size = 800, 
                                        chunk_overlap = 200)
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_db(chunks):
    "Create a vector database from document chunks."
    ollama.pull(config['embedding_model'])

    vector_db = Chroma.from_documents(
        documents = chunks,
        embedding = OllamaEmbeddings(model=config['embedding_model']),
        collection_name = config['vector_store_name']
    )
    return vector_db

def create_retriever(vector_db, llm):
    "Create a multiquery retriever."

    query_prompt = PromptTemplate(
        input_variables = ["question"],
        template = (config['query_prompt'] + 
                    "original question: {question}")
    )

    retriever = MultiQueryRetriever.from_llm(
        vector_db.as_retriever(), llm, prompt = query_prompt
    )
    return retriever

def create_chain(retriever, llm):
    template = """
    Answer the question based only on the following context: {context} 
    Question: {question}
    """

    prompt = ChatPromptTemplate.from_template(template=template)

    chain = (
        {"context":retriever, "question": RunnablePassthrough()} |
        prompt |
        llm |
        StrOutputParser()
    )
    return chain


def main():

    data = ingest_pdf(doc_path = Path(config['doc_path'])/config['doc_name'])

    chunks = split_documents(data)
    
    vector_db = create_vector_db(chunks = chunks)
    
    llm = ChatOllama(model = config['model_name'])
    
    retriever = create_retriever(vector_db = vector_db, 
                                llm = llm)
    
    chain = create_chain(retriever=retriever, llm = llm)

    while True:

        question = input("User: ")

        if question in ["exit", "quit"]:
            break

        else:
            res = chain.invoke(input = question)
            print("AI response: ")
            print(res)

if __name__ == "__main__":
    main()
