import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
def load_documents(docs_path:"docs"):
    """Load all text files from the docs directory"""
    print(f"Loading documents from directory: {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The specified directory does not exist: {docs_path} please check the path and try again.")

    loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
    )

    documents = loader.load()

    if len (documents) == 0:
        raise FileNotFoundError(f"No documents found in the directory: {docs_path}")


    for i, doc in enumerate(documents[:4]):
        print(f"\n document {i+1}:")
        print(f" source: {doc.metadata['source']}")
        print(f" Source: {doc.metadata['source']}")
        print(f"content preview: {doc.page_content[:100]}...")
        print(f" metadata: {doc.metadata}")

    return documents

def split_documents(documents,chunk_size=800, chunk_overlap=200):
    """Split the documents into smaller chunks"""
    print(f"Splitting documents into chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    chunks = text_splitter.split_documents(documents)

    if chunks :

        for i, chunk in enumerate(chunks[:4]):
            print(f"\n-----Chunk {i+1}-----")
            print(f" source : {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(f" metadata: {chunk.metadata}")
            print(chunk.page_content)
            print("--" + 50*"-")

        if len(chunks) > 4:
            print(f"\n... and {len(chunks) - 4} more chunks.")

    return chunks

def create_vector(chunks, persist_directory="chroma_db"):
    """Create and persist chromeDB vector store"""
    print(f"Creating and persisting ChromaDB vector store...")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    print("---- Creating vector store -----")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )        
    print("--- Finished creating vector store ---")

    print(f"Vectore store created and saved to{persist_directory}")
    return vectorstore

def main():
    print("Main function")

    # step 1 load the file eh
    documents = load_documents(docs_path="docs")
    # step 2 chunk the files you ah
    chunks = split_documents(documents)
    vectorstore = create_vector(chunks)


if __name__ == "__main__":
    main()



