import os
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Obtiene la ruta absoluta del directorio donde se encuentra el script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define las rutas relativas al directorio del script
doc_folder = os.path.join(script_dir, "doc")
db_path = os.path.join(script_dir, "chroma_db")
collection_name = "professional_conversation"

# Asegura que el directorio de la base de datos exista
os.makedirs(db_path, exist_ok=True)

print(f"Document folder path: {doc_folder}")
print(f"Database path: {db_path}")

# Inicializa el cliente de ChromaDB para almacenamiento persistente
client = chromadb.PersistentClient(path=db_path)

# Obtiene o crea la colección
print(f"Accessing or creating collection: {collection_name}")
collection = client.get_or_create_collection(name=collection_name)

# Comprueba si la carpeta de documentos existe
if not os.path.isdir(doc_folder):
    print(f"Error: The document folder was not found at {doc_folder}")
else:
    # Procesa cada archivo en la carpeta de documentos
    for filename in os.listdir(doc_folder):
        file_path = os.path.join(doc_folder, filename)

        # Procesa solo archivos PDF
        if os.path.isfile(file_path) and filename.lower().endswith(".pdf"):
            print(f"Processing file: {filename}...")

            # Carga el documento PDF
            loader = PyPDFLoader(file_path)
            documents = loader.load()

            # Divide el documento en trozos más pequeños para un mejor procesamiento
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
            docs = text_splitter.split_documents(documents)

            # Prepara los datos para ChromaDB
            doc_contents = [doc.page_content for doc in docs]
            # Asegura que los metadatos sean un diccionario con claves de cadena y tipos básicos
            metadatas = [{k: str(v) for k, v in doc.metadata.items()} for doc in docs]
            ids = [f"{filename}-{i}" for i in range(len(docs))]

            # Añade los trozos del documento a la colección
            collection.add(
                documents=doc_contents,
                metadatas=metadatas, #pyright: ignore
                ids=ids
            )
            print(f"Finished processing {filename}. Added {len(docs)} chunks to the collection.")

    print("\nAll documents have been processed and stored in ChromaDB.")
    # Muestra el número total de elementos en la colección
    print(f"Total items in collection '{collection_name}': {collection.count()}")
