import os

from pypdf import PdfReader

import chromadb

from langchain.text_splitter import RecursiveCharacterTextSplitter

from google import genai

from src.config import (
    GEMINI_API_KEY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHROMA_DB_DIR,
)

class LocalRAGPipeline:

    def __init__(self):

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name="support_kb"
        )

    def get_embedding(self, text):

        response = self.client.models.embed_content(
            model="text-embedding-004",
            contents=text
        )

        return response.embeddings[0].values

    def read_file(self, file_path):

        if file_path.endswith(".pdf"):

            reader = PdfReader(file_path)

            text = ""

            for page in reader.pages:

                extracted = page.extract_text()

                if extracted:
                    text += extracted + "\n"

            return text

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            return f.read()

    def ingest_documents(self, folder_path):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        files = os.listdir(folder_path)

        for filename in files:

            full_path = os.path.join(
                folder_path,
                filename
            )

            if not os.path.isfile(full_path):
                continue

            try:

                text = self.read_file(full_path)

                chunks = splitter.split_text(text)

                for idx, chunk in enumerate(chunks):

                    embedding = self.get_embedding(chunk)

                    self.collection.add(
                        ids=[
                            f"{filename}_{idx}"
                        ],
                        embeddings=[
                            embedding
                        ],
                        documents=[
                            chunk
                        ],
                        metadatas=[
                            {
                                "source": filename,
                                "chunk_index": idx
                            }
                        ]
                    )

            except Exception as e:

                print(
                    f"Failed {filename}: {e}"
                )

    def retrieve_context(
        self,
        query,
        top_k=3
    ):

        query_embedding = self.get_embedding(
            query
        )

        results = self.collection.query(
            query_embeddings=[
                query_embedding
            ],
            n_results=top_k
        )

        output = []

        if not results["documents"]:
            return output

        for i in range(
            len(results["documents"][0])
        ):

            distance = (
                results["distances"][0][i]
                if "distances" in results
                else 0
            )

            output.append(
                {
                    "text":
                    results["documents"][0][i],

                    "source":
                    results["metadatas"][0][i]["source"],

                    "score":
                    1 - distance
                }
            )

        return output