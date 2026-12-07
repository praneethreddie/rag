from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    chroma_persist_dir: str = "./chroma_db"
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    chunk_size: int = 900
    chunk_overlap: int = 120
    top_k: int = 4

    class Config:
        env_file = ".env"


settings = Settings()