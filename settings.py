from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    data_dir: str = "./data"
    title: str = "Hi-CService"

    # Precomputed dataset statistics (written once, read by the API and jobs).
    stats_dir: str = "./stats"
    # Normalization results, one directory per normalization id.
    normalization_dir: str = "./normalizations"
    # Whole-genome normalization jobs are CPU bound; keep this small.
    normalization_workers: int = 1

    class Config:
        env_file = ".env"
