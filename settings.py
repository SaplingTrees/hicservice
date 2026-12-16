from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    data_dir: str = "./data"
    temp_data_dir: str = "./tempData"
    store_dir: str = "./store"
    title: str = "Hi-CService"
    use_storage: bool = False
    allow_uploads: bool = True

    max_upload_mb: int = 9192
    max_filename_length: int = 128
    allowed_origins: str = ""
    # zlib level for the binary matrix responses. Matrix payloads are tens of megabytes and
    # are decompressed by the browser while they arrive, so a low level is deliberate: level
    # 1 is many times faster than the default 9 for a modest difference in size.
    gzip_level: int = 1
    # Graph layouts and 3D reconstructions run on background worker threads so the HTTP
    # request that asked for one returns immediately. One worker is the default because a
    # reconstruction already keeps many cores busy through numpy/BLAS; raise this only if
    # the machine has cores to spare and multiple users compute at once.
    job_workers: int = 1
    # How long a finished job's result stays available for polling clients before it is
    # dropped from memory and the computation (if not cached on disk) has to be repeated.
    job_ttl_seconds: int = 3600

    @field_validator("max_upload_mb", "max_filename_length", "job_workers", "job_ttl_seconds")
    @classmethod
    def reject_unusable_limits(cls, value: int) -> int:
        # Zero or less would refuse every file, and a negative limit would do so with a message
        # about the file being over a limit of minus two million bytes.
        if value <= 0:
            raise ValueError("has to be a positive number")
        return value

    @field_validator("gzip_level")
    @classmethod
    def reject_invalid_gzip_level(cls, value: int) -> int:
        if value < 0 or value > 9:
            raise ValueError("has to be between 0 and 9")
        return value

    @property
    def allowed_origin_patterns(self) -> list[str]:
        """The ALLOWED_ORIGINS setting split into the list the upload check compares against."""
        return [pattern.strip().lower() for pattern in self.allowed_origins.split(",") if pattern.strip()]

    class Config:
        env_file = ".env"
