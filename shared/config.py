from pydantic_settings import BaseSettings
from typing import List
import json


class Settings(BaseSettings):
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    debug: bool = False

    model_weights_path: str = "model_service/checkpoints/acne_model_best.pth"
    confidence_threshold: float = 0.30

    skin_type_model_weights_path: str = "model_service/checkpoints/skin_type_model_best.pth"

    skin_issues_model_weights_path: str = "model_service/checkpoints/skin_issues_model_best.pth"

    skin_conditions_model_weights_path: str = "model_service/checkpoints/skin_conditions_model_best.pth"
    skin_conditions_threshold: float = 0.50

    storage_backend: str = "json"
    storage_path: str = "storage"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "cara"

    cors_origins: str = '["http://localhost:3000"]'

    @property
    def cors_origins_list(self) -> List[str]:
        return json.loads(self.cors_origins)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        protected_namespaces = ("settings_",)


settings = Settings()
