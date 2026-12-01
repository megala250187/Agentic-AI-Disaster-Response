"""Typed application configuration with Chennai urban flood defaults."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DisasterResponseAI"
    app_env: Literal["development", "test", "production"] = "development"
    debug: bool = False

    # Default sample region: Chennai, Tamil Nadu, India (UTM Zone 44N)
    default_region_name: str = "Chennai, Tamil Nadu, India"
    default_scenario: str = "urban_flood"
    region_center_lat: float = Field(default=13.0827, ge=-90.0, le=90.0)
    region_center_lon: float = Field(default=80.2707, ge=-180.0, le=180.0)
    region_min_lat: float = Field(default=12.85, ge=-90.0, le=90.0)
    region_max_lat: float = Field(default=13.25, ge=-90.0, le=90.0)
    region_min_lon: float = Field(default=80.05, ge=-180.0, le=180.0)
    region_max_lon: float = Field(default=80.35, ge=-180.0, le=180.0)
    region_utm_epsg: str = "EPSG:32644"

    # Embedded SQLite WAL database
    database_url: str = "sqlite+aiosqlite:///./data/disaster_response.db"

    # Security & JWT auth
    jwt_secret_key: str = Field(
        default="dev-only-insecure-secret-change-in-production-32b",
        min_length=32,
    )
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=1, le=1440)

    # Future Phase 1: NavIC hardware / simulator configuration
    navic_source: Literal["signed_json_sim", "nmea_serial", "nmea_udp"] = "signed_json_sim"
    navic_hmac_secret: str = Field(
        default="dev-only-navic-hmac-secret-change-me",
        min_length=16,
    )

    # Future Phase 4: Gemini API + deterministic fallback configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Phase 1: Image ingestion & lightweight YOLO detection
    max_upload_size_mb: int = Field(default=10, ge=1, le=50)
    max_image_dimension_px: int = Field(default=8192, ge=256, le=20000)
    yolo_model_name: str = "yolov8n.pt"
    yolo_confidence_threshold: float = Field(default=0.25, ge=0.05, le=0.95)
    vision_demo_mode_fallback: bool = True

    # Video, NavIC telemetry & GIS settings
    max_video_size_mb: int = Field(default=50, ge=1, le=200)
    video_sample_fps: float = Field(default=1.0, ge=0.2, le=5.0)
    video_max_frames: int = Field(default=6, ge=1, le=30)
    navic_replay_window_seconds: int = Field(default=300, ge=10, le=3600)
    osm_cache_path: str = "data/osm_cache/chennai_flood_graph.graphml"

    @model_validator(mode="after")
    def validate_region_bounds(self) -> "Settings":
        """Ensure configured region bounding box is valid and encloses the center."""
        if self.region_min_lat >= self.region_max_lat:
            raise ValueError("region_min_lat must be strictly less than region_max_lat")
        if self.region_min_lon >= self.region_max_lon:
            raise ValueError("region_min_lon must be strictly less than region_max_lon")
        if not (self.region_min_lat <= self.region_center_lat <= self.region_max_lat):
            raise ValueError("region_center_lat must fall within configured region bounds")
        if not (self.region_min_lon <= self.region_center_lon <= self.region_max_lon):
            raise ValueError("region_center_lon must fall within configured region bounds")
        if self.app_env == "production" and "dev-only" in self.jwt_secret_key:
            raise ValueError("jwt_secret_key must be overridden in production")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
