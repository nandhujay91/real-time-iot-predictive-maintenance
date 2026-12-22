"""Centralised configuration management for the IoT platform."""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from iot_predictive_maintenance.core.exceptions import ConfigurationError


class AppConfig(BaseModel):
    """Application-level settings."""

    name: str
    environment: str = "development"
    debug: bool = False
    timezone: str = "UTC"


class APIConfig(BaseModel):
    """API server settings."""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1)


class MQTTConfig(BaseModel):
    """MQTT broker settings."""

    enabled: bool = True
    host: str = "localhost"
    port: int = Field(default=1883, ge=1, le=65535)
    username: str | None = None
    password: str | None = None
    client_id: str = "iot-predictive-maintenance"
    keepalive: int = Field(default=60, ge=1)
    qos: int = Field(default=1, ge=0, le=2)
    topic: str = "industrial/+/sensors"


class KafkaConfig(BaseModel):
    """Kafka broker and topic settings."""

    enabled: bool = True
    bootstrap_servers: str = "localhost:9092"
    client_id: str = "iot-predictive-maintenance"
    sensor_topic: str = "industrial.sensor.events"
    consumer_group: str = "predictive-maintenance-group"
    auto_offset_reset: str = "latest"


class PostgresConfig(BaseModel):
    """PostgreSQL connection settings."""

    host: str = "localhost"
    port: int = Field(default=5433, ge=1, le=65535)
    database: str = "iot_maintenance"
    username: str = "iot_user"
    password: str | None = None


class StreamingConfig(BaseModel):
    """Event streaming processing settings."""

    batch_size: int = Field(default=100, ge=1)
    poll_timeout_seconds: float = Field(default=1.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    dead_letter_topic: str = "industrial.sensor.events.dlq"


class SecurityConfig(BaseModel):
    """Application security settings."""

    secret_key: str | None = None


class Settings(BaseModel):
    """Complete validated application configuration."""

    model_config = ConfigDict(extra="forbid")

    app: AppConfig
    api: APIConfig = Field(default_factory=APIConfig)
    mqtt: MQTTConfig = Field(default_factory=MQTTConfig)
    kafka: KafkaConfig = Field(default_factory=KafkaConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


def _merge_configs(
    base: dict[str, Any],
    override: dict[str, Any],
) -> dict[str, Any]:
    """Recursively merge configuration dictionaries."""

    result = base.copy()

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_configs(result[key], value)
        else:
            result[key] = value

    return result


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            content = yaml.safe_load(file) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Unable to load configuration file: {path}") from exc

    if not isinstance(content, dict):
        raise ConfigurationError(
            f"Configuration file must contain a YAML mapping: {path}"
        )

    return content


def _apply_environment_overrides(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Apply supported environment variable overrides."""

    environment_mapping = {
        "APP_ENVIRONMENT": ("app", "environment"),
        "APP_DEBUG": ("app", "debug"),
        "MQTT_HOST": ("mqtt", "host"),
        "MQTT_USERNAME": ("mqtt", "username"),
        "MQTT_PASSWORD": ("mqtt", "password"),
        "KAFKA_BOOTSTRAP_SERVERS": ("kafka", "bootstrap_servers"),
        "POSTGRES_HOST": ("postgres", "host"),
        "POSTGRES_PORT": ("postgres", "port"),
        "POSTGRES_DATABASE": ("postgres", "database"),
        "POSTGRES_USERNAME": ("postgres", "username"),
        "POSTGRES_PASSWORD": ("postgres", "password"),
        "SECRET_KEY": ("security", "secret_key"),
    }

    result = config.copy()

    for variable, (section, field) in environment_mapping.items():
        value = os.getenv(variable)

        if value is not None and value != "":
            result.setdefault(section, {})[field] = value

    return result


def load_settings(
    config_dir: Path = Path("configs"),
    environment: str | None = None,
    env_file: Path = Path(".env"),
) -> Settings:
    """Load and validate application settings.

    Priority:
        1. Environment variables
        2. Environment-specific YAML
        3. Base YAML
    """

    load_dotenv(dotenv_path=env_file, override=False)

    base_config = _load_yaml(config_dir / "base.yaml")

    selected_environment = (
        environment
        or os.getenv("APP_ENVIRONMENT")
        or base_config.get("app", {}).get("environment", "development")
    )

    if not isinstance(selected_environment, str):
        raise ConfigurationError("Invalid application environment.")

    environment_file = config_dir / f"{selected_environment}.yaml"

    if environment_file.is_file():
        environment_config = _load_yaml(environment_file)
        config = _merge_configs(base_config, environment_config)
    else:
        config = base_config

    config = _apply_environment_overrides(config)

    try:
        return Settings.model_validate(config)
    except ValidationError as exc:
        raise ConfigurationError(
            f"Application configuration validation failed: {exc}"
        ) from exc
