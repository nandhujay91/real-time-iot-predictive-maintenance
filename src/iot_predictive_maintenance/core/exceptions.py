"""Custom exceptions for the IoT predictive maintenance platform."""


class IoTPredictiveMaintenanceError(Exception):
    """Base exception for the application."""


class ConfigurationError(IoTPredictiveMaintenanceError):
    """Raised when application configuration is invalid."""


class DataValidationError(IoTPredictiveMaintenanceError):
    """Raised when sensor or dataset validation fails."""


class DataIngestionError(IoTPredictiveMaintenanceError):
    """Raised when sensor data ingestion fails."""


class StreamingError(IoTPredictiveMaintenanceError):
    """Raised when event streaming fails."""


class ModelError(IoTPredictiveMaintenanceError):
    """Raised when model loading, training or inference fails."""


class DatabaseError(IoTPredictiveMaintenanceError):
    """Raised when a database operation fails."""
