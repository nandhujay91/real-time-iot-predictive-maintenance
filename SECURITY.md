# Security Policy

## Supported Versions

Security updates are provided for the latest actively maintained version of this project.

| Version | Supported |
|---|---|
| Latest development version | Yes |
| Older versions | No |

## Reporting a Vulnerability

If you discover a security vulnerability, please report it privately through GitHub's private vulnerability reporting feature, if enabled for this repository.

Please do not disclose security vulnerabilities through public GitHub issues.

Include the following information in your report:

- Description of the vulnerability.
- Steps to reproduce the issue.
- Potential impact.
- Relevant logs or screenshots, with sensitive information removed.
- Suggested mitigation, if available.

## Security Practices

This project follows these security principles:

- Store credentials and secrets in environment variables.
- Never commit `.env` files, API keys, passwords or private certificates.
- Use `.env.example` with placeholder values.
- Validate and sanitize incoming sensor data.
- Apply authentication and authorization to application interfaces.
- Use least-privilege permissions for services and infrastructure.
- Keep dependencies and container images updated.
- Avoid exposing internal infrastructure services publicly without appropriate protection.

## Scope

Security considerations include:

- MQTT communication and broker configuration.
- Kafka event ingestion and processing.
- PostgreSQL database access.
- FastAPI endpoints.
- ML model artifacts and deployment.
- Docker infrastructure and cloud deployment.

Thank you for helping improve the security of this project.