# Contributing Guidelines

Thank you for your interest in contributing to the Industrial IoT Predictive Maintenance Platform.

This project aims to develop a maintainable, scalable and reliable predictive-maintenance system using industrial sensor data, event streaming, machine learning and cloud infrastructure.

## Development Environment

Requirements:

- Python 3.11+
- uv
- Git
- Docker Desktop
- Docker Compose

Install project dependencies:

```powershell
uv sync --all-groups
```

## Development Workflow

1. Create a feature branch from the latest `main` branch.
2. Implement changes in the appropriate module.
3. Add or update unit tests.
4. Run formatting, linting and type checks.
5. Run the relevant test suite.
6. Submit a pull request with a clear description.

Example:

```powershell
git checkout main
git pull origin main
git checkout -b feature/your-feature-name
```

## Code Quality Standards

Before submitting changes, run:

```powershell
uv run ruff format .
uv run ruff check .
uv run mypy src/iot_predictive_maintenance
uv run pytest tests/unit -v
```

All checks should pass before submitting a pull request.

## Testing Guidelines

- Add unit tests for new functionality.
- Add integration tests for interactions between services.
- Test invalid inputs and failure scenarios.
- Avoid relying on live external services in unit tests.
- Do not use real credentials or production secrets in tests.

## Architecture Guidelines

- Keep application modules separated by responsibility.
- Use clear type annotations.
- Follow consistent logging and exception-handling practices.
- Validate sensor events before processing.
- Design streaming components to handle retries and duplicate events.
- Keep configuration separate from application logic.
- Document architectural decisions when introducing significant changes.

## Pull Requests

Every pull request should include:

- Purpose of the change.
- Summary of implementation.
- Testing performed.
- Relevant screenshots or logs, if applicable.
- Known limitations or follow-up work.

## Security

Never commit credentials, private keys, passwords or sensitive operational data.

Refer to `SECURITY.md` for vulnerability reporting instructions.

Thank you for contributing!