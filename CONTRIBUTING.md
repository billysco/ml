# Contributing to Embedding Finetuning Platform

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to the project.

## Development Setup

See the main README.md for setup instructions.

## Code Style

### Rust

- Follow standard Rust conventions (use `cargo fmt` and `cargo clippy`)
- Write doc comments for public APIs
- Keep functions focused and modular
- Use meaningful variable names
- Add unit tests for business logic

### TypeScript/React

- Use TypeScript strict mode
- Follow React best practices (hooks, functional components)
- Use TailwindCSS for styling (avoid custom CSS when possible)
- Write descriptive component names
- Keep components small and reusable

## Testing

All contributions should include appropriate tests:

- **Rust**: Add unit tests in the same file or in `tests/` directories
- **Frontend**: Add component tests and integration tests

Run tests before submitting:
```bash
cargo test
cd frontend && npm test
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and linters
5. Commit with clear messages
6. Push to your fork
7. Open a Pull Request

### PR Guidelines

- Provide a clear description of the changes
- Reference any related issues
- Ensure CI passes
- Update documentation if needed
- Add tests for new features

## Code Review

All PRs require review before merging. Reviews focus on:

- Correctness and testing
- Code quality and maintainability
- Performance implications
- Documentation completeness

## Questions?

Open an issue for questions or discussions!

