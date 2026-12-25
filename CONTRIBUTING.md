# Contributing to gpu-router

Thanks for your interest in improving `gpu-router`!

## Local Setup

```bash
git clone https://github.com/roman10899/gpu-router.git
cd gpu-router
uv tool install --editable .
```

## Running Tests

```bash
python tests/test_router.py
```

The test suite requires no network access, no GPU, and no Kaggle/Colab credentials.
CI automatically verifies Linux, macOS, and Windows across Python 3.11–3.13.

## Guidelines

- Keep `src/gpu_router/` cross-platform (use `platform_utils.py` instead of raw `fcntl`, `pkill`, or `os.chmod`).
- Never commit API keys, `kaggle.json`, `credentials.json`, or personal usernames.
- Keep the TUI fast: never perform synchronous HTTP or subprocess calls on the main UI thread.
- Keep `src/gpu_router/remote/kaggle_server.py` strictly stdlib-only so Kaggle cold starts require zero `pip install` time.
