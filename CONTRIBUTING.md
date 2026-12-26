# Contributing to gpubindr

Thanks for your interest in improving `gpubindr`!

## Local Setup

```bash
git clone https://github.com/roman10899/gpubindr.git
cd gpubindr
uv tool install --editable .
```

## Running Tests

```bash
python tests/test_router.py
```

The test suite requires no network access, no GPU, and no Kaggle/Colab credentials.

## Guidelines

- Keep `src/gpubindr/` cross-platform (use `platform_utils.py` instead of raw `fcntl`, `pkill`, or `os.chmod`).
- Never commit API keys, `kaggle.json`, `credentials.json`, or personal usernames.
- Keep the TUI fast: never perform synchronous HTTP or subprocess calls on the main UI thread.
- Keep `src/gpubindr/remote/kaggle_server.py` strictly stdlib-only so Kaggle cold starts require zero `pip install` time.
