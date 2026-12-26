## Summary

<!-- Briefly describe what changed and why. -->

## Checklist

- [ ] Tests pass (`uv run --no-project --with-editable . python tests/test_router.py`)
- [ ] Cross-platform helpers used (`platform_utils.py`: no raw `fcntl`, `pkill`, `os.chmod`, or `DETACHED_PROCESS`)
- [ ] Remote scripts in `src/gpu_router/remote/` keep LF line endings
- [ ] No credentials, tokens, or personal usernames committed
