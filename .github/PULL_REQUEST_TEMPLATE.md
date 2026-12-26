## Summary

<!-- Briefly describe what changed and why. -->

## Checklist

- [ ] Tests pass (`uv run --no-project --with-editable . --with pytest pytest -v`)
- [ ] Cross-platform helpers used (`platform_utils.py`: no raw `fcntl`, `pkill`, `os.chmod`, or `DETACHED_PROCESS`)
- [ ] Remote scripts in `src/gpubindr/remote/` keep LF line endings
- [ ] No credentials, tokens, or personal usernames committed
