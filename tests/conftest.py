import pytest


@pytest.fixture(autouse=True)
def outside_any_claude_session(monkeypatch):
    """Tests run inside Claude Code sessions too, whose id would otherwise pick the screen state file."""
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
