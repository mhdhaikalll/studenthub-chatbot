"""Test environment guard.

`app.settings.Settings` reads `.env` by design, which is right for the service and
wrong for tests: a developer's local `.env` (budget overrides, a real provider or a
real key) must never change a test outcome.

`Settings` resolves its dotenv path from `CHATBOT_ENV_FILE`, so pointing that at a
path which does not exist makes every test-built Settings read no file at all. This
runs at import time, before any fixture or module constructs Settings.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ["CHATBOT_ENV_FILE"] = str(Path(__file__).parent / ".no-dotenv-for-tests")
