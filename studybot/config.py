import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    telegram_token: str
    ai_api_key: str
    ai_model: str = "gpt-4o-mini"
    ai_base_url: str | None = None
    data_dir: Path = Path("data")
    max_file_mb: int = 20
    allowed_user_ids: set[int] = field(default_factory=set)
    admin_user_ids: set[int] = field(default_factory=set)
    daily_ai_limit: int = 30
    max_files_per_user: int = 10

    @property
    def db_path(self) -> Path:
        return self.data_dir / "study_bot.db"

    @classmethod
    def from_env(cls) -> "Settings":
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        # Tolerate values pasted with surrounding text or line breaks:
        # extract the token itself and drop all whitespace from the key.
        raw_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        match = re.search(r"\d{5,}:[A-Za-z0-9_-]{20,}", raw_token)
        token = match.group(0) if match else "".join(raw_token.split())
        api_key = "".join(os.getenv("AI_API_KEY", "").split())
        if not token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is missing. Copy .env.example to .env and fill it in.")
        if not api_key:
            raise RuntimeError("AI_API_KEY is missing. Copy .env.example to .env and fill it in.")

        def parse_ids(name: str) -> set[int]:
            ids = set()
            for part in os.getenv(name, "").split(","):
                part = part.strip()
                if part:
                    ids.add(int(part))
            return ids

        allowed = parse_ids("ALLOWED_USER_IDS")

        return cls(
            telegram_token=token,
            ai_api_key=api_key,
            ai_model="".join(os.getenv("AI_MODEL", "gpt-4o-mini").split()) or "gpt-4o-mini",
            ai_base_url="".join(os.getenv("AI_BASE_URL", "").split()) or None,
            data_dir=Path(os.getenv("DATA_DIR", "data").strip() or "data"),
            max_file_mb=int(os.getenv("MAX_FILE_MB", "20")),
            allowed_user_ids=allowed,
            admin_user_ids=parse_ids("ADMIN_USER_IDS"),
            daily_ai_limit=int(os.getenv("DAILY_AI_LIMIT", "30")),
            max_files_per_user=int(os.getenv("MAX_FILES_PER_USER", "10")),
        )
