from pathlib import Path


def load_skill(skill_path: str | Path) -> str:
    path = Path(skill_path)
    if not path.exists():
        raise FileNotFoundError(f"Skill file not found: {path}")
    return path.read_text(encoding="utf-8")