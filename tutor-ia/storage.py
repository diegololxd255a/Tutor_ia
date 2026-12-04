import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

CONVERSATIONS_DIR = Path("./conversations")
DOCS_SUBDIR = "docs"
DEFAULT_TITLE = "Nueva conversación"
FALLBACK_TITLE = "Nueva consulta"
MAX_TITLE_CHARS = 40


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _conversation_dir(conv_id: str) -> Path:
    return CONVERSATIONS_DIR / Path(conv_id).name


def _chat_file(conv_id: str) -> Path:
    return _conversation_dir(conv_id) / "chat.json"


def _clean_title(text: str) -> str:
    cleaned = re.sub(r"[`*_$#\[\]<>\\]", "", text)
    return " ".join(cleaned.split())[:MAX_TITLE_CHARS]


def _title_from_message(text: str) -> str:
    without_math = re.sub(r"\$\$.*?\$\$|\$.*?\$", "", text, flags=re.DOTALL)
    return _clean_title(without_math) or FALLBACK_TITLE


def _write(conv: dict) -> None:
    path = _chat_file(conv["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(conv, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def load_conversation(conv_id: str) -> dict | None:
    try:
        return json.loads(_chat_file(conv_id).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_conversations() -> list[dict]:
    if not CONVERSATIONS_DIR.is_dir():
        return []
    conversations = []
    for folder in CONVERSATIONS_DIR.iterdir():
        if folder.is_dir():
            conv = load_conversation(folder.name)
            if conv:
                conversations.append(conv)

    recent = sorted(conversations, key=lambda c: c["updated_at"], reverse=True)
    favorites = sorted(
        (c for c in recent if c.get("favorite")),
        key=lambda c: c["title"].casefold(),
    )
    others = [c for c in recent if not c.get("favorite")]
    return favorites + others


def create_conversation() -> dict:
    for conv in list_conversations():
        if not conv["messages"] and not conv.get("documents"):
            return conv
    now = _now()
    conv = {
        "id": uuid.uuid4().hex[:12],
        "title": DEFAULT_TITLE,
        "favorite": False,
        "created_at": now,
        "updated_at": now,
        "documents": [],
        "messages": [],
    }
    _write(conv)
    return conv


def save_image(conv_id: str, data: bytes) -> str:
    name = f"img_{uuid.uuid4().hex[:10]}.jpg"
    folder = _conversation_dir(conv_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return name


def image_path(conv_id: str, name: str) -> Path:
    return _conversation_dir(conv_id) / Path(name).name


def read_image(conv_id: str, name: str) -> bytes | None:
    try:
        return image_path(conv_id, name).read_bytes()
    except OSError:
        return None


def save_document(conv_id: str, name: str, data: bytes) -> Path:
    folder = _conversation_dir(conv_id) / DOCS_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(name).name
    path.write_bytes(data)
    return path


def add_document(conv_id: str, info: dict) -> None:
    conv = load_conversation(conv_id)
    if not conv:
        return
    documents = [d for d in conv.get("documents", []) if d["name"] != info["name"]]
    documents.append(info)
    conv["documents"] = sorted(documents, key=lambda d: d["name"].casefold())
    _write(conv)


def remove_document(conv_id: str, name: str) -> None:
    (_conversation_dir(conv_id) / DOCS_SUBDIR / Path(name).name).unlink(missing_ok=True)
    conv = load_conversation(conv_id)
    if conv:
        conv["documents"] = [d for d in conv.get("documents", []) if d["name"] != name]
        _write(conv)


def append_exchange(conv: dict, user_text: str, user_images: list[str], assistant_text: str) -> None:
    conv["messages"].append({"role": "user", "content": user_text, "images": user_images})
    conv["messages"].append({"role": "assistant", "content": assistant_text, "images": []})
    conv["updated_at"] = _now()
    if conv["title"] == DEFAULT_TITLE:
        conv["title"] = _title_from_message(user_text)
    _write(conv)


def rename_conversation(conv_id: str, new_title: str) -> None:
    conv = load_conversation(conv_id)
    title = _clean_title(new_title)
    if conv and title:
        conv["title"] = title
        _write(conv)


def toggle_favorite(conv_id: str) -> None:
    conv = load_conversation(conv_id)
    if conv:
        conv["favorite"] = not conv.get("favorite", False)
        _write(conv)


def clear_messages(conv_id: str) -> None:
    conv = load_conversation(conv_id)
    if not conv:
        return
    for image in _conversation_dir(conv_id).glob("img_*"):
        image.unlink(missing_ok=True)
    conv["messages"] = []
    conv["updated_at"] = _now()
    _write(conv)


def delete_conversation(conv_id: str) -> None:
    shutil.rmtree(_conversation_dir(conv_id), ignore_errors=True)