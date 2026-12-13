import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4


class ConversationNotFoundError(LookupError):
    pass


class DocumentDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(documents)")}
            if "status" not in columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"
                )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    updated_order INTEGER NOT NULL DEFAULT 0
                )"""
            )
            conversation_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(conversations)")
            }
            if "updated_order" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN updated_order INTEGER NOT NULL DEFAULT 0"
                )
                conversations = connection.execute(
                    "SELECT conversation_id FROM conversations "
                    "ORDER BY updated_at, created_at, conversation_id"
                ).fetchall()
                for order, conversation in enumerate(conversations, start=1):
                    connection.execute(
                        "UPDATE conversations SET updated_order = ? WHERE conversation_id = ?",
                        (order, conversation["conversation_id"]),
                    )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conversation "
                "ON messages(conversation_id, created_at)"
            )

    def find_by_hash(self, sha256: str) -> dict | None:
        with closing(self.connect()) as connection, connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
        return dict(row) if row else None

    def create(self, document: dict) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute(
                """INSERT INTO documents (id, filename, sha256, page_count, chunk_count)
                   VALUES (:id, :filename, :sha256, :page_count, :chunk_count)""",
                document,
            )

    def list_documents(self) -> list[dict]:
        with closing(self.connect()) as connection, connection:
            rows = connection.execute(
                "SELECT id, filename, page_count, chunk_count, created_at "
                "FROM documents WHERE status = 'active' ORDER BY created_at DESC, filename"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_document_sources(self) -> list[dict]:
        """Return indexing metadata needed by the safe Ollama re-index command."""
        with closing(self.connect()) as connection, connection:
            rows = connection.execute(
                "SELECT id, filename, sha256, page_count, chunk_count "
                "FROM documents WHERE status = 'active' ORDER BY filename, id"
            ).fetchall()
        return [dict(row) for row in rows]

    def get(self, document_id: str) -> dict | None:
        with closing(self.connect()) as connection, connection:
            row = connection.execute(
                "SELECT id, filename, page_count, chunk_count, status, created_at "
                "FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def mark_deleting(self, document_id: str) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "UPDATE documents SET status = 'deleting' WHERE id = ?", (document_id,)
            )

    def delete(self, document_id: str) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    @staticmethod
    def _conversation_title(question: str) -> str:
        title = " ".join(question.split())
        return title if len(title) <= 80 else title[:77].rstrip() + "..."

    def save_exchange(
        self,
        conversation_id: str | None,
        question: str,
        answer: str,
    ) -> dict:
        is_new = conversation_id is None
        conversation_id = conversation_id or str(uuid4())
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            next_order = connection.execute(
                "SELECT COALESCE(MAX(updated_order), 0) + 1 FROM conversations"
            ).fetchone()[0]
            if is_new:
                connection.execute(
                    "INSERT INTO conversations (conversation_id, title, updated_order) "
                    "VALUES (?, ?, ?)",
                    (conversation_id, self._conversation_title(question), next_order),
                )
            elif connection.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone() is None:
                raise ConversationNotFoundError(conversation_id)

            for role, content in (("user", question), ("assistant", answer)):
                connection.execute(
                    "INSERT INTO messages (message_id, conversation_id, role, content) VALUES (?, ?, ?, ?)",
                    (str(uuid4()), conversation_id, role, content),
                )
            connection.execute(
                "UPDATE conversations SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), "
                "updated_order = ? "
                "WHERE conversation_id = ?",
                (next_order, conversation_id),
            )
            row = connection.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
        return dict(row)

    def list_conversations(self) -> list[dict]:
        with closing(self.connect()) as connection, connection:
            rows = connection.execute(
                "SELECT conversation_id, title, created_at, updated_at FROM conversations "
                "ORDER BY updated_order DESC, updated_at DESC, created_at DESC, conversation_id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict | None:
        with closing(self.connect()) as connection, connection:
            conversation = connection.execute(
                "SELECT conversation_id, title, created_at, updated_at FROM conversations "
                "WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                return None
            messages = connection.execute(
                "SELECT message_id, conversation_id, role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY rowid",
                (conversation_id,),
            ).fetchall()
        result = dict(conversation)
        result["messages"] = [dict(message) for message in messages]
        return result

    def delete_conversation(self, conversation_id: str) -> bool:
        with closing(self.connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
        return cursor.rowcount > 0
