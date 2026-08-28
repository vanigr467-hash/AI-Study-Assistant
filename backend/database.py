import os
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "study_assistant.db")

def get_connection() -> sqlite3.Connection:
    """Ensure data directory exists and return SQLite connection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables for document metadata and application execution logs."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                upload_timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                namespace TEXT NOT NULL,
                UNIQUE(filename, namespace)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                details TEXT
            )
        """)
        conn.commit()

def add_document(filename: str, file_size: int, page_count: int, chunk_count: int, namespace: str = "default", status: str = "Indexed"):
    """Insert or replace document record in database."""
    init_db()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO documents (filename, file_size, page_count, chunk_count, upload_timestamp, status, namespace)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (filename, file_size, page_count, chunk_count, timestamp, status, namespace))
        conn.commit()
    add_log("INFO", f"Indexed document '{filename}'", f"Pages: {page_count}, Chunks: {chunk_count}, Size: {file_size} bytes")

def get_documents(namespace: str = "default") -> List[Dict[str, Any]]:
    """Retrieve indexed documents for specified namespace."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM documents WHERE namespace = ? ORDER BY id DESC", (namespace,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

def delete_document_db(filename: str, namespace: str = "default"):
    """Delete document entry from database."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM documents WHERE filename = ? AND namespace = ?", (filename, namespace))
        conn.commit()
    add_log("INFO", f"Removed document '{filename}' from local database metadata", f"Namespace: {namespace}")

def clear_all_documents(namespace: str = "default"):
    """Clear all documents for given namespace."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM documents WHERE namespace = ?", (namespace,))
        conn.commit()
    add_log("INFO", f"Cleared all document records for namespace '{namespace}'")

def add_log(level: str, message: str, details: Optional[str] = None):
    """Add a structured execution log entry."""
    init_db()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO system_logs (timestamp, level, message, details)
                VALUES (?, ?, ?, ?)
            """, (timestamp, level, message, details or ""))
            conn.commit()
    except Exception as e:
        print(f"Error recording log: {e}")

def get_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch latest log records."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM system_logs ORDER BY id DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

def clear_logs():
    """Clear system logs table."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM system_logs")
        conn.commit()
