import sqlite3

DB_NAME = "employees.db"

def create_tables():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # 1. Employees table (Face recognition embeddings save panna)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            emp_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 2. Activity Logs table (Sitting/Standing/Walking duration save panna)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emp_id TEXT NOT NULL,
            name TEXT,
            activity TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            duration_seconds REAL NOT NULL,
            duration_minutes REAL NOT NULL,
            FOREIGN KEY (emp_id) REFERENCES employees (emp_id)
        )
    """)

    conn.commit()
    conn.close()
    print(f"[SUCCESS] Tables created in {DB_NAME}!")

if __name__ == "__main__":
    create_tables()