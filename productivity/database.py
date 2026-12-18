
import sqlite3
from pathlib import Path

# Database location
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "productivity.db"


def get_connection():

    conn = sqlite3.connect(DB_PATH)

    # Enable foreign key validation
    conn.execute("PRAGMA foreign_keys = ON")

    conn.row_factory = sqlite3.Row

    return conn


def initialize_database():

    with get_connection() as conn:

        conn.executescript("""

        -- 1. PROJECTS TABLE
        CREATE TABLE IF NOT EXISTS projects (

            project_id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_name TEXT NOT NULL,
            description TEXT,
            created_by TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP

        );


        -- 2. TASKS TABLE
        CREATE TABLE IF NOT EXISTS tasks (

            task_id INTEGER PRIMARY KEY AUTOINCREMENT,

            project_id INTEGER NOT NULL,

            employee_id TEXT NOT NULL,

            assigned_by TEXT NOT NULL,

            team_lead_id TEXT NOT NULL,

            task_title TEXT NOT NULL,

            description TEXT,

            priority TEXT DEFAULT 'MEDIUM'
                CHECK(priority IN ('LOW', 'MEDIUM', 'HIGH')),

            due_date TEXT,

            status TEXT NOT NULL DEFAULT 'ASSIGNED'
                CHECK(status IN (
                    'ASSIGNED',
                    'IN_PROGRESS',
                    'SUBMITTED',
                    'REWORK',
                    'REJECTED',
                    'APPROVED'
                )),

            assigned_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(project_id)
                REFERENCES projects(project_id)

        );


        -- 3. SUBMISSIONS TABLE
        CREATE TABLE IF NOT EXISTS submissions (

            submission_id INTEGER PRIMARY KEY AUTOINCREMENT,

            task_id INTEGER NOT NULL,

            employee_id TEXT NOT NULL,

            submission_notes TEXT,

            submitted_at TEXT DEFAULT CURRENT_TIMESTAMP,

            version INTEGER NOT NULL,

            FOREIGN KEY(task_id)
                REFERENCES tasks(task_id),

            UNIQUE(task_id, version)

        );


        -- 4. TEAM LEAD REVIEWS TABLE
        CREATE TABLE IF NOT EXISTS reviews (

            review_id INTEGER PRIMARY KEY AUTOINCREMENT,

            submission_id INTEGER NOT NULL,

            team_lead_id TEXT NOT NULL,

            decision TEXT NOT NULL
                CHECK(decision IN (
                    'APPROVED',
                    'REWORK',
                    'REJECTED'
                )),

            comments TEXT,

            reviewed_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(submission_id)
                REFERENCES submissions(submission_id)

        );


        -- 5. STATUS HISTORY TABLE
        CREATE TABLE IF NOT EXISTS status_history (

            history_id INTEGER PRIMARY KEY AUTOINCREMENT,

            task_id INTEGER NOT NULL,

            old_status TEXT,

            new_status TEXT NOT NULL,

            changed_by TEXT NOT NULL,

            remarks TEXT,

            changed_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(task_id)
                REFERENCES tasks(task_id)

        );

        """)

    print("Productivity database initialized successfully!")


if __name__ == "__main__":

    initialize_database()
