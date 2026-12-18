
from productivity.database import get_connection


def submit_task(task_id, employee_id, submission_notes):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        # Verify task ownership and status
        cursor.execute("""
            SELECT employee_id, status
            FROM tasks
            WHERE task_id = ?
        """, (task_id,))

        task = cursor.fetchone()

        if task is None:
            print("Task not found.")
            return False

        if task["employee_id"] != employee_id:
            print("This task is not assigned to this employee.")
            return False

        if task["status"] not in ["IN_PROGRESS", "REWORK"]:
            print("Task cannot be submitted in its current status.")
            return False

        # Calculate next submission version
        cursor.execute("""
            SELECT COALESCE(MAX(version), 0) + 1 AS next_version
            FROM submissions
            WHERE task_id = ?
        """, (task_id,))

        version = cursor.fetchone()["next_version"]

        # Save submission
        cursor.execute("""
            INSERT INTO submissions (
                task_id,
                employee_id,
                submission_notes,
                version
            )
            VALUES (?, ?, ?, ?)
        """, (
            task_id,
            employee_id,
            submission_notes,
            version
        ))

        old_status = task["status"]

        # Update task status
        cursor.execute("""
            UPDATE tasks
            SET status = 'SUBMITTED'
            WHERE task_id = ?
        """, (task_id,))

        # Record status history
        cursor.execute("""
            INSERT INTO status_history (
                task_id,
                old_status,
                new_status,
                changed_by,
                remarks
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            task_id,
            old_status,
            "SUBMITTED",
            employee_id,
            f"Submission version {version}"
        ))

        conn.commit()

        print(f"Task submitted successfully! Version: {version}")
        return True

    except Exception as error:
        conn.rollback()
        print("Submission error:", error)
        return False

    finally:
        conn.close()


def get_submission_history(task_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM submissions
            WHERE task_id = ?
            ORDER BY version ASC
        """, (task_id,))

        submissions = cursor.fetchall()

        for submission in submissions:
            print(dict(submission))

        return submissions

    finally:
        conn.close()


if __name__ == "__main__":

    # Test with an existing task ID
    submit_task(
        task_id=1,
        employee_id="EMP001",
        submission_notes="Login module development completed. Ready for review."
    )

    print("\n--- Submission History ---")
    get_submission_history(1)
