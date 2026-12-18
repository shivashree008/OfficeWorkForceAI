
from productivity.database import get_connection


ALLOWED_TRANSITIONS = {
    "ASSIGNED": ["IN_PROGRESS"],
    "IN_PROGRESS": ["SUBMITTED"],
    "REWORK": ["IN_PROGRESS", "SUBMITTED"]
}


def assign_task(
    project_id,
    employee_id,
    assigned_by,
    team_lead_id,
    task_title,
    description,
    priority="MEDIUM",
    due_date=None
):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO tasks (
                project_id,
                employee_id,
                assigned_by,
                team_lead_id,
                task_title,
                description,
                priority,
                due_date,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ASSIGNED')
        """, (
            project_id,
            employee_id,
            assigned_by,
            team_lead_id,
            task_title,
            description,
            priority,
            due_date
        ))

        task_id = cursor.lastrowid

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
            None,
            "ASSIGNED",
            assigned_by,
            "Task assigned"
        ))

        conn.commit()
        print(f"Task assigned successfully! Task ID: {task_id}")
        return task_id

    except Exception as error:
        conn.rollback()
        print("Error assigning task:", error)
        return None

    finally:
        conn.close()


def get_employee_tasks(employee_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                task_id,
                task_title,
                priority,
                due_date,
                status
            FROM tasks
            WHERE employee_id = ?
            ORDER BY assigned_at DESC
        """, (employee_id,))

        tasks = cursor.fetchall()

        for task in tasks:
            print(dict(task))

        return tasks

    finally:
        conn.close()


def update_task_status(task_id, new_status, changed_by, remarks=""):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT status
            FROM tasks
            WHERE task_id = ?
        """, (task_id,))

        task = cursor.fetchone()

        if task is None:
            print("Task not found.")
            return False

        old_status = task["status"]

        if new_status not in ALLOWED_TRANSITIONS.get(old_status, []):
            print(f"Invalid transition: {old_status} -> {new_status}")
            return False

        cursor.execute("""
            UPDATE tasks
            SET status = ?
            WHERE task_id = ?
        """, (new_status, task_id))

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
            new_status,
            changed_by,
            remarks
        ))

        conn.commit()
        print(f"Task status updated: {old_status} -> {new_status}")
        return True

    except Exception as error:
        conn.rollback()
        print("Error updating task:", error)
        return False

    finally:
        conn.close()


if __name__ == "__main__":

    # Sample task assignment
    task_id = assign_task(
        project_id=1,
        employee_id="EMP001",
        assigned_by="TL001",
        team_lead_id="TL001",
        task_title="Develop Login Module",
        description="Create the login module for the project",
        priority="HIGH",
        due_date="2026-12-25"
    )

    if task_id:
        print("\n--- Employee Tasks ---")
        get_employee_tasks("EMP001")

        print("\n--- Start Task ---")
        update_task_status(
            task_id,
            "IN_PROGRESS",
            "EMP001",
            "Started working on the login module"
        )
