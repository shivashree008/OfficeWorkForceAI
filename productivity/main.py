
from productivity.project_manager import create_project
from productivity.task_manager import (
    assign_task,
    update_task_status
)
from productivity.submission_manager import submit_task
from productivity.approval_manager import review_submission
from productivity.productivity_engine import (
    display_employee_report
)
from productivity.database import get_connection


def get_latest_submission_id(task_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT submission_id
            FROM submissions
            WHERE task_id = ?
            ORDER BY version DESC
            LIMIT 1
        """, (task_id,))

        result = cursor.fetchone()

        return result["submission_id"] if result else None

    finally:
        conn.close()


def run_workflow():

    print("\n===== OFFICE PRODUCTIVITY SYSTEM =====")

    # 1. Create project
    project_id = create_project(
        "Employee Management System",
        "Office productivity tracking project",
        "TL001"
    )

    if not project_id:
        return

    # 2. Assign task
    task_id = assign_task(
        project_id=project_id,
        employee_id="EMP001",
        assigned_by="TL001",
        team_lead_id="TL001",
        task_title="Develop Dashboard Module",
        description="Develop the employee dashboard",
        priority="HIGH",
        due_date="2026-12-25"
    )

    if not task_id:
        return

    # 3. Employee starts task
    update_task_status(
        task_id,
        "IN_PROGRESS",
        "EMP001",
        "Started dashboard development"
    )

    # 4. Employee submits task
    submitted = submit_task(
        task_id,
        "EMP001",
        "Dashboard development completed."
    )

    if not submitted:
        return

    # 5. Find submission ID
    submission_id = get_latest_submission_id(task_id)

    if not submission_id:
        return

    # 6. Team Lead reviews submission
    review_submission(
        submission_id,
        "TL001",
        "APPROVED",
        "Dashboard reviewed and accepted."
    )

    # 7. Generate employee report
    display_employee_report("EMP001")

    print("\n===== WORKFLOW COMPLETED =====")


if __name__ == "__main__":
    run_workflow()
