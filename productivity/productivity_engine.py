
from productivity.database import get_connection


def get_employee_productivity(employee_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total_assigned,

                SUM(CASE WHEN status = 'ASSIGNED'
                    THEN 1 ELSE 0 END) AS assigned,

                SUM(CASE WHEN status = 'IN_PROGRESS'
                    THEN 1 ELSE 0 END) AS in_progress,

                SUM(CASE WHEN status = 'SUBMITTED'
                    THEN 1 ELSE 0 END) AS pending_review,

                SUM(CASE WHEN status = 'APPROVED'
                    THEN 1 ELSE 0 END) AS approved,

                SUM(CASE WHEN status = 'REWORK'
                    THEN 1 ELSE 0 END) AS rework,

                SUM(CASE WHEN status = 'REJECTED'
                    THEN 1 ELSE 0 END) AS rejected,

                SUM(CASE
                    WHEN due_date IS NOT NULL
                     AND date(due_date) < date('now')
                     AND status NOT IN ('APPROVED', 'REJECTED')
                    THEN 1 ELSE 0
                END) AS overdue

            FROM tasks
            WHERE employee_id = ?
        """, (employee_id,))

        result = dict(cursor.fetchone())

        total = result["total_assigned"] or 0
        approved = result["approved"] or 0

        # Approval rate is based on assigned tasks
        result["approval_rate"] = (
            round((approved / total) * 100, 2)
            if total > 0 else 0
        )

        return result

    finally:
        conn.close()


def get_project_productivity(project_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total_tasks,

                SUM(CASE WHEN status = 'APPROVED'
                    THEN 1 ELSE 0 END) AS approved,

                SUM(CASE WHEN status = 'IN_PROGRESS'
                    THEN 1 ELSE 0 END) AS in_progress,

                SUM(CASE WHEN status = 'SUBMITTED'
                    THEN 1 ELSE 0 END) AS pending_review,

                SUM(CASE WHEN status = 'REWORK'
                    THEN 1 ELSE 0 END) AS rework,

                SUM(CASE WHEN status = 'REJECTED'
                    THEN 1 ELSE 0 END) AS rejected

            FROM tasks
            WHERE project_id = ?
        """, (project_id,))

        result = dict(cursor.fetchone())

        total = result["total_tasks"] or 0
        approved = result["approved"] or 0

        result["approval_rate"] = (
            round((approved / total) * 100, 2)
            if total > 0 else 0
        )

        return result

    finally:
        conn.close()


def display_employee_report(employee_id):
    report = get_employee_productivity(employee_id)

    print("\n========== EMPLOYEE REPORT ==========")
    print("Employee ID:", employee_id)

    print("Total Assigned:", report["total_assigned"])
    print("Assigned:", report["assigned"])
    print("In Progress:", report["in_progress"])
    print("Pending Review:", report["pending_review"])
    print("Approved:", report["approved"])
    print("Rework:", report["rework"])
    print("Rejected:", report["rejected"])
    print("Overdue:", report["overdue"])

    print("Approval Rate:", str(report["approval_rate"]) + "%")
    print("=====================================")


if __name__ == "__main__":

    display_employee_report("EMP001")

    print("\n========== PROJECT REPORT ==========")
    print(get_project_productivity(1))
