
from productivity.database import get_connection


VALID_DECISIONS = ["APPROVED", "REWORK", "REJECTED"]


def review_submission(
    submission_id,
    team_lead_id,
    decision,
    comments=""
):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        decision = decision.upper()

        if decision not in VALID_DECISIONS:
            print("Invalid review decision.")
            return False

        # Get submission and its task details
        cursor.execute("""
            SELECT
                s.submission_id,
                s.task_id,
                t.status,
                t.team_lead_id
            FROM submissions s
            JOIN tasks t ON s.task_id = t.task_id
            WHERE s.submission_id = ?
        """, (submission_id,))

        submission = cursor.fetchone()

        if submission is None:
            print("Submission not found.")
            return False

        if submission["team_lead_id"] != team_lead_id:
            print("You are not the assigned Team Lead.")
            return False

        if submission["status"] != "SUBMITTED":
            print("This submission is not awaiting review.")
            return False

        task_id = submission["task_id"]
        old_status = submission["status"]

        # Store review decision
        cursor.execute("""
            INSERT INTO reviews (
                submission_id,
                team_lead_id,
                decision,
                comments
            )
            VALUES (?, ?, ?, ?)
        """, (
            submission_id,
            team_lead_id,
            decision,
            comments
        ))

        # Update task status
        cursor.execute("""
            UPDATE tasks
            SET status = ?
            WHERE task_id = ?
        """, (decision, task_id))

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
            decision,
            team_lead_id,
            comments
        ))

        conn.commit()

        print(f"Review completed: {decision}")
        return True

    except Exception as error:
        conn.rollback()
        print("Review error:", error)
        return False

    finally:
        conn.close()


def get_pending_submissions(team_lead_id):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                s.submission_id,
                s.task_id,
                s.employee_id,
                s.submission_notes,
                s.submitted_at,
                s.version,
                t.task_title
            FROM submissions s
            JOIN tasks t ON s.task_id = t.task_id
            WHERE t.team_lead_id = ?
              AND t.status = 'SUBMITTED'
            ORDER BY s.submitted_at ASC
        """, (team_lead_id,))

        submissions = cursor.fetchall()

        for submission in submissions:
            print(dict(submission))

        return submissions

    finally:
        conn.close()


if __name__ == "__main__":

    print("--- Pending Submissions ---")
    get_pending_submissions("TL001")

    # Example review:
    # Replace 1 with an actual pending submission ID.
    #
    # review_submission(
    #     submission_id=1,
    #     team_lead_id="TL001",
    #     decision="APPROVED",
    #     comments="Work reviewed and accepted."
    # )
