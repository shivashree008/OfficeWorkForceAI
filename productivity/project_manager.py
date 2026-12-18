from productivity.database import get_connection


def create_project(project_name, description, created_by):
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO projects (
                project_name,
                description,
                created_by
            )
            VALUES (?, ?, ?)
        """, (project_name, description, created_by))

        project_id = cursor.lastrowid
        conn.commit()

        print(f"Project created successfully! ID: {project_id}")
        return project_id

    except Exception as error:
        conn.rollback()
        print("Error creating project:", error)
        return None

    finally:
        conn.close()


def get_projects():
    conn = get_connection()

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM projects
            ORDER BY created_at DESC
        """)

        projects = cursor.fetchall()

        for project in projects:
            print(dict(project))

        return projects

    finally:
        conn.close()


if __name__ == "__main__":
    create_project(
        project_name="Office Management System",
        description="Internal office productivity project",
        created_by="TL001"
    )

    print("\n--- All Projects ---")
    get_projects()