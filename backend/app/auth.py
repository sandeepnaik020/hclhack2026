"""Who is calling. The role is looked up from the users table by X-Analyst-Id; the X-User-Role
header is NOT trusted (it can be spoofed). This stands in for real login in the hackathon."""
from fastapi import Header, HTTPException, Request

from . import db


def current_user(request: Request, x_analyst_id: str | None = Header(default=None)) -> dict:
    if not x_analyst_id:
        raise HTTPException(status_code=401, detail="Missing X-Analyst-Id header")
    row = db.thread_con().execute("SELECT user_id, role FROM users WHERE user_id = ?", (x_analyst_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail=f"Unknown analyst {x_analyst_id!r}")
    return {"id": row["user_id"], "role": row["role"]}


def require_admin(user: dict) -> None:
    if user["role"] != "Admin":
        raise HTTPException(status_code=403, detail="Audit log is available to Admin only")
