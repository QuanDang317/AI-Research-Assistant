import argparse
import os
import sys
import uuid

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings
from app.core.security import hash_password
from app.db.qdrant import delete_paper_vectors, get_qdrant_client
from app.db.session import SessionLocal, init_db
from app.models.chunk import Chunk
from app.models.paper import Paper
from app.models.user import User
from app.services.sample_library import seed_papers_for_owner


def _get_or_create_demo_user(db, email: str, password: str, name: str) -> User:
    normalized_email = email.strip().lower()
    user = db.query(User).filter(User.email == normalized_email).first()
    if user:
        return user

    hashed = hash_password(password)
    user_kwargs = {
        "id": str(uuid.uuid4()),
        "email": normalized_email,
    }
    if hasattr(User, "hashed_password"):
        user_kwargs["hashed_password"] = hashed
    elif hasattr(User, "password_hash"):
        user_kwargs["password_hash"] = hashed

    if hasattr(User, "name"):
        user_kwargs["name"] = name
    elif hasattr(User, "full_name"):
        user_kwargs["full_name"] = name

    if hasattr(User, "is_active"):
        user_kwargs["is_active"] = True

    user = User(**user_kwargs)
    db.add(user)
    db.commit()
    db.refresh(user)
    print(f"[+] Created demo user: {normalized_email} (id={user.id})")
    return user


def _reset_owner_papers(db, qdrant, owner_id: str) -> int:
    query = db.query(Paper)
    if hasattr(Paper, "owner_id"):
        query = query.filter(Paper.owner_id == owner_id)
    papers = query.all()
    if not papers:
        return 0

    removed = 0
    for paper in papers:
        try:
            delete_paper_vectors(paper.id, client=qdrant)
        except Exception as exc:
            print(f"[!] Warning: failed to delete Qdrant vectors for {paper.id}: {exc}")

        if paper.file_path and os.path.exists(paper.file_path):
            try:
                os.remove(paper.file_path)
            except OSError as exc:
                print(f"[!] Warning: failed to remove file {paper.file_path}: {exc}")

        db.query(Chunk).filter(Chunk.paper_id == paper.id).delete(synchronize_session=False)
        db.delete(paper)
        removed += 1

    db.commit()
    return removed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed the 15-paper academic library for a demo user."
    )
    parser.add_argument(
        "--email",
        default=os.getenv("DEMO_USER_EMAIL", "demo@research.local"),
        help="Target owner email (default: DEMO_USER_EMAIL or demo@research.local)",
    )
    parser.add_argument(
        "--password",
        default=os.getenv("DEMO_USER_PASSWORD", "DemoResearch#2026"),
        help="Password used when creating the demo user if missing",
    )
    parser.add_argument(
        "--name",
        default="Demo Researcher",
        help="Display name used when creating the demo user if missing",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing papers and chunks for the target user before re-seeding",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("[*] Initializing database and Qdrant client...")
    init_db()
    db = SessionLocal()
    qdrant = get_qdrant_client()

    try:
        user = _get_or_create_demo_user(
            db,
            email=args.email,
            password=args.password,
            name=args.name,
        )

        if args.reset:
            removed = _reset_owner_papers(db, qdrant, owner_id=user.id)
            print(f"[*] Reset cleared {removed} existing paper(s) for {user.email}")

        summary = seed_papers_for_owner(
            db=db,
            qdrant_client=qdrant,
            owner_id=user.id,
            upload_dir=settings.UPLOAD_DIR,
        )
        print(
            f"[+] Sample library sync complete for {user.email}: "
            f"seeded={summary['seeded']}, skipped={summary['skipped']}, "
            f"total_papers={summary['total_papers']}, total_chunks={summary['total_chunks']}"
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
