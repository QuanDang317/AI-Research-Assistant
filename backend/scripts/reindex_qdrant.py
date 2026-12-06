import argparse
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.config import settings
from app.db.qdrant import (
    get_collection_vector_info,
    get_qdrant_client,
    init_qdrant_collection,
    is_qdrant_fallback,
    upsert_chunks_to_qdrant,
)
from app.db.session import SessionLocal, init_db
from app.models.chunk import Chunk
from app.models.paper import Paper
from app.services.embedder import Embedder


def _slugify_model(model_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (model_name or "model").lower()).strip("_")
    return slug or "model"


def _build_versioned_collection_name(base_name: str, model_name: str, dim: int) -> str:
    return f"{base_name}__{_slugify_model(model_name)}_{dim}d"


def _select_target_collection(client: Any, base_name: str, model_name: str, dim: int) -> str:
    candidate = _build_versioned_collection_name(base_name, model_name, dim)
    existing_names = {c.name for c in client.get_collections().collections}
    if candidate not in existing_names:
        return candidate
    return f"{candidate}_{int(time.time())}"


def _find_alias_target(client: Any, alias_name: str) -> Optional[str]:
    try:
        aliases_resp = client.get_aliases()
        for alias in getattr(aliases_resp, "aliases", []) or []:
            if getattr(alias, "alias_name", None) == alias_name:
                return getattr(alias, "collection_name", None)
    except Exception:
        return None
    return None


def _swap_collection_alias(
    client: Any,
    base_name: str,
    new_collection: str,
    drop_old: bool,
) -> str:
    if is_qdrant_fallback():
        return (
            f"In-memory Qdrant fallback active: built and verified '{new_collection}', "
            "alias swap skipped (in-memory mode is non-persistent)."
        )

    from qdrant_client.models import (
        CreateAlias,
        CreateAliasOperation,
        DeleteAlias,
        DeleteAliasOperation,
    )

    physical_names = {c.name for c in client.get_collections().collections}
    old_alias_target = _find_alias_target(client, base_name)

    if old_alias_target is not None:
        client.update_collection_aliases(
            change_aliases_operations=[
                DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=base_name)),
                CreateAliasOperation(
                    create_alias=CreateAlias(collection_name=new_collection, alias_name=base_name)
                ),
            ]
        )
        msg = f"Atomically swapped alias '{base_name}': '{old_alias_target}' -> '{new_collection}'."
        if drop_old and old_alias_target != new_collection and old_alias_target in physical_names:
            client.delete_collection(collection_name=old_alias_target)
            msg += f" Dropped previous collection '{old_alias_target}'."
        return msg

    if base_name in physical_names:
        if not drop_old:
            return (
                f"Verified new collection '{new_collection}', leaving existing physical collection "
                f"'{base_name}' untouched. Re-run with --drop-old to replace '{base_name}' with an "
                f"atomic alias to '{new_collection}', or set QDRANT_COLLECTION_NAME={new_collection}."
            )
        client.delete_collection(collection_name=base_name)
        client.update_collection_aliases(
            change_aliases_operations=[
                CreateAliasOperation(
                    create_alias=CreateAlias(collection_name=new_collection, alias_name=base_name)
                )
            ]
        )
        return (
            f"Replaced legacy physical collection '{base_name}' with atomic alias "
            f"'{base_name}' -> '{new_collection}'."
        )

    client.update_collection_aliases(
        change_aliases_operations=[
            CreateAliasOperation(
                create_alias=CreateAlias(collection_name=new_collection, alias_name=base_name)
            )
        ]
    )
    return f"Created alias '{base_name}' -> '{new_collection}'."


def reindex_qdrant(
    base_collection: Optional[str] = None,
    batch_size: int = 32,
    dry_run: bool = False,
    drop_old: bool = False,
) -> int:
    target_base = (base_collection or settings.QDRANT_COLLECTION_NAME).strip()
    batch_size = max(1, int(batch_size))

    init_db()
    db = SessionLocal()
    try:
        rows = (
            db.query(Chunk, Paper)
            .join(Paper, Chunk.paper_id == Paper.id)
            .filter(Paper.status == "ready")
            .order_by(Paper.created_at.asc(), Chunk.chunk_index.asc())
            .all()
        )
    finally:
        db.close()

    expected_chunks = len(rows)
    client = get_qdrant_client()
    current_info = get_collection_vector_info(client=client, collection_name=target_base)
    new_collection = _select_target_collection(
        client,
        base_name=target_base,
        model_name=settings.DENSE_EMBEDDING_MODEL,
        dim=settings.DENSE_EMBEDDING_DIM,
    )

    print(
        f"[*] Base collection='{target_base}' exists={current_info['exists']} "
        f"dense_dim={current_info['dense_dim']} points={current_info['points_count']} "
        f"compatible={current_info['compatible']}"
    )
    print(
        f"[*] Target model='{settings.DENSE_EMBEDDING_MODEL}' ({settings.DENSE_EMBEDDING_DIM}d), "
        f"ready_chunks={expected_chunks}, versioned_collection='{new_collection}'"
    )

    if dry_run:
        print("[DRY-RUN] No collections created, modified, or swapped.")
        return 0

    init_qdrant_collection(client=client, collection_name=new_collection)

    if expected_chunks > 0:
        embedder = Embedder()
        for start in range(0, expected_chunks, batch_size):
            batch = rows[start : start + batch_size]
            chunk_dicts: List[Dict[str, Any]] = [
                {
                    "id": str(chunk.qdrant_id or chunk.id),
                    "qdrant_id": str(chunk.qdrant_id or chunk.id),
                    "owner_id": paper.owner_id,
                    "paper_id": paper.id,
                    "paper_title": paper.title,
                    "authors": paper.authors or [],
                    "year": paper.year,
                    "field": paper.field,
                    "section": chunk.section,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "text": chunk.text,
                    "token_count": chunk.token_count or 0,
                }
                for chunk, paper in batch
            ]
            embeddings = embedder.embed_texts([c["text"] for c in chunk_dicts])
            upsert_chunks_to_qdrant(
                chunk_dicts,
                embeddings,
                client=client,
                collection_name=new_collection,
            )
            print(
                f"[+] Indexed {min(start + len(batch), expected_chunks)}/{expected_chunks} chunks "
                f"into '{new_collection}'"
            )

    verified_info = get_collection_vector_info(client=client, collection_name=new_collection)
    actual_points = verified_info["points_count"]
    if actual_points != expected_chunks:
        print(
            f"[!] Verification failed for '{new_collection}': expected {expected_chunks} points, "
            f"found {actual_points}. Existing '{target_base}' was NOT modified.",
            file=sys.stderr,
        )
        return 1

    print(f"[+] Verified '{new_collection}': points_count={actual_points} == expected_chunks={expected_chunks}")
    try:
        swap_status = _swap_collection_alias(
            client=client,
            base_name=target_base,
            new_collection=new_collection,
            drop_old=drop_old,
        )
        print(f"[+] {swap_status}")
    except NotImplementedError as exc:
        print(f"[!] Alias swap not supported by active Qdrant client ({exc}); '{new_collection}' is ready.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-downtime blue-green Qdrant reindex from SQL ready papers/chunks."
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Base Qdrant collection/alias name (default: settings.QDRANT_COLLECTION_NAME)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks to embed and upsert per batch (default: 32)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect SQL chunk counts and Qdrant status without modifying Qdrant.",
    )
    parser.add_argument(
        "--drop-old",
        action="store_true",
        help="After verification succeeds, delete the previous physical/aliased collection.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        reindex_qdrant(
            base_collection=args.collection,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            drop_old=args.drop_old,
        )
    )
