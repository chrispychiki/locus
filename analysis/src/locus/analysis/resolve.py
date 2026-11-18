"""What a caller names, resolved against the deployment: the db, a slice address, the site contexts a slice set reads under, the card.

A name that resolves to nothing raises Refused (locus.evidence.refusal), saying what would resolve.
"""

import sqlite3
from pathlib import Path

from locus.evidence.deployment import DATA_DIR, deployment_root
from locus.evidence.refusal import Refused

DB_NAME = "events.db"


def data_root() -> Path:
    """The deployment's `data/` (deployment.py owns the name): the db and every family beside it."""
    return deployment_root() / DATA_DIR


def events_db(*, required=True, create=False) -> str | None:
    """The one events.db, pinned: it lives in the deployment's `data/` and nowhere else, and there is no override. load creates it there; the read commands refuse when it does not exist yet."""
    path = data_root() / DB_NAME
    if path.exists() or create:
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    if required:
        raise Refused(
            f"no {DB_NAME} at {path} — run `locus load <prefix>` first; it creates the db"
        )
    return None


def derived_root(db_path: str) -> Path:
    """Where the derived families live: plainly beside the db — `analyses/` and `pages/` as its siblings, never inside a wrapper named after the db file."""
    return Path(db_path).resolve().parent


def slice_row(conn, recorder_slice: str, visitor: str | None = None) -> sqlite3.Row:
    """The agent-facing slice name → its row. A name may carry its visitor as `<visitor>/<slice>` — the qualified address the collision refusal prints; `visitor` scopes the lookup the same way for callers that carry a recorded visitor (browse open reading a window.json). The integer primary key is a private rowid that exists only inside this process."""
    if visitor is None and "/" in recorder_slice:
        visitor, _, recorder_slice = recorder_slice.rpartition("/")
    clauses, params = ["recorder_slice = ?"], [recorder_slice]
    if visitor:
        clauses.append("visitor_id LIKE ?")
        params.append(visitor + "%")
    rows = conn.execute(
        f"SELECT * FROM slices WHERE {' AND '.join(clauses)}", params
    ).fetchall()
    if not rows:
        scope = f" for visitor {visitor}" if visitor else ""
        hint = (
            " — slices are addressed by recorder slice id "
            "(slices.recorder_slice); the integer primary key is a "
            "private rowid"
            if recorder_slice.isdigit()
            else ""
        )
        raise Refused(f"no slice {recorder_slice}{scope}{hint}")
    if len(rows) > 1:
        addresses = " or ".join(f"{row['visitor_id']}/{recorder_slice}" for row in rows)
        raise Refused(
            f"slice id {recorder_slice} appears under visitors "
            f"{[row['visitor_id'] for row in rows]} — a slice id is its open "
            f"millisecond plus a random 4-character draw, so two visitors "
            f"can legally coincide on one id, and a bare id cannot say "
            f"which is meant; address it as {addresses}"
        )
    return rows[0]


def slice_address(conn, name: str) -> tuple[sqlite3.Row, int | None, int | None]:
    """A slice address → (row, window_start, window_end). A bare id is the whole slice; `<slice>#<k>` is its k-th route-boundary piece, the structural unit a price report offers when the slice alone out-prices the model's context."""
    base, sep, k = name.partition("#")
    row = slice_row(conn, base)
    if not sep:
        return row, None, None
    from .window import slice_pieces

    bounds = slice_pieces(conn, row["id"])
    if len(bounds) < 2:
        raise Refused(
            f"slice {base} has no internal route boundaries — there are no "
            f"pieces to address; widen the screenshot interval instead"
        )
    if not k.isdigit() or not 1 <= int(k) <= len(bounds):
        raise Refused(
            f"slice {base} has pieces #1..#{len(bounds)}; {name!r} names "
            f"none of them — price the slice to see them listed"
        )
    _, ws, we = bounds[int(k) - 1]
    return row, ws, we


def site_contexts(conn, slice_ids: list[int]) -> dict[str, str]:
    """Every site's business frame for the window, resolved by convention — data/context/<snippet>.md for each snippet the slice set spans, so nothing is threaded per call. The frame is what only the operator can state (what the site is for, what a good and a bad session mean); the evidence already testifies pages and flows. A window may span sites, but no site's slices are ever read under another site's frame: each snippet resolves its own file, and any one missing refuses the whole analysis."""
    placeholders = ",".join("?" * len(slice_ids))
    snippets = {
        row[0]
        for row in conn.execute(
            f"SELECT DISTINCT snippet FROM events WHERE slice_id IN ({placeholders})",
            slice_ids,
        )
    }
    if None in snippets or not snippets:
        raise Refused(
            "some of these slices carry no snippet id, so no site context "
            "can be resolved for them — the snippet rides in from the "
            "store's object key at load, so a row without one came from an "
            "object outside the store's chunk key layout; the site's frame "
            "is banked at data/context/<snippet>.md per the setup context step"
        )
    missing = sorted(
        s for s in snippets if not (data_root() / "context" / f"{s}.md").exists()
    )
    if missing:
        raise Refused(
            f"no site context at data/context/<snippet>.md for {missing} — it "
            "carries what only the operator can state (what the site is for, "
            "what a good and a bad session mean); the setup skill's context "
            "step banks it there"
        )
    return {
        s: (data_root() / "context" / f"{s}.md").read_text() for s in sorted(snippets)
    }


def card(name: str | None) -> str:
    """The card an analysis runs on: the one named, which must be declared, or the deployment's default."""
    from .model.cards import declared_card, default_card

    try:
        if name is None:
            return default_card()
        declared_card(name)
        return name
    except ValueError as undeclared:
        raise Refused(str(undeclared)) from None
