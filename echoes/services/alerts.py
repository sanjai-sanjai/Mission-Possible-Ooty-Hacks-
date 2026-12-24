"""Dangerous-species alerts from the live camera: at most one per visit, newest first, read/acknowledge state."""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from .. import db


def as_dict(a: db.Alert, place: dict | None = None, camera: str | None = None) -> dict:
    return dict(place=place, camera=camera, id=a.id, visit_id=a.visit_id, taxon_id=a.taxon_id, species=a.species, common=a.common,
                confidence=a.confidence, screenshot=f"/api/visits/{a.visit_id}/file/screenshot.jpg" if a.screenshot else None,
                created=a.created.isoformat() if a.created else None, read=a.read, acknowledged=a.acknowledged)


def raise_alert(visit_id: str, taxon_id, species, common, confidence, screenshot: str | None) -> tuple[dict, bool]:
    """Create the alert for a visit; returns (alert, created). A second call for the same visit returns the first."""
    with db.session() as s:
        ex = s.scalars(select(db.Alert).where(db.Alert.visit_id == visit_id)).first()
        if ex is not None:
            return as_dict(ex), False
    try:
        with db.session() as s:
            a = db.Alert(visit_id=visit_id, taxon_id=taxon_id, species=species, common=common, confidence=confidence,
                         screenshot=screenshot)
            s.add(a)
            s.flush()
            return as_dict(a), True
    except IntegrityError:  # raced with another request for the same visit
        with db.session() as s:
            return as_dict(s.scalars(select(db.Alert).where(db.Alert.visit_id == visit_id)).first()), False


def listing(limit: int = 100, unread_only: bool = False) -> dict:
    with db.session() as s:
        st = select(db.Alert).order_by(db.Alert.created.desc(), db.Alert.id.desc())
        if unread_only:
            st = st.where(db.Alert.read.is_(False))
        rows = s.scalars(st.limit(limit)).all()
        of = {i: r or {} for i, r in s.execute(select(db.Visit.id, db.Visit.result).where(
            db.Visit.id.in_([a.visit_id for a in rows]))).all()}
        items = [as_dict(a, of.get(a.visit_id, {}).get("place"), of.get(a.visit_id, {}).get("camera")) for a in rows]
        unread = s.scalar(select(func.count()).select_from(db.Alert).where(db.Alert.read.is_(False))) or 0
        unack = s.scalar(select(func.count()).select_from(db.Alert).where(db.Alert.acknowledged.is_(False))) or 0
    return dict(items=items, unread=int(unread), unacknowledged=int(unack))


def mark(alert_id: int | None, read: bool | None = None, acknowledged: bool | None = None) -> int:
    with db.session() as s:
        st = select(db.Alert) if alert_id is None else select(db.Alert).where(db.Alert.id == alert_id)
        rows = s.scalars(st).all()
        for a in rows:
            if read is not None:
                a.read = read
            if acknowledged is not None:
                a.acknowledged = acknowledged
                if acknowledged:
                    a.read = True
        return len(rows)
