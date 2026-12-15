"""Alert Settings: Discord deadline and data-source alerts.

Calls ``scripts/fpl/alert_settings_service.py``, which the legacy page
renders from. The webhook is a secret and never crosses this API: the page is
told only whether one is configured. Saving writes alert_settings.json, which
the GitHub Actions notifier reads; a test send posts to Discord, so it is an
explicit POST per alert.
"""

from __future__ import annotations

from typing import Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.serialize import jsonable
from scripts.fpl import alert_settings_service as svc

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


class Deadline(BaseModel):
    enabled: bool = False
    alert_windows: List[int] = []


class Source(BaseModel):
    enabled: bool = False


class SettingsIn(BaseModel):
    discord: Dict[str, str] = {}
    deadline_alerts: Dict[str, Deadline] = {}
    data_source_alerts: Dict[str, Source] = {}
    transfer_alerts: Source = Source()


class SendTestIn(BaseModel):
    kind: str
    mention_user_id: str = ""
    mention_role_id: str = ""
    alert_windows: List[int] = []


@router.get("/page")
def page() -> dict:
    return jsonable(svc.view())


@router.post("/save")
def save(body: SettingsIn) -> dict:
    try:
        return jsonable(svc.save(body.model_dump()))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except OSError as e:
        raise HTTPException(500, str(e))


@router.post("/reset")
def reset() -> dict:
    try:
        return jsonable(svc.reset())
    except OSError as e:
        raise HTTPException(500, str(e))


@router.get("/check/{source}")
def check(source: str) -> dict:
    try:
        return jsonable(svc.check_source(source))
    except KeyError:
        raise HTTPException(404, f"No data source {source!r}.")


@router.post("/test")
def send_test(body: SendTestIn) -> dict:
    try:
        svc.send_test(body.kind, body.mention_user_id, body.mention_role_id, body.alert_windows)
    except KeyError:
        raise HTTPException(404, f"No alert type {body.kind!r}.")
    except LookupError as e:
        raise HTTPException(409, str(e))
    except Exception as e:  # Discord's own refusal, a timeout
        raise HTTPException(502, f"Discord did not accept the test: {e}")
    return {"sent": True}
