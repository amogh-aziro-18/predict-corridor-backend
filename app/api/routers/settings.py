"""Phase G — read-only platform settings / posture."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.schemas.settings import PlatformSettingsOut
from app.services.platform_settings_service import PlatformSettingsService

router = APIRouter()


@router.get("/settings", response_model=PlatformSettingsOut)
def get_settings_route(request: Request) -> PlatformSettingsOut:
    """
    Read-only platform posture (live utilities, WO policy, ML honesty, sim/report pointers).

    Not a writable config API — no PATCH/PUT, no threshold editors, no fake schedules.
    """
    return PlatformSettingsService().build(request)
