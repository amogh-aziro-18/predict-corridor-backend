"""
Phase I.0 — grounded platform co-pilot (read-only).

Builds a SMALL fast context pack from existing services, optionally phrases
via OpenAI (OPENAI_API_KEY + AGENT_LLM_MODEL — same settings as summary_node),
and falls back to a deterministic reply when the key is missing or the LLM fails.

Never invents health/assets/alerts. Never trains ML. Never creates work orders.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.domain.enums import AlertStatus
from app.domain.models import Alert
from app.domain.repositories.asset_repository import AssetRepository
from app.domain.repositories.corridor_repository import CorridorRepository
from app.domain.repositories.utility_repository import UtilityRepository
from app.services.corridor_report_service import LIVE_REPORT_UTILITIES
from app.services.recommendation_service import (
    RecommendationService,
    flags_for_recommendation_mode,
)

logger = get_logger(__name__)

_UTILITY_LABELS: dict[str, str] = {
    "water": "Water",
    "power": "Power",
    "gas": "Gas",
    "communications": "Communications",
    "road": "Road",
    "buildings": "Buildings",
    "renewables": "Renewables",
    "airport": "Airport",
    "rail": "Rail",
}

# Platform route map — labels match AppSidebar language where possible (Phase I.2).
# hints help match “where is / how do I / open …” questions. Port is never listed.
PLATFORM_ROUTE_MAP: tuple[dict[str, Any], ...] = (
    {
        "path": "/",
        "label": "Dashboard",
        "group": "primary",
        "hints": ("dashboard", "home", "overview", "main page"),
    },
    {
        "path": "/assets",
        "label": "Assets",
        "group": "primary",
        "hints": ("assets", "asset list", "asset registry"),
    },
    {
        "path": "/utilities",
        "label": "Utilities",
        "group": "primary",
        "hints": ("utilities", "utility portfolio", "utility list"),
    },
    {
        "path": "/gis",
        "label": "GIS & Maps",
        "group": "primary",
        "hints": ("gis", "map", "maps", "zones on map", "spatial", "geographic"),
    },
    {
        "path": "/ai",
        "label": "AI Intelligence",
        "group": "primary",
        "hints": (
            "ai",
            "ai intelligence",
            "recommendations page",
            "predictive",
            "operational recommendations",
        ),
    },
    {
        "path": "/operations",
        "label": "Operations",
        "group": "primary",
        "hints": ("operations", "ops", "work orders", "work order queue"),
    },
    {
        "path": "/technicians",
        "label": "Technicians",
        "group": "primary",
        "hints": ("technicians", "crew", "field crew"),
    },
    {
        "path": "/digital-twin",
        "label": "Digital Twin",
        "group": "primary",
        "hints": ("digital twin", "twin", "3d twin", "simulation twin"),
    },
    {
        "path": "/reports",
        "label": "Reports",
        "group": "primary",
        "hints": (
            "reports",
            "report",
            "pdf",
            "download a report",
            "download report",
            "corridor report",
            "snapshot pdf",
        ),
    },
    {
        "path": "/compliance",
        "label": "Compliance",
        "group": "primary",
        "hints": ("compliance", "posture compliance"),
    },
    {
        "path": "/settings",
        "label": "Settings",
        "group": "primary",
        "hints": ("settings", "configuration", "platform settings"),
    },
    {
        "path": "/resilience",
        "label": "Resilience",
        "group": "resilience",
        "hints": ("resilience", "resilience page"),
    },
    {
        "path": "/weather",
        "label": "Weather Intelligence",
        "group": "resilience",
        "hints": ("weather page", "weather intelligence", "open weather"),
    },
    {
        "path": "/emergency",
        "label": "Emergency Response",
        "group": "resilience",
        "hints": ("emergency", "emergency response"),
    },
    {
        "path": "/environment",
        "label": "Environment Intelligence",
        "group": "resilience",
        "hints": ("environment intelligence", "environment page", "air quality page"),
    },
    {
        "path": "/water",
        "label": "Water",
        "group": "utility",
        "hints": ("water", "water command", "water page"),
    },
    {
        "path": "/power",
        "label": "Power",
        "group": "utility",
        "hints": ("power", "power command", "power page", "electric"),
    },
    {
        "path": "/gas",
        "label": "Gas",
        "group": "utility",
        "hints": ("gas", "gas command", "gas page"),
    },
    {
        "path": "/communications",
        "label": "Communications",
        "group": "utility",
        "hints": ("communications", "comms", "communications command"),
    },
    {
        "path": "/road",
        "label": "Road",
        "group": "utility",
        "hints": ("road", "road command", "congestion page"),
    },
    {
        "path": "/buildings",
        "label": "Buildings",
        "group": "utility",
        "hints": ("buildings", "buildings command", "hvac page"),
    },
    {
        "path": "/renewables",
        "label": "Renewables",
        "group": "utility",
        "hints": ("renewables", "solar", "wind", "renewables command"),
    },
    {
        "path": "/airport",
        "label": "Airport",
        "group": "utility",
        "hints": ("airport", "airport command", "terminal"),
    },
    {
        "path": "/rail",
        "label": "Rail",
        "group": "utility",
        "hints": ("rail", "rail command", "traction", "signalling page"),
    },
)

_ROUTE_BY_PATH = {r["path"]: r["label"] for r in PLATFORM_ROUTE_MAP}
_ALLOWLISTED_PATHS = frozenset(_ROUTE_BY_PATH)

_NAV_INTENT_RE = re.compile(
    r"\b("
    r"how do i|how can i|where (is|are|can|do)|"
    r"open|navigate|find|go to|take me|"
    r"show me (the |where )|which page|sidebar|"
    r"download (a )?report|get (a )?pdf"
    r")\b",
    re.IGNORECASE,
)

_OFF_TOPIC_RE = re.compile(
    r"\b("
    r"recipe|cook|pasta|pizza|joke|poem|lyrics|horoscope|astrology|"
    r"bitcoin|crypto|stock tip|dating|girlfriend|boyfriend|"
    r"write (me )?(a |an )?(python|javascript|java|c\+\+) (script|code)|"
    r"solve this (math|leetch?ode)|homework|essay|"
    r"who won the (game|match|election)|sports score|"
    r"tell me a story|roleplay as"
    r")\b",
    re.IGNORECASE,
)

_WEATHER_ENV_RE = re.compile(
    r"\b("
    r"weather|forecast|rain|rainfall|precipitation|wind|temperature|humidity|"
    r"storm|heatwave|aqi|air quality|pm2\.?5|ozone|environment|pollution"
    r")\b",
    re.IGNORECASE,
)

_TOP_REC_LIMIT = 8
_HISTORY_LIMIT = 8
_LLM_MAX_TOKENS = 350


class ChatService:
    def __init__(self, db: Session) -> None:
        self._db = db

    def chat(
        self,
        *,
        message: str,
        history: list[dict[str, str]] | None = None,
        current_path: str | None = None,
    ) -> dict[str, Any]:
        text = (message or "").strip()
        if not text:
            return {
                "reply": "Please ask a question about this corridor platform.",
                "grounded": True,
                "llm_used": False,
                "refused": True,
                "sources_used": [],
                "suggested_path": None,
            }

        if self._is_off_topic(text):
            return {
                "reply": (
                    "I can only help with Predict Corridor / Super Utility Intelligence — "
                    "live utilities, corridor posture, recommendations, weather/environment "
                    "when asked, and navigating this platform. Please ask about this corridor."
                ),
                "grounded": True,
                "llm_used": False,
                "refused": True,
                "sources_used": ["off_topic_guard"],
                "suggested_path": None,
            }

        # Navigation-first: real route map only — no invented pages (Port out of scope).
        nav = self._navigation_reply(text)
        if nav is not None:
            reply, suggested = nav
            return {
                "reply": reply,
                "grounded": True,
                "llm_used": False,
                "refused": False,
                "sources_used": ["platform_route_map"],
                "suggested_path": suggested,
            }

        pack, sources = self._build_context_pack(
            message=text,
            current_path=current_path,
        )
        deterministic = self._deterministic_reply(text, pack)
        llm_text = self._llm_reply(
            message=text,
            history=history or [],
            context_pack=pack,
            deterministic=deterministic,
        )
        if llm_text is not None:
            reply, refused, suggested = self._parse_llm_payload(llm_text)
            return {
                "reply": reply,
                "grounded": True,
                "llm_used": True,
                "refused": refused,
                "sources_used": sources,
                "suggested_path": suggested,
            }

        return {
            "reply": deterministic,
            "grounded": True,
            "llm_used": False,
            "refused": False,
            "sources_used": sources,
            "suggested_path": None,
        }

    # ------------------------------------------------------------------ context

    def _build_context_pack(
        self,
        *,
        message: str,
        current_path: str | None,
    ) -> tuple[dict[str, Any], list[str]]:
        sources: list[str] = []
        settings = get_settings()
        enabled = {
            k
            for k in settings.enabled_utility_kinds
            if k in LIVE_REPORT_UTILITIES and k != "port"
        }

        live_utils = self._live_utilities(enabled)
        sources.append("live_utilities")

        posture = self._light_posture(enabled)
        sources.append("light_corridor_posture")

        top_recs = self._top_recommendations_fast()
        sources.append("recommendations_mode_fast")

        pack: dict[str, Any] = {
            "platform": "Predict Corridor / Super Utility Intelligence",
            "scope_note": (
                "Live ops cover Water–Rail only. Port is out of scope. "
                "MODEL outputs ≠ live utility health. Recommendations are decision "
                "support, not certified advice. Cross-utility edges are illustrative POC."
            ),
            "live_utilities": live_utils,
            "corridor": posture,
            "top_recommendations": top_recs,
            "platform_routes": list(PLATFORM_ROUTE_MAP),
        }

        if current_path:
            path = current_path.strip() or "/"
            if not path.startswith("/"):
                path = f"/{path}"
            label = _ROUTE_BY_PATH.get(path) or _ROUTE_BY_PATH.get(path.rstrip("/")) or path
            pack["user_viewing"] = {"path": path, "label": label}
            sources.append("current_path")

        if _WEATHER_ENV_RE.search(message):
            weather_slice = self._optional_weather_env()
            if weather_slice is not None:
                pack["weather_environment"] = weather_slice
                sources.append("weather_environment_soft")
            else:
                pack["weather_environment"] = {
                    "available": False,
                    "note": "Weather/environment data was not available in time for this reply.",
                }
                sources.append("weather_environment_unavailable")

        return pack, sources

    def _live_utilities(self, enabled: set[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        db_utils = {
            (u.kind or "").lower(): u for u in UtilityRepository(self._db).list_enabled()
        }
        for kind in LIVE_REPORT_UTILITIES:
            if kind == "port" or kind not in enabled:
                continue
            u = db_utils.get(kind)
            rows.append(
                {
                    "kind": kind,
                    "label": _UTILITY_LABELS.get(kind, kind.title()),
                    "name": getattr(u, "name", None) or _UTILITY_LABELS.get(kind, kind),
                    "enabled": True,
                }
            )
        return rows

    def _light_posture(self, enabled: set[str]) -> dict[str, Any]:
        """Cheap corridor slice — DB counts only; no 9-dashboard stampede."""
        corridors = CorridorRepository(self._db).list()
        corridor_name = corridors[0].name if corridors else "Industrial Corridor 01"
        corridor_id = corridors[0].id if corridors else None

        assets = AssetRepository(self._db)
        utility_slices: list[dict[str, Any]] = []
        total_assets = 0
        for kind in LIVE_REPORT_UTILITIES:
            if kind not in enabled:
                continue
            asset_count = assets.count(utility_kind=kind)
            avg_health = assets.average_health(utility_kind=kind)
            open_alerts = int(
                self._db.scalar(
                    select(func.count())
                    .select_from(Alert)
                    .where(Alert.utility_kind == kind)
                    .where(
                        Alert.status.in_(
                            (AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value)
                        )
                    )
                )
                or 0
            )
            total_assets += asset_count
            utility_slices.append(
                {
                    "utility": kind,
                    "label": _UTILITY_LABELS.get(kind, kind),
                    "asset_count": asset_count,
                    "avg_health_score": round(float(avg_health), 1)
                    if avg_health is not None
                    else None,
                    "open_alerts": open_alerts,
                }
            )

        # Worst = lowest avg health among utilities that have a score.
        scored = [u for u in utility_slices if u.get("avg_health_score") is not None]
        scored.sort(key=lambda u: float(u["avg_health_score"]))
        worst = scored[:3]

        total_open_alerts = int(
            self._db.scalar(
                select(func.count())
                .select_from(Alert)
                .where(
                    Alert.status.in_(
                        (AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value)
                    )
                )
            )
            or 0
        )

        return {
            "corridor_id": corridor_id,
            "corridor_name": corridor_name,
            "live_utility_count": len(utility_slices),
            "total_assets": total_assets,
            "total_open_alerts": total_open_alerts,
            "utilities": utility_slices,
            "worst_utilities_by_avg_health": worst,
            "note": (
                "Light posture from asset/alert totals only — not the composed "
                "corridor dashboard overall_posture and not a certified health index."
            ),
        }

    def _top_recommendations_fast(self) -> list[dict[str, Any]]:
        flags = flags_for_recommendation_mode("fast")
        recs = RecommendationService(self._db).list_recommendations(**flags)
        out: list[dict[str, Any]] = []
        for r in recs[:_TOP_REC_LIMIT]:
            out.append(
                {
                    "priority": r.priority,
                    "title": r.title,
                    "affected_asset": r.affected_asset,
                    "affected_zone": r.affected_zone,
                    "source": r.source,
                    "rule_code": r.rule_code,
                    "recommendation": (r.recommendation or "")[:240],
                    "confidence": r.confidence,
                }
            )
        return out

    def _optional_weather_env(self) -> dict[str, Any] | None:
        """Soft-fail: never block chat on Open-Meteo timeouts."""
        try:
            from app.services.weather_impact_service import WeatherImpactService

            assessment = WeatherImpactService(self._db).assess(hours=24)
            signals = []
            for s in (assessment.signals or [])[:6]:
                signals.append(
                    {
                        "type": getattr(s.signal_type, "value", str(s.signal_type)),
                        "severity": str(s.severity),
                        "summary": s.explanation,
                    }
                )
            return {
                "available": True,
                "scope": "corridor",
                "overall_severity": assessment.overall_severity,
                "signals": signals,
                "honesty": "Weather impact is rule-based POC over Open-Meteo — not a certified forecast.",
            }
        except Exception:
            logger.info("chat weather/env soft-fail", exc_info=True)
            return None

    # ------------------------------------------------------------------ reply

    def _navigation_reply(self, message: str) -> tuple[str, str | None] | None:
        """
        Plain-language where/how/open answers from PLATFORM_ROUTE_MAP only.
        Returns (reply, suggested_path) or None when not a navigation question.
        """
        lower = message.lower().strip()
        if re.search(r"\bport\b", lower) and not re.search(
            r"\b(airport|portside|portfolio)\b", lower
        ):
            if _NAV_INTENT_RE.search(lower) or "port" in lower:
                return (
                    "Port is out of scope on this platform — there is no Port page. "
                    "Live utilities are Water through Rail. Use Utilities in the sidebar "
                    "(`/utilities`) for the live portfolio.",
                    "/utilities",
                )

        if not _NAV_INTENT_RE.search(lower):
            # Still allow bare “where is GIS” style without explicit how/where verb
            # when a strong page keyword is present with question mark / where.
            if not re.search(r"\b(where|gis|reports?|twin|sidebar)\b", lower):
                return None

        # Score routes by hint / label matches (longest hint wins ties).
        best: dict[str, Any] | None = None
        best_score = 0
        for route in PLATFORM_ROUTE_MAP:
            score = 0
            label = str(route["label"]).lower()
            path = str(route["path"])
            if label and label in lower:
                score = max(score, len(label) + 5)
            for hint in route.get("hints") or ():
                h = str(hint).lower()
                if h and h in lower:
                    score = max(score, len(h) + 2)
            # Path token without leading slash (e.g. "gis", "reports")
            token = path.strip("/") or "dashboard"
            if re.search(rf"\b{re.escape(token)}\b", lower):
                score = max(score, len(token) + 3)
            if score > best_score:
                best_score = score
                best = route

        if best is None or best_score <= 0:
            if _NAV_INTENT_RE.search(lower):
                return (
                    "I can point you to real pages in the left sidebar — for example "
                    "Dashboard (`/`), Utilities (`/utilities`), GIS & Maps (`/gis`), "
                    "AI Intelligence (`/ai`), Digital Twin (`/digital-twin`), Reports "
                    "(`/reports`), Weather Intelligence (`/weather`), or a live utility "
                    "command center such as Water (`/water`). Port is out of scope. "
                    "Tell me which of those you need.",
                    None,
                )
            return None

        path = str(best["path"])
        label = str(best["label"])
        group = str(best.get("group") or "primary")

        if group == "resilience":
            where = f"under Resilience in the left sidebar as **{label}**"
        elif group == "utility":
            where = (
                f"from Utilities (`/utilities`) or open the **{label}** command center "
                f"directly"
            )
        else:
            where = f"in the left sidebar as **{label}**"

        extra = ""
        if path == "/reports":
            extra = (
                " On the Reports page you can open corridor report snapshots and download "
                "PDF where the page offers it — this chat does not generate files itself."
            )
        elif path == "/gis":
            extra = " Use GIS & Maps for corridor/zone spatial context (not a fake map page)."
        elif path == "/ai":
            extra = (
                " AI Intelligence shows the live recommendations feed (fast path) and "
                "forecast/PdM panels — MODEL ≠ live utility health."
            )
        elif path == "/digital-twin":
            extra = " Digital Twin is the 3D / twin surface — not a substitute for GIS."

        reply = (
            f"Open {where} — path `{path}`.{extra} "
            "I only guide to pages that exist on this platform; Port is out of scope."
        )
        return reply, path

    def _deterministic_reply(self, message: str, pack: dict[str, Any]) -> str:
        live = pack.get("live_utilities") or []
        labels = [u.get("label") or u.get("kind") for u in live]
        corridor = pack.get("corridor") or {}
        recs = pack.get("top_recommendations") or []
        viewing = pack.get("user_viewing")

        parts: list[str] = []
        if re.search(r"\b(utilit|live on this platform|which systems)\b", message, re.I):
            parts.append(
                "Live utilities on this platform: "
                + (", ".join(labels) if labels else "none configured")
                + ". Port is out of scope."
            )
        else:
            parts.append(
                f"{corridor.get('corridor_name', 'This corridor')} currently tracks "
                f"{corridor.get('live_utility_count', len(labels))} live utilities "
                f"({', '.join(labels)}). Port is out of scope."
            )

        parts.append(
            f"Light totals from live data: {corridor.get('total_assets', 0)} assets, "
            f"{corridor.get('total_open_alerts', 0)} open/acknowledged alerts. "
            "This is not a composed corridor overall_posture score."
        )

        worst = corridor.get("worst_utilities_by_avg_health") or []
        if worst:
            wtxt = ", ".join(
                f"{w.get('label')} (avg health {w.get('avg_health_score')})"
                for w in worst
            )
            parts.append(f"Lowest average asset health (light pack): {wtxt}.")

        if recs:
            top = recs[0]
            parts.append(
                f"Top recommendation (fast rule/cross-utility feed): "
                f"[{top.get('priority')}] {top.get('title')} "
                f"on {top.get('affected_asset')} — {top.get('recommendation')}"
            )
            if len(recs) > 1:
                parts.append(
                    f"{len(recs)} prioritized draft(s) included in this chat pack "
                    "(decision support only; not certified advice)."
                )
        else:
            parts.append(
                "No recommendations were returned on the fast feed for this turn."
            )

        weather = pack.get("weather_environment")
        if isinstance(weather, dict) and weather.get("available"):
            parts.append(
                f"Weather/environment (because you asked): overall severity "
                f"{weather.get('overall_severity') or 'n/a'}. "
                f"{weather.get('honesty', '')}"
            )
        elif isinstance(weather, dict):
            parts.append(str(weather.get("note") or "Weather data unavailable for this turn."))

        if viewing:
            parts.append(
                f"You appear to be viewing {viewing.get('label')} ({viewing.get('path')})."
            )

        parts.append(pack.get("scope_note", ""))
        return " ".join(p for p in parts if p).strip()

    def _llm_reply(
        self,
        *,
        message: str,
        history: list[dict[str, str]],
        context_pack: dict[str, Any],
        deterministic: str,
    ) -> str | None:
        settings = get_settings()
        if not settings.openai_api_key:
            return None
        try:
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
            system = (
                "You are a control-room co-pilot for Predict Corridor / Super Utility "
                "Intelligence only. Use ONLY the provided JSON context pack. If a fact "
                "is not in the pack, say you do not have it in live data. Never invent "
                "numbers, assets, alerts, work orders, or pages. Never invent a Port page. "
                "When helping the user find a feature, use platform_routes paths/labels only "
                "and set suggested_path to that exact path (e.g. /reports, /gis). "
                "Never offer to train models or create work orders. MODEL outputs are not "
                "live utility health; recommendations are decision support, not certified advice. "
                "Cross-utility dependency edges are illustrative POC, not verified topology. "
                "Keep answers short and easy for non-technical readers. "
                "If the user is clearly off-topic for this corridor platform, set refused=true "
                "and ask them to ask about this corridor platform. "
                "Respond with JSON only: "
                '{"reply":"<plain language>","refused":false,"suggested_path":"/reports"|null}'
            )
            messages: list[dict[str, str]] = [{"role": "system", "content": system}]
            for h in history[-_HISTORY_LIMIT:]:
                role = h.get("role") or "user"
                if role not in {"user", "assistant"}:
                    continue
                content = (h.get("content") or "").strip()
                if content:
                    messages.append({"role": role, "content": content[:2000]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "CONTEXT_PACK_JSON:\n"
                        + json.dumps(context_pack, default=str)[:12000]
                        + "\n\nDETERMINISTIC_DIGEST:\n"
                        + deterministic
                        + "\n\nOPERATOR_QUESTION:\n"
                        + message
                    ),
                }
            )
            response = client.chat.completions.create(
                model=settings.agent_llm_model,
                temperature=0.2,
                max_tokens=_LLM_MAX_TOKENS,
                messages=messages,
            )
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception:
            logger.exception("chat LLM failed; using deterministic reply")
            return None

    @staticmethod
    def _parse_llm_payload(raw: str) -> tuple[str, bool, str | None]:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "reply" in data:
                reply = str(data.get("reply") or "").strip()
                refused = bool(data.get("refused", False))
                suggested_raw = data.get("suggested_path")
                suggested: str | None = None
                if isinstance(suggested_raw, str):
                    path = suggested_raw.strip()
                    if path in _ALLOWLISTED_PATHS:
                        suggested = path
                if reply:
                    return reply, refused, suggested
        except Exception:
            pass
        return raw.strip(), False, None

    @staticmethod
    def _is_off_topic(message: str) -> bool:
        return bool(_OFF_TOPIC_RE.search(message))
