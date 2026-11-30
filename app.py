# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  BLUESTAR HEDGE FUND GPS — V10.0.0 PRODUCTION-GRADE                          ║
║                                                                              ║
║  Base fonctionnelle : V9.1.0 (couche data, cache, votes, MTF, NC,            ║
║  grading inchangée hors corrections ci-dessous).                             ║
║                                                                              ║
║  V9.3.4 — doctrine « direction seule » (audit empirique OANDA                ║
║  practice : 33 instruments, 4 ans de bougies 2022-10 → 2026-09,              ║
║  rejeu de 1 097 runs jour par jour) :                                        ║
║  • AUCUN calendrier dans le MTF — week-end, fériés, pauses et                ║
║    tolérances de gap sont retirés (v9.2.0 inclus) : ces décisions            ║
║    appartiennent au module calendrier du pipeline amont.                     ║
║  • Retirés : détection de gap critique + table de tolérances,                ║
║    exemptions calendaires v9.2.0, kill-switch de couverture,                 ║
║    champ critical_gap, dépendance holidays (pytz/oandapyV20 et               ║
║    is_market_holiday_for déjà retirés en v9.2.0).                            ║
║  • Chaque paire reçoit sa direction calculée sur les données                 ║
║    disponibles — jamais remplacée par une ligne vide pour motif              ║
║    calendaire.                                                               ║
║  • Flags de qualité de données par paire (TF obsolètes, dérive               ║
║    snapshot, D1 en repli, fetch incomplet, indicateurs NaN) :                ║
║    seuls motifs de Tradable=false ; raison jamais null.                      ║
║  • Export JSON enveloppe {meta, assets} pour merge_app >= 3.6.2 ;            ║
║    liste plate toujours acceptée.                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# V9.3.5 — correctifs d'audit (voir TUNING_LOG.md) : contrôleur de run par
# session, snapshot_to = now - 5 s, warning des paires non analysées, cache,
# seuils de grade dans MtfConfig, retrait de la dépendance morte `holidays`.
# Aucun changement de design, des colonnes d'export ni des signaux.

from __future__ import annotations

import calendar
import hashlib
import html as _html
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
    TimeoutError as FutureTimeoutError,
    as_completed,
)
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from io import BytesIO
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NewType,
    Optional,
    Sequence,
    Tuple,
)
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from scipy.signal import find_peaks
    _HAS_SCIPY: Final[bool] = True
except ImportError:
    _HAS_SCIPY = False  # type: ignore[misc]

try:
    from fpdf import FPDF
    _FPDF_AVAILABLE: Final[bool] = True
    _FPDF2: Final[bool] = hasattr(FPDF, "set_lang")
except ImportError:
    FPDF = None  # type: ignore[assignment,misc]
    _FPDF_AVAILABLE = False  # type: ignore[misc]
    _FPDF2 = False  # type: ignore[misc]


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — STREAMLIT RUNTIME GUARD
# ═══════════════════════════════════════════════════════════════════════════════

def _is_streamlit_runtime() -> bool:
    """True iff currently executing inside an active Streamlit script run."""
    try:
        from streamlit.runtime.scriptrunner import (  # pylint: disable=import-outside-toplevel
            get_script_run_ctx,
        )
        return get_script_run_ctx(suppress_warning=True) is not None
    except ImportError:
        return False
    except Exception:  # pylint: disable=broad-exception-caught
        return False


_STREAMLIT_AVAILABLE: bool = False
st: Any = None
try:
    import streamlit as _st_module
    st = _st_module
    _STREAMLIT_AVAILABLE = True
except ImportError:
    _STREAMLIT_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — SECRET CONTAINMENT
# ═══════════════════════════════════════════════════════════════════════════════

class SecretToken:
    """Token wrapper that never leaks via repr/str/traceback."""

    __slots__ = ("_value", "_digest")

    def __init__(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("SecretToken requires str")
        object.__setattr__(self, "_value", value)
        object.__setattr__(
            self,
            "_digest",
            hashlib.sha256(value.encode("utf-8")).hexdigest()[:12],
        )

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError("SecretToken is immutable")

    def __delattr__(self, key: str) -> None:
        raise AttributeError("SecretToken is immutable")

    def reveal(self) -> str:
        """Explicit, auditable secret access."""
        return object.__getattribute__(self, "_value")

    @property
    def digest(self) -> str:
        return object.__getattribute__(self, "_digest")

    def __repr__(self) -> str:
        return f"SecretToken(digest={self.digest})"

    def __str__(self) -> str:
        return f"[REDACTED:{self.digest}]"

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, SecretToken):
            return False
        return self.reveal() == other.reveal()

    def __hash__(self) -> int:
        # Hash the full secret deterministically (not the prefix digest) to
        # prevent theoretical collisions between distinct tokens.
        return hash(("SecretToken", self.reveal()))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — LOGGING & TELEMETRY (token-aware scrubbing)
# ═══════════════════════════════════════════════════════════════════════════════

class _SecretScrubFilter(logging.Filter):
    """Logging filter — scrubs tokens, account numbers, and known SecretTokens."""

    _PATTERNS: Tuple[re.Pattern, ...] = (
        re.compile(r"Bearer\s+[A-Za-z0-9\-_\.~+/=]+", re.IGNORECASE),
        re.compile(r"\b[0-9]{3}-[0-9]{3}-[0-9]+-[0-9]+\b"),
        re.compile(
            r"(?i)(access[_-]?token|api[_-]?key|secret|authorization)\s*[:=]\s*\S+"
        ),
        re.compile(r"\b[a-f0-9]{40,}\b", re.IGNORECASE),
    )

    _registered_tokens: List[Tuple[str, str]] = []
    _registry_lock = threading.Lock()

    @classmethod
    def register_secret(cls, secret: SecretToken) -> None:
        with cls._registry_lock:
            entry = (secret.reveal(), f"[REDACTED:{secret.digest}]")
            if entry not in cls._registered_tokens:
                cls._registered_tokens.append(entry)

    @classmethod
    def scrub_text(cls, text: str) -> str:
        """Public scrubbing API."""
        if not isinstance(text, str):
            try:
                text = str(text)
            except Exception:  # pylint: disable=broad-exception-caught
                return "[SCRUB_ERROR]"
        try:
            with cls._registry_lock:
                for raw, replacement in cls._registered_tokens:
                    if raw and raw in text:
                        text = text.replace(raw, replacement)
            for pat in cls._PATTERNS:
                text = pat.sub("[REDACTED]", text)
            return text
        except (TypeError, ValueError):
            return "[SCRUB_ERROR]"

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            record.msg = self.scrub_text(msg)
            record.args = ()
        except (TypeError, ValueError) as exc:
            record.msg = f"[SCRUB_ERROR:{type(exc).__name__}]"
            record.args = ()
        if record.exc_info:
            try:
                record.exc_text = self.scrub_text(
                    _LOG_FORMATTER_STATIC.formatException(record.exc_info)
                )
            except Exception:  # noqa: BLE001
                record.exc_text = None
            record.exc_info = None
        return True


_LOG_FORMATTER_STATIC: Final[logging.Formatter] = logging.Formatter()


def _setup_logging() -> logging.Logger:
    """Global logger configuration with mandatory secret scrubbing."""
    root = logging.getLogger()
    if not any(isinstance(f, _SecretScrubFilter) for f in root.filters):
        root.addFilter(_SecretScrubFilter())

    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S%z",
            )
        )
        handler.addFilter(_SecretScrubFilter())
        root.addHandler(handler)

    for _h in root.handlers:
        if not any(
            isinstance(f, _SecretScrubFilter) for f in _h.filters
        ):
            _h.addFilter(_SecretScrubFilter())

    log_level = os.environ.get("BLUESTAR_LOG_LEVEL", "WARNING").upper()
    root.setLevel(getattr(logging, log_level, logging.WARNING))

    logger = logging.getLogger("bluestar_gps")
    if not any(isinstance(f, _SecretScrubFilter) for f in logger.filters):
        logger.addFilter(_SecretScrubFilter())
    return logger


_log: Final[logging.Logger] = _setup_logging()


_EXCEPTHOOK_SENTINEL: Final[str] = "_bluestar_scrubbing_excepthook_installed"


def _install_excepthook() -> None:
    """Replace sys.excepthook idempotently — prevents chaining on reload."""
    if getattr(sys.excepthook, _EXCEPTHOOK_SENTINEL, False):
        return
    original_hook = sys.excepthook

    def _scrubbing_excepthook(exc_type, exc_value, exc_tb) -> None:
        try:
            tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            sys.stderr.write(_SecretScrubFilter.scrub_text(tb_text))
        except BaseException:  # pylint: disable=broad-exception-caught
            try:
                original_hook(exc_type, exc_value, exc_tb)
            except BaseException:  # pylint: disable=broad-exception-caught
                pass

    setattr(_scrubbing_excepthook, _EXCEPTHOOK_SENTINEL, True)
    sys.excepthook = _scrubbing_excepthook


_install_excepthook()


class IncidentCode(str, Enum):
    HTTP_TIMEOUT = "E001"
    HTTP_ERROR = "E002"
    HTTP_RATELIMIT = "E003"
    HTTP_AUTH = "E004"
    JSON_INVALID = "E010"
    DATA_INSUFFICIENT = "E020"
    DATA_GAPS = "E021"
    DATA_VALIDATION = "E022"
    DATA_NAN = "E023"
    CACHE_STALE_HIT = "E030"
    CACHE_LEADER_FAILED = "E031"
    CACHE_INFLIGHT_LEAKED = "E032"
    VOTE_ERROR = "E040"
    VOTE_CRITICAL_ERROR = "E041"
    EXECUTOR_TIMEOUT = "E050"
    EXECUTOR_CANCEL = "E051"
    SESSION_CLOSED = "E052"
    UI_CALLBACK_ERROR = "E060"
    PDF_ERROR = "E070"
    PRICING_UNAVAILABLE = "E080"
    UNKNOWN = "E999"


def _log_incident(
    code: IncidentCode,
    msg: str,
    *,
    level: int = logging.WARNING,
    exc_info: bool = False,
    **context: Any,
) -> None:
    """Structured incident logging."""
    try:
        parts = [f"code={code.value}", f"msg={msg}"]
        for k, v in context.items():
            parts.append(f"{k}={v}")
        _log.log(level, "INCIDENT %s", " ".join(parts), exc_info=exc_info)
    except Exception:  # pylint: disable=broad-exception-caught
        pass  # Logging must never crash the pipeline


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

APP_VERSION: Final[str] = "10.0.0"

_OANDA_ENV_RAW: Final[str] = os.environ.get("OANDA_ENV", "practice")
_OANDA_ENV: Final[str] = _OANDA_ENV_RAW.strip().lower()
if _OANDA_ENV not in ("practice", "live"):
    raise ValueError(
        f"OANDA_ENV invalide: {_OANDA_ENV_RAW!r} — "
        "valeurs acceptées: 'practice', 'live'"
    )
OANDA_API_URL: Final[str] = (
    "https://api-fxtrade.oanda.com"
    if _OANDA_ENV == "live"
    else "https://api-fxpractice.oanda.com"
)

INSTRUMENTS: Final[Tuple[str, ...]] = (
    "EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF", "USD_CAD", "AUD_USD", "NZD_USD",
    "EUR_GBP", "EUR_JPY", "EUR_CHF", "EUR_AUD", "EUR_CAD", "EUR_NZD",
    "GBP_JPY", "GBP_CHF", "GBP_AUD", "GBP_CAD", "GBP_NZD",
    "AUD_JPY", "AUD_CAD", "AUD_CHF", "AUD_NZD", "CAD_JPY", "CAD_CHF", "CHF_JPY",
    "NZD_JPY", "NZD_CAD", "NZD_CHF",
    "XAU_USD",
    "DE30_EUR", "SPX500_USD", "NAS100_USD", "US30_USD",
)

INDICES: Final[FrozenSet[str]] = frozenset(
    {"DE30_EUR", "SPX500_USD", "NAS100_USD", "US30_USD"}
)

REQUIRED_OHLCV_COLS: Final[Tuple[str, ...]] = ("Open", "High", "Low", "Close", "Volume")

AccountHash = NewType("AccountHash", str)
NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
UTC: Final[timezone] = timezone.utc


@dataclass(frozen=True)
class HttpConfig:
    timeout_sec: float = 8.0
    retry_total: int = 2
    retry_backoff: float = 0.3
    pool_maxsize: int = 20
    rate_limit_burst_per_instrument: int = 30
    rate_limit_refill_per_sec: float = 5.0
    rate_limit_global_burst: int = 80
    rate_limit_global_refill_per_sec: float = 40.0
    rate_limit_poll_sec: float = 0.02
    retry_429_max_attempts: int = 3
    retry_429_max_wait_sec: float = 30.0


@dataclass(frozen=True)
class CacheConfig:
    ttl_m: int = 14400
    ttl_w: int = 3600
    ttl_d: int = 600
    ttl_h4: int = 300
    ttl_h1: int = 120
    ttl_m15: int = 60
    ttl_default: int = 600
    ttl_live_open: int = 90
    ttl_pricing_sec: int = 5
    ttl_negative_live_open: int = 15
    ttl_negative_pricing_sec: int = 10
    stale_max_age_multiplier: float = 4.0
    max_entries: int = 500
    inflight_result_ttl_sec: float = 300.0


@dataclass(frozen=True)
class IndicatorConfig:
    rsi_period: int = 14
    atr_period: int = 14
    ema_short: int = 21
    ema_long: int = 50
    sma_macro: int = 200
    ema_intra_period: int = 50
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    intraday_ema_fast: int = 9
    pivot_wing: int = 5
    max_pivot_age: int = 50
    pivot_prominence_atr_ratio: float = 0.5
    pivot_min_confirmations: int = 3
    # monthly trend strength threshold (N4); "pct" is the historical mode
    monthly_strength_mode: str = "pct"
    monthly_gap_strong_pct: float = 0.3
    monthly_gap_strong_atr: float = 1.0


@dataclass(frozen=True)
class VotingConfig:
    macro_band_atr_ratio: float = 0.10
    ema50_slope_threshold: float = 0.05
    volume_ratio_strong_intraday: float = 1.30
    volume_ratio_min_midpoint: float = 1.00
    body_range_strong: float = 0.60
    min_reliable_score: float = 1.5
    strength_min_range: int = 35
    strength_max: int = 90
    strength_scaler: float = 112.0
    weight_swing_structure: float = 2.0
    weight_ema_stack: float = 1.0
    weight_weekly_open: float = 1.0
    weight_prev_midpoint: float = 0.5
    weight_ema50_slope: float = 1.0


@dataclass(frozen=True)
class MtfConfig:
    weight_m: float = 5.0
    weight_w: float = 4.0
    weight_d: float = 4.0
    weight_h4: float = 2.5
    weight_h1: float = 1.5
    weight_15m: float = 1.0
    min_active_tfs: int = 3
    dispersion_penalty_max: float = 15.0
    nc_pure_strength_min: int = 70
    nc_mtf_min_for_a_plus: float = 70.0
    nc_min_for_a_plus: int = 3
    fast_tf_soft_opposition_factor: float = 0.5
    grade_a_min: float = 55.0
    grade_a_nc_min: int = 1
    grade_b_plus_min: float = 38.0
    grade_b_plus_degraded_min: float = 50.0
    grade_b_plus_degraded_nc_min: int = 1
    # alignment-bonus magnitudes (N3); defaults are the former hardcoded values
    align_mw_pure: float = 15.0
    align_mw_compat: float = 12.0
    align_d4h_pure: float = 10.0
    align_d4h_compat: float = 7.0


@dataclass(frozen=True)
class BarsConfig:
    min_bars_m: int = 60
    min_bars_w: int = 50
    min_bars_d: int = 61
    min_bars_h4: int = 60
    min_bars_h1: int = 100
    min_bars_15m: int = 100


@dataclass(frozen=True)
class OperationalConfig:
    data_max_age_min: int = 10
    snapshot_drift_max_sec: float = 30.0
    analysis_timeout_sec: int = 120
    run_budget_margin_sec: float = 5.0
    candle_delay_periods: float = 1.0
    closed_market_delay_periods: float = 3.0
    max_consecutive_unknown: int = 3
    index_candle_delay_periods: float = 3.0
    price_max_age_sec: float = 120.0
    streamlit_running_flag_ttl_sec: int = 300
    max_workers: int = 5
    pool_drain_grace_sec: float = 10.0
    prior_run_drain_timeout_sec: float = 3.0


@dataclass(frozen=True)
class TrendConfig:
    http: HttpConfig = field(default_factory=HttpConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    ind: IndicatorConfig = field(default_factory=IndicatorConfig)
    vote: VotingConfig = field(default_factory=VotingConfig)
    mtf: MtfConfig = field(default_factory=MtfConfig)
    bars: BarsConfig = field(default_factory=BarsConfig)
    ops: OperationalConfig = field(default_factory=OperationalConfig)

    def __post_init__(self) -> None:
        if self.ops.data_max_age_min > self.cache.ttl_d // 60:
            raise ValueError("data_max_age_min must be <= cache.ttl_d (minutes)")
        if self.ops.max_workers < 1:
            raise ValueError("max_workers >= 1 required")
        if self.mtf.min_active_tfs < 1:
            raise ValueError("min_active_tfs >= 1 required")
        if self.http.timeout_sec <= 0:
            raise ValueError("timeout_sec > 0 required")


# V9.4.0 — overlay de parametres de deploiement (S16).
# Charge params_final.json (config tunée, validée Phase 5/6) au démarrage.
# Comportement de repli : si le fichier est absent, vide, invalide ou hors
# bornes, CFG reste exactement la factory TrendConfig() — la production ne
# plante JAMAIS pour un problème de config. Le harnais (GPS HARNESS.py) garde
# sa propre base TrendConfig() pour pouvoir mesurer la baseline historique.
_PARAMS_FILE: Final[Path] = Path(__file__).resolve().parent / "params_final.json"
# Emplacement historique (dossier parent), conservé en repli pour ne pas
# désactiver une configuration existante.
_LEGACY_PARAMS_FILE: Final[Path] = (
    Path(__file__).resolve().parent.parent / "params_final.json"
)
_PARAMS_BOUNDS = {
    "mtf": {
        "align_mw_pure": (0.0, 15.0),
        "align_mw_compat": (0.0, 12.0),
        "align_d4h_pure": (0.0, 15.0),
        "align_d4h_compat": (0.0, 12.0),
    },
}


def _resolve_params_file() -> Optional[Path]:
    """Fichier de paramètres effectif : dossier de app.py, puis dossier parent."""
    if _PARAMS_FILE.exists():
        return _PARAMS_FILE
    if _LEGACY_PARAMS_FILE.exists():
        _log.warning(
            "params_final.json trouvé dans le dossier parent (%s) : emplacement "
            "historique, préférer %s",
            _LEGACY_PARAMS_FILE, _PARAMS_FILE,
        )
        return _LEGACY_PARAMS_FILE
    return None


def _load_deployment_params() -> dict:
    """Lit params_final.json et valide chaque champ contre les bornes.

    Absent : configuration d'usine (signalée). Présent mais invalide : erreur
    explicite — jamais de repli silencieux, et les booléens sont refusés.
    """
    path = _resolve_params_file()
    if path is None:
        _log.warning(
            "params_final.json absent (%s) : configuration d'usine", _PARAMS_FILE,
        )
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"params_final.json illisible ({path}): {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"params_final.json vide ou non-objet ({path})")
    overlays: dict = {}
    for sec, vals in data.items():
        if not isinstance(vals, dict):
            raise ValueError(f"params_final.json: section {sec!r} non-objet")
        bounds = _PARAMS_BOUNDS.get(sec)
        if bounds is None:
            raise ValueError(f"params_final.json: section inconnue {sec!r}")
        for k, v in vals.items():
            if k not in bounds:
                raise ValueError(f"params_final.json: clé inconnue {sec}.{k}")
            lo, hi = bounds[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(
                    f"params_final.json: {sec}.{k} doit être un nombre (reçu {v!r})"
                )
            if not (lo <= v <= hi):
                raise ValueError(
                    f"params_final.json: {sec}.{k}={v} hors bornes [{lo}, {hi}]"
                )
        overlays[sec] = vals
    return overlays


def _apply_deployment_overlay() -> TrendConfig:
    """Construit la config de production = factory + overlay de déploiement."""
    overlays = _load_deployment_params()
    if not overlays:
        return TrendConfig()
    base = TrendConfig()
    replaced = {sec: replace(getattr(base, sec), **vals)
                for sec, vals in overlays.items()}
    return replace(base, **replaced)


CFG: Final[TrendConfig] = _apply_deployment_overlay()



_CACHE_TTL: Final[Mapping[str, int]] = {
    "M": CFG.cache.ttl_m,
    "W": CFG.cache.ttl_w,
    "D": CFG.cache.ttl_d,
    "H4": CFG.cache.ttl_h4,
    "H1": CFG.cache.ttl_h1,
    "M15": CFG.cache.ttl_m15,
}

_LIVE_OPEN_MAX_AGE: Final[Mapping[str, pd.Timedelta]] = {
    "M": pd.Timedelta(days=45),
    "W": pd.Timedelta(days=14),
    "D": pd.Timedelta(days=1),
    "H4": pd.Timedelta(hours=4),
    "H1": pd.Timedelta(hours=1),
    "M15": pd.Timedelta(minutes=15),
}

TREND_COLORS: Final[Mapping[str, str]] = {
    "Bullish":          "#2ecc71",
    "Bearish":          "#e74c3c",
    "Retracement Bull": "#7dcea0",
    "Retracement Bear": "#f1948a",
    "Range":            "#95a5a6",
}

# ── UX-3 : ordre canonique des grades, source unique de vérité pour TOUS les tris
_GRADE_ORDER: Final[Tuple[str, ...]] = ("A+", "A", "B+", "B")
_GRADE_RANK: Final[Mapping[str, int]] = {g: i for i, g in enumerate(_GRADE_ORDER)}

# ── UX-8 : schéma d'export figé (CSV / JSON). L'ordre des clés est stable.
EXPORT_COLS: Final[Tuple[str, ...]] = (
    "Paire", "M", "W", "D", "4H", "1H", "15m",
    "MTF", "MTF_direction", "MTF_pct",
    "Quality", "Tradable", "Tradable_reason",
    "NC", "Age D1", "Age D1_censored", "current_price",
    "ATR Daily", "ATR H4", "ATR H1", "ATR 15m",
)

# ── UX-1 : colonnes affichées à l'écran
DISPLAY_COLS: Final[Tuple[str, ...]] = (
    "Paire", "Quality", "MTF", "M", "W", "D", "4H", "1H", "15m",
    "NC", "Age D1", "current_price",
    "ATR Daily", "ATR H4", "ATR H1", "ATR 15m", "Tradable",
)

_DISPLAY_HEADERS: Final[Mapping[str, str]] = {
    "Paire": "Paire",
    "Quality": "Grade",
    "MTF": "MTF",
    "M": "M", "W": "W", "D": "D", "4H": "4H", "1H": "1H", "15m": "15m",
    "NC": "NC",
    "Age D1": "Âge D1",
    "current_price": "Prix",
    "ATR Daily": "ATR D",
    "ATR H4": "ATR 4H",
    "ATR H1": "ATR 1H",
    "ATR 15m": "ATR 15m",
    "Tradable": "Statut",
}

_TF_COLS: Final[Tuple[str, ...]] = ("M", "W", "D", "4H", "1H", "15m")
_NUMERIC_DISPLAY_COLS: Final[Tuple[str, ...]] = (
    "NC", "Age D1", "current_price", "ATR Daily", "ATR H4", "ATR H1", "ATR 15m",
)
_INTERNAL_COLS: Final[Tuple[str, ...]] = (
    "_mtf_score", "_mtf_dir", "_active_tfs", "_degraded", "_stale_tfs",
    "_error_reason", "_error_code", "_degraded_reasons",
)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — STREAMLIT UI SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def _configure_streamlit_ui() -> None:
    if not (_STREAMLIT_AVAILABLE and _is_streamlit_runtime()):
        return
    try:
        st.set_page_config(
            page_title=f"Bluestar GPS V{APP_VERSION}",
            page_icon="🧭",
            layout="wide",
        )
    except Exception:  # pylint: disable=broad-exception-caught
        pass  # already configured
    st.markdown(
        """
<style>
.block-container { padding-top: 2.2rem; }
.main-header {
  text-align:center; padding:26px 20px;
  background:
     radial-gradient(1200px 200px at 50% -40%, rgba(96,165,250,.35), transparent 60%),
     linear-gradient(135deg,#1e3a8a 0%,#172554 100%);
  color:#fff; border-radius:16px; margin-bottom:22px;
  box-shadow:0 10px 30px rgba(8,15,40,.45), inset 0 1px 0 rgba(255,255,255,.08);
  border:1px solid rgba(255,255,255,.07);
}
.main-header h1 { margin:0; font-size:1.75rem; letter-spacing:.4px; font-weight:700; }
.stale-warning { background:#fef3c7; border-left:4px solid #f59e0b;
  padding:10px 16px; border-radius:6px; margin-bottom:12px; color:#78350f; }
.degraded-warning { background:#fee2e2; border-left:4px solid #dc2626;
  padding:10px 16px; border-radius:6px; margin-bottom:12px; color:#7f1d1d; }
.not-tradable { background:#1f2937; color:#fbbf24; padding:4px 8px;
  border-radius:4px; font-weight:bold; font-size:.85em; }
</style>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — DOMAIN TYPES
# ═══════════════════════════════════════════════════════════════════════════════

class Direction(str, Enum):
    BULLISH = "Bullish"
    BEARISH = "Bearish"
    RANGE = "Range"


@dataclass(frozen=True)
class VoteSignal:
    name: str
    direction: Direction
    weight: float
    reliability: float
    fired: bool
    reason: str
    errored: bool = False


@dataclass(frozen=True)
class DailyTrendResult:
    direction: Direction
    strength: int
    atr_val: float
    votes: Tuple[VoteSignal, ...]
    degraded: bool = False


@dataclass(frozen=True)
class TrendResult:
    direction: str
    strength: int
    atr_val: float


@dataclass(frozen=True)
class FetchResult:
    df: pd.DataFrame
    is_stale: bool = False
    fetched_at: Optional[datetime] = None
    error: Optional[str] = None
    error_code: Optional[IncidentCode] = None


@dataclass(frozen=True)
class RunContext:
    """Échéance et annulation communes à un run de scan.

    ``deadline`` est exprimée en ``time.monotonic()`` : elle borne l'attente des
    jetons du limiteur, les réessais 429 et la durée de chaque requête HTTP.
    """

    stop_event: threading.Event
    deadline: float
    # Lot 6 : instances resolues dans le thread principal et partagees avec les
    # workers (hors runtime Streamlit, elles valent None et le repli s'applique).
    limiter: Optional[_GlobalRateLimiter] = None
    cache: Optional[CandleCache] = None

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def cancelled(self) -> bool:
        return self.stop_event.is_set()


_REASON_CODES: Final[Mapping[str, IncidentCode]] = {
    "E001": IncidentCode.HTTP_TIMEOUT,
    "E002": IncidentCode.HTTP_ERROR,
    "E003": IncidentCode.HTTP_RATELIMIT,
    "E004": IncidentCode.HTTP_AUTH,
    "E010": IncidentCode.JSON_INVALID,
    "E020": IncidentCode.DATA_INSUFFICIENT,
    "E022": IncidentCode.DATA_VALIDATION,
    "E050": IncidentCode.EXECUTOR_TIMEOUT,
    "E051": IncidentCode.EXECUTOR_CANCEL,
    "E052": IncidentCode.SESSION_CLOSED,
    "E999": IncidentCode.UNKNOWN,
}


def _reason_code(reason: Optional[str]) -> Optional[IncidentCode]:
    """Code machine associé à une raison ``CODE: texte`` (une seule source)."""
    if not reason:
        return None
    return _REASON_CODES.get(reason[:4])


def _new_context(stop_event: Optional[threading.Event] = None) -> RunContext:
    """Contexte par défaut pour un appel direct (harnais, tests, CLI)."""
    event = stop_event if stop_event is not None else threading.Event()
    return RunContext(event, time.monotonic() + float(CFG.ops.analysis_timeout_sec))


@dataclass(frozen=True)
class IndicatorBundle:
    """Pre-computed indicators per (instrument, tf)."""
    atr_val: float
    ema_short: float
    ema_long_cur: float
    ema_long_series: pd.Series
    rsi: float
    macd: float
    macd_signal: float
    ema_intra_fast: float
    ema_intra_long: float
    zlema: float
    has_nan: bool
    has_momentum_nan: bool = False
    has_intraday_nan: bool = False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — MARKET CALENDAR
# ═══════════════════════════════════════════════════════════════════════════════

def _is_weekend_closed(wd: int, hr: int) -> bool:
    if wd == 5:                # Saturday
        return True
    if wd == 4 and hr >= 17:   # Friday after 17:00 NY
        return True
    if wd == 6 and hr < 17:    # Sunday before 17:00 NY
        return True
    return False


def is_fx_market_open(now: Optional[datetime] = None) -> bool:
    """FX market: Sunday 17:00 NY → Friday 17:00 NY.

    V9.3.5 : la dépendance `holidays` (fériés US) est retirée — elle était
    absente de requirements.txt (branche morte en production) et la détection
    des fériés relève du module calendrier du pipeline amont, hors périmètre
    « direction seule ».
    """
    if now is None:
        now = datetime.now(UTC)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    ny = now.astimezone(NY_TZ)
    if _is_weekend_closed(ny.weekday(), ny.hour):
        return False

    return True


_TF_PERIODS: Final[Mapping[str, timedelta]] = {
    "W": timedelta(days=7),
    "D": timedelta(days=1),
    "H4": timedelta(hours=4),
    "H1": timedelta(hours=1),
    "M15": timedelta(minutes=15),
}


def _add_month(dt: datetime) -> datetime:
    """Ajoute un mois calendaire à ``dt``.

    Le dernier jour du mois **cible** borne le jour (31 oct → 30 nov, pas un
    « 31 novembre » invalide). Les bougies mensuelles OANDA (alignées 17:00 NY)
    s'ouvrent le dernier jour du mois précédent : une date en fin de mois reste
    ancrée en fin de mois (30 sept → 31 oct).
    """
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    cur_last = calendar.monthrange(dt.year, dt.month)[1]
    new_last = calendar.monthrange(year, month)[1]
    day = new_last if dt.day >= cur_last else min(dt.day, new_last)
    return dt.replace(year=year, month=month, day=day)


def _candle_period(tf: str, opened_at: datetime) -> timedelta:
    """Durée d'une bougie ouverte à ``opened_at`` (mois calendaire pour M)."""
    if tf == "M":
        return _add_month(opened_at) - opened_at
    return _TF_PERIODS.get(tf, timedelta(days=1))


def _fx_closed_seconds(start: datetime, end: datetime) -> float:
    """Secondes de fermeture FX (vendredi 17:00 NY → dimanche 17:00 NY).

    La fenêtre est construite en heure de New York : les changements d'heure
    sont donc pris en compte par ZoneInfo, sans dépendance de calendrier.
    """
    if end <= start:
        return 0.0
    start_ny = start.astimezone(NY_TZ)
    end_ny = end.astimezone(NY_TZ)
    day = start_ny.date() - timedelta(days=(start_ny.weekday() + 1) % 7)
    total = 0.0
    while day <= end_ny.date():
        close = datetime(day.year, day.month, day.day, 17, 0, tzinfo=NY_TZ)
        lo = max(start, close - timedelta(days=2))
        hi = min(end, close)
        if hi > lo:
            total += (hi - lo).total_seconds()
        day += timedelta(days=7)
    return total


def _candle_delay_seconds(last_open: datetime, tf: str, now: datetime) -> float:
    """Retard, en secondes de marché, depuis la fin de la dernière bougie close.

    Le ``time`` OANDA est le début de la bougie : l'âge utile se mesure depuis
    la fin, en retirant la fermeture hebdomadaire.
    """
    candle_end = last_open + _candle_period(tf, last_open)
    if now <= candle_end:
        return 0.0
    return max(0.0, (now - candle_end).total_seconds() - _fx_closed_seconds(candle_end, now))


def _candle_close_after(opened_at: datetime, tf: str, periods: int = 2) -> datetime:
    """Clôture de la n-ième bougie qui suit ``opened_at`` (mois calendaire pour M)."""
    if tf == "M":
        dt = opened_at
        for _ in range(max(1, periods)):
            dt = _add_month(dt)
        return dt
    return opened_at + _TF_PERIODS.get(tf, timedelta(days=1)) * max(1, periods)


def _series_valid_until(df: pd.DataFrame, granularity: str) -> Optional[datetime]:
    """Instant au-delà duquel la série ne contient plus la dernière bougie close.

    Une série dont la dernière bougie a ouvert à ``T`` reste complète jusqu'à la
    clôture de la bougie suivante (``T + 2 périodes``) ; après, une bougie a
    clôturé sans être dans le cache.
    """
    if df is None or df.empty:
        return None
    try:
        last_open = df.index[-1].to_pydatetime()
    except (AttributeError, TypeError, ValueError):
        return None
    return _candle_close_after(last_open, granularity, 2)


def _candle_stale_reason(
    instrument: str, tf: str, last_open: datetime, now: datetime,
    market_closed: bool = False,
) -> Optional[str]:
    """D006 : la dernière bougie close accuse plus d'une période de retard.

    Le retard est mesuré depuis la **fin** de la bougie, fermeture hebdomadaire
    retirée. Tolérance : ``candle_delay_periods`` par défaut, ×3 pour les
    indices/or sur H1/H4/D (pauses intrajournalières non modélisées), et
    ``closed_market_delay_periods`` quand OANDA déclare l'instrument fermé —
    une fermeture normale ne doit pas déclencher D006, une vraie panne si.
    """
    period = _candle_period(tf, last_open).total_seconds()
    # W et M gardent la tolérance standard : 21 jours de retard en hebdo serait absurde.
    wide = _is_index_class(instrument) and tf not in ("W", "M")
    if market_closed and tf not in ("W", "M"):
        factor = CFG.ops.closed_market_delay_periods
    else:
        factor = (
            CFG.ops.index_candle_delay_periods if wide
            else CFG.ops.candle_delay_periods
        )
    delay = _candle_delay_seconds(last_open, tf, now)
    if period > 0 and delay > period * factor:
        return "D006: bougie %s en retard (%.1f h > %.1f h)" % (
            tf, delay / 3600.0, period * factor / 3600.0,
        )
    return None


def _is_index_class(instrument: str) -> bool:
    """Indices et or : mêmes tolérances, faute de calendrier intrajournalier."""
    return instrument in INDICES or instrument == "XAU_USD"


def _price_age_limit(instrument: str, now: datetime) -> float:
    """Âge maximal du prix ; infini hors marché (une cotation ancienne y est normale)."""
    if not is_fx_market_open(now):
        return float("inf")
    limit = CFG.ops.price_max_age_sec
    if _is_index_class(instrument):
        # pas de calendrier intrajournalier : tolérance élargie, comme pour les bougies
        limit *= max(1.0, CFG.ops.index_candle_delay_periods)
    return limit


def _validate_pricing_payload(
    data: Any, instrument: str, now: Optional[datetime] = None,
) -> Tuple[Optional[float], Optional[str]]:
    """Valide une réponse /pricing : ``(mid, motif)``.

    ``mid is None`` ⇒ prix rejeté (instrument étranger, bid/ask incohérent).
    ``mid`` valide avec motif ⇒ prix conservé mais paire dégradée
    (non traitable, horodatage trop ancien).
    """
    if not isinstance(data, dict):
        return None, "D009: réponse de prix invalide"
    prices = data.get("prices")
    if not isinstance(prices, list) or not prices:
        return None, "D009: réponse de prix vide"
    first = prices[0]
    if not isinstance(first, dict):
        return None, "D009: réponse de prix invalide"
    declared = first.get("instrument")
    if declared is not None and declared != instrument:
        return None, "D009: prix d'un autre instrument (%s)" % declared
    mid = _parse_pricing_response(data)
    if mid is None:
        return None, "D009: prix incohérent (bid/ask)"
    if first.get("tradeable") is False:
        # D010 : le marché est fermé (OANDA le dit) ; ce n'est pas une donnée périmée.
        return mid, "D010: marché fermé (prix non traitable)"
    stamp = first.get("time")
    if isinstance(stamp, str) and stamp:
        try:
            parsed = pd.Timestamp(stamp)
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize("UTC")
            reference = pd.Timestamp(now if now is not None else datetime.now(UTC))
            age = (reference - parsed).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return mid, "D008: horodatage du prix illisible"
        limit = _price_age_limit(instrument, reference)
        if age > limit:
            return mid, "D008: prix trop ancien (%.0f s > %.0f s)" % (age, limit)
    return mid, None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — TECHNICAL INDICATORS (NaN-safe)
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_float(value: Any) -> Optional[float]:
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _is_finite_positive(value: Any) -> bool:
    f = _safe_float(value)
    return f is not None and f > 0


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    return pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return _true_range(high, low, close).ewm(alpha=1.0 / n, adjust=False).mean()


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.where(d > 0, 0.0).ewm(alpha=1.0 / n, adjust=False).mean()
    loss = (-d.where(d < 0, 0.0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    gain_pos = gain > 0
    loss_zero = loss == 0
    rsi = rsi.where(~loss_zero, np.where(gain_pos, 100.0, 50.0))
    return rsi


def _dmi(
    high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14
) -> Tuple[Optional[float], Optional[float]]:
    tr = _true_range(high, low, close)
    atr_s = tr.ewm(alpha=1.0 / n, adjust=False).mean()
    up = high.diff()
    dn = -low.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    pdi = 100 * pdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_s.replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1.0 / n, adjust=False).mean() / atr_s.replace(0, np.nan)
    return _safe_float(pdi.iloc[-1]), _safe_float(mdi.iloc[-1])


_ATR_COLUMNS: Final[Tuple[str, ...]] = ("ATR Daily", "ATR H4", "ATR H1", "ATR 15m")


def _fmt_atr(val: Optional[float]) -> Optional[float]:
    """ATR arrondi.

    Seuils inchangés au-dessus de 1. En dessous, **4 chiffres significatifs** :
    l'ancien arrondi à 4 décimales détruisait les ATR intraday (0,00016027 ->
    0,0002, soit 25 % d'erreur).
    """
    if val is None or val <= 0:
        return None
    if val >= 10:
        return round(val, 2)
    if val >= 1:
        return round(val, 3)
    exponent = math.floor(math.log10(val))
    decimals = max(0, 3 - exponent)  # 4 chiffres significatifs
    return round(val, decimals)


def _fmt_atr_text(val: Any) -> str:
    """Texte décimal d'un ATR déjà arrondi — jamais de notation scientifique."""
    number = _safe_float(val)
    if number is None:
        return "—"
    if number == 0:
        return "0"
    text = f"{number:.10f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _fmt_display_num(val: Any) -> str:
    try:
        if pd.isna(val):
            return "—"
    except (TypeError, ValueError):
        pass
    if val is None:
        return "—"
    try:
        xf = float(val)
    except (TypeError, ValueError):
        return str(val)
    if xf.is_integer():
        return str(int(xf))
    return f"{xf:.6f}".rstrip("0").rstrip(".")


def _find_extrema_scipy(
    arr: np.ndarray, wing: int, min_idx: int, prominence: Optional[float], invert: bool,
) -> List[int]:
    target = -arr if invert else arr
    kwargs: Dict[str, Any] = {"distance": max(1, wing)}
    if prominence is not None and prominence > 0:
        kwargs["prominence"] = prominence
    peaks, _ = find_peaks(target, **kwargs)
    n = len(arr)
    return [int(p) for p in peaks if min_idx <= p <= n - wing - 1]


def _find_extrema_fallback(
    arr: np.ndarray, wing: int, min_idx: int, prominence: Optional[float], invert: bool,
) -> List[int]:
    n = len(arr)
    result: List[int] = []
    for i in range(max(min_idx, wing), n - wing):
        window = arr[i - wing: i + wing + 1]
        center = arr[i]
        if invert:
            if center != window.min() or np.sum(window == center) != 1:
                continue
            if prominence is not None and prominence > 0:
                if (window.max() - center) < prominence:
                    continue
        else:
            if center != window.max() or np.sum(window == center) != 1:
                continue
            if prominence is not None and prominence > 0:
                if (center - window.min()) < prominence:
                    continue
        result.append(i)
    return result


def _find_strict_peaks(
    series: pd.Series, wing: int, min_idx: int, prominence: Optional[float] = None,
) -> List[int]:
    arr = series.to_numpy()
    n = len(arr)
    if n < 2 * wing + 1:
        return []
    if np.isnan(arr).any():
        arr = np.nan_to_num(arr, nan=-np.inf)
    # P1-1 : une seule definition, quelle que soit la presence de scipy.
    return _find_extrema_fallback(arr, wing, min_idx, prominence, invert=False)


def _find_strict_troughs(
    series: pd.Series, wing: int, min_idx: int, prominence: Optional[float] = None,
) -> List[int]:
    arr = series.to_numpy()
    n = len(arr)
    if n < 2 * wing + 1:
        return []
    if np.isnan(arr).any():
        arr = np.nan_to_num(arr, nan=np.inf)
    return _find_extrema_fallback(arr, wing, min_idx, prominence, invert=True)


def _compute_trend_indicators(
    c: pd.Series, h: pd.Series, lo: pd.Series,
) -> Tuple[Optional[float], Optional[float], Optional[float], pd.Series]:
    atr_v = _safe_float(_atr(h, lo, c, CFG.ind.atr_period).iloc[-1])
    e_short = _safe_float(_ema(c, CFG.ind.ema_short).iloc[-1])
    e_long_series = _ema(c, CFG.ind.ema_long)
    e_long_cur = _safe_float(e_long_series.iloc[-1])
    return atr_v, e_short, e_long_cur, e_long_series


def _compute_momentum_indicators(
    c: pd.Series,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    rsi_v = _safe_float(_rsi(c, CFG.ind.rsi_period).iloc[-1])
    ema_fast = _ema(c, CFG.ind.macd_fast)
    ema_slow = _ema(c, CFG.ind.macd_slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, CFG.ind.macd_signal)
    return (
        rsi_v,
        _safe_float(macd_line.iloc[-1]),
        _safe_float(signal_line.iloc[-1]),
    )


def _compute_intraday_indicators(
    c: pd.Series,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    period = CFG.ind.ema_intra_period
    lag = (period - 1) // 2
    ema_fast = _safe_float(_ema(c, CFG.ind.intraday_ema_fast).iloc[-1])
    ema_long = _safe_float(_ema(c, period).iloc[-1])
    src_adj = c + (c - c.shift(lag))
    zlema = _safe_float(src_adj.ewm(span=period, adjust=False).mean().iloc[-1])
    return ema_fast, ema_long, zlema


def _build_bundle(
    atr_v: Optional[float], e_short: Optional[float], e_long_cur: Optional[float],
    e_long_series: pd.Series, rsi_v: Optional[float], macd_v: Optional[float],
    signal_v: Optional[float], intra_fast: Optional[float],
    intra_long: Optional[float], zlema_v: Optional[float],
) -> IndicatorBundle:
    has_nan = any(v is None for v in (atr_v, e_short, e_long_cur))
    has_momentum_nan = any(v is None for v in (rsi_v, macd_v, signal_v))
    has_intraday_nan = any(
        v is None for v in (intra_fast, intra_long, zlema_v)
    )
    return IndicatorBundle(
        atr_val=atr_v if atr_v is not None else 0.0,
        ema_short=e_short if e_short is not None else 0.0,
        ema_long_cur=e_long_cur if e_long_cur is not None else 0.0,
        ema_long_series=e_long_series,
        rsi=rsi_v if rsi_v is not None else 50.0,
        macd=macd_v if macd_v is not None else 0.0,
        macd_signal=signal_v if signal_v is not None else 0.0,
        ema_intra_fast=intra_fast if intra_fast is not None else 0.0,
        ema_intra_long=intra_long if intra_long is not None else 0.0,
        zlema=zlema_v if zlema_v is not None else 0.0,
        has_nan=has_nan,
        has_momentum_nan=has_momentum_nan,
        has_intraday_nan=has_intraday_nan,
    )


def compute_indicator_bundle(
    df: pd.DataFrame, intraday: bool,
) -> Optional[IndicatorBundle]:
    if df.empty or len(df) < 30:
        return None
    try:
        h, lo, c = df["High"], df["Low"], df["Close"]
        atr_v, e_short, e_long_cur, e_long_series = _compute_trend_indicators(c, h, lo)
        rsi_v, macd_v, signal_v = _compute_momentum_indicators(c)
        intra_fast = intra_long = zlema_v = None
        if intraday:
            intra_fast, intra_long, zlema_v = _compute_intraday_indicators(c)
        return _build_bundle(
            atr_v, e_short, e_long_cur, e_long_series,
            rsi_v, macd_v, signal_v,
            intra_fast, intra_long, zlema_v,
        )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        _log_incident(
            IncidentCode.DATA_NAN, "indicator computation failed",
            err=type(exc).__name__,
        )
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — RATE LIMITER (atomic dual-bucket)
# ═══════════════════════════════════════════════════════════════════════════════

class _TokenBucket:
    __slots__ = ("_capacity", "_refill_rate", "_tokens", "_last", "_lock")

    def __init__(self, capacity: int, refill_rate: float) -> None:
        self._capacity = float(capacity)
        self._refill_rate = float(refill_rate)
        self._tokens = float(capacity)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_rate)
            self._last = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False

    def refund(self) -> None:
        with self._lock:
            self._tokens = min(self._capacity, self._tokens + 1.0)


class _GlobalRateLimiter:
    _GLOBAL_KEY = "__global__"

    def __init__(self) -> None:
        self._buckets: Dict[str, _TokenBucket] = {
            self._GLOBAL_KEY: _TokenBucket(
                CFG.http.rate_limit_global_burst,
                CFG.http.rate_limit_global_refill_per_sec,
            )
        }
        self._lock = threading.Lock()

    def _get_or_create_bucket(self, instrument: str) -> _TokenBucket:
        with self._lock:
            bucket = self._buckets.get(instrument)
            if bucket is None:
                bucket = _TokenBucket(
                    CFG.http.rate_limit_burst_per_instrument,
                    CFG.http.rate_limit_refill_per_sec,
                )
                self._buckets[instrument] = bucket
            return bucket

    def _try_acquire_dual(self, instrument: str) -> bool:
        inst_bucket = self._get_or_create_bucket(instrument)
        with self._lock:
            global_bucket = self._buckets[self._GLOBAL_KEY]
        if not global_bucket.try_acquire():
            return False
        if not inst_bucket.try_acquire():
            global_bucket.refund()
            return False
        return True

    def acquire(
        self,
        instrument: str,
        deadline: Optional[float] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> bool:
        """Attend un jeton au lieu d'abandonner la requête (P0-1).

        ``deadline`` (``time.monotonic()``) borne l'attente et ``stop_event``
        l'interrompt. ``None`` = pas d'échéance (appel direct, harnais, tests).
        """
        if self._try_acquire_dual(instrument):
            return True
        poll = max(0.005, CFG.http.rate_limit_poll_sec)
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(poll)
            if self._try_acquire_dual(instrument):
                return True


_RATE_LIMITER_INSTANCE: Optional[_GlobalRateLimiter] = None
_RATE_LIMITER_LOCK = threading.Lock()


def _st_rate_limiter_factory() -> _GlobalRateLimiter:
    return _GlobalRateLimiter()


if _STREAMLIT_AVAILABLE:
    _st_rate_limiter: Optional[Callable[[], _GlobalRateLimiter]] = st.cache_resource(
        show_spinner=False,
    )(_st_rate_limiter_factory)
else:
    _st_rate_limiter = None


def _get_rate_limiter() -> _GlobalRateLimiter:
    global _RATE_LIMITER_INSTANCE
    if _STREAMLIT_AVAILABLE and _is_streamlit_runtime() and _st_rate_limiter is not None:
        try:
            return _st_rate_limiter()
        except Exception as e:
            _log_incident(
                IncidentCode.UI_CALLBACK_ERROR,
                "streamlit rate limiter cache failed, falling back",
                err=type(e).__name__,
            )
    if _RATE_LIMITER_INSTANCE is None:
        with _RATE_LIMITER_LOCK:
            if _RATE_LIMITER_INSTANCE is None:
                _RATE_LIMITER_INSTANCE = _GlobalRateLimiter()
    return _RATE_LIMITER_INSTANCE


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — HTTP SESSION REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

class SessionRegistry:
    def __init__(self) -> None:
        self._thread_sessions: Dict[int, requests.Session] = {}
        self._lock = threading.RLock()
        self._closed = False

    def get_for_thread(self) -> requests.Session:
        tid = threading.get_ident()
        with self._lock:
            if self._closed:
                raise RuntimeError("SessionRegistry closed")
            sess = self._thread_sessions.get(tid)
            if sess is None:
                sess = self._build_session()
                self._thread_sessions[tid] = sess
            return sess

    @staticmethod
    def _build_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=CFG.http.retry_total,
            backoff_factor=CFG.http.retry_backoff,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
            # P0-3 : urllib3 ne doit jamais réessayer un 429 de sa propre
            # initiative ; l'application est seule responsable de ce cas.
            respect_retry_after_header=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=CFG.http.pool_maxsize)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            for s in self._thread_sessions.values():
                try:
                    s.close()
                except (OSError, RuntimeError) as exc:
                    _log_incident(
                        IncidentCode.SESSION_CLOSED, "session close failed",
                        level=logging.DEBUG, err=type(exc).__name__,
                    )
            self._thread_sessions.clear()


_SESSION_REGISTRY_INSTANCE: Optional[SessionRegistry] = None
_SESSION_REGISTRY_LOCK = threading.Lock()


def _st_session_registry_factory() -> SessionRegistry:
    return SessionRegistry()


if _STREAMLIT_AVAILABLE:
    _st_session_registry: Optional[Callable[[], SessionRegistry]] = st.cache_resource(
        show_spinner=False,
    )(_st_session_registry_factory)
else:
    _st_session_registry = None


def _new_session_registry() -> SessionRegistry:
    """Registre de sessions d'un run : jamais partage, ferme en fin de run (lot 6)."""
    return SessionRegistry()


def _get_session_registry() -> SessionRegistry:
    global _SESSION_REGISTRY_INSTANCE
    if (
        _STREAMLIT_AVAILABLE
        and _is_streamlit_runtime()
        and _st_session_registry is not None
    ):
        try:
            return _st_session_registry()
        except Exception as e:
            _log_incident(
                IncidentCode.UI_CALLBACK_ERROR, "streamlit session registry cache failed",
                err=type(e).__name__,
            )
    if _SESSION_REGISTRY_INSTANCE is None:
        with _SESSION_REGISTRY_LOCK:
            if _SESSION_REGISTRY_INSTANCE is None:
                _SESSION_REGISTRY_INSTANCE = SessionRegistry()
    return _SESSION_REGISTRY_INSTANCE


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — CACHE ENGINE (LRU, single-flight, TTL-cleaned handoffs)
# ═══════════════════════════════════════════════════════════════════════════════

CacheKey = Tuple[str, AccountHash, str, str, int, int]
LiveOpenKey = Tuple[str, AccountHash, str, str]
PricingKey = Tuple[str, AccountHash, str]


def _hash_account(account_id: str) -> AccountHash:
    h = hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:16]
    return AccountHash(h)


def _defensive_copy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(deep=True)
    try:
        out.attrs = dict(df.attrs)
    except (AttributeError, TypeError):
        out.attrs = {}
    return out


class CandleCache:
    def __init__(self, max_entries: int) -> None:
        self._data: "OrderedDict[CacheKey, Tuple[datetime, pd.DataFrame]]" = OrderedDict()
        self._stale: Dict[CacheKey, Tuple[datetime, pd.DataFrame]] = {}
        self._live_opens: Dict[LiveOpenKey, Tuple[datetime, Optional[float]]] = {}
        self._pricing: Dict[PricingKey, Tuple[datetime, Optional[float]]] = {}
        self._inflight: Dict[CacheKey, threading.Event] = {}
        self._inflight_results: Dict[CacheKey, Tuple[datetime, FetchResult]] = {}
        self._lock = threading.RLock()
        self._max_entries = max_entries

    def _evict_if_needed(self) -> None:
        while len(self._data) > self._max_entries:
            old_key, _ = self._data.popitem(last=False)
            self._stale.pop(old_key, None)

    def _touch(self, key: CacheKey) -> None:
        if key in self._data:
            self._data.move_to_end(key)

    def _cleanup_orphan_handoffs(self) -> None:
        if not self._inflight_results:
            return
        now = datetime.now(UTC)
        ttl = CFG.cache.inflight_result_ttl_sec
        orphans = [
            k for k, (ts, _) in self._inflight_results.items()
            if (now - ts).total_seconds() > ttl
        ]
        for k in orphans:
            self._inflight_results.pop(k, None)
            _log_incident(
                IncidentCode.CACHE_INFLIGHT_LEAKED, "orphan handoff cleaned",
                key=str(k[2:]), level=logging.DEBUG,
            )

    def _build_fresh_result(
        self, entry: Tuple[datetime, pd.DataFrame],
    ) -> FetchResult:
        df = _defensive_copy(entry[1])
        return FetchResult(
            df=df, is_stale=False, fetched_at=entry[0],
        )

    def _build_stale_result(
        self, entry: Tuple[datetime, pd.DataFrame],
    ) -> FetchResult:
        df = _defensive_copy(entry[1])
        return FetchResult(
            df=df, is_stale=True, fetched_at=entry[0],
            error_code=IncidentCode.CACHE_STALE_HIT,
        )

    def get_candles(
        self,
        key: CacheKey,
        ttl: int,
        fetch_fn: Callable[[], FetchResult],
        leader_budget_sec: float,
        stop_event: Optional[threading.Event] = None,
    ) -> FetchResult:
        now = datetime.now(UTC)
        with self._lock:
            self._cleanup_orphan_handoffs()
            entry = self._data.get(key)
            if entry is not None and (now - entry[0]).total_seconds() < ttl:
                # P1-7 : le TTL ne suffit pas ; la série doit encore couvrir la
                # dernière bougie close.
                valid_until = _series_valid_until(entry[1], key[3])
                if valid_until is None or now < valid_until:
                    self._touch(key)
                    return self._build_fresh_result(entry)

            inflight_event = self._inflight.get(key)
            if inflight_event is not None:
                wait_for_event = inflight_event
                start_my_fetch = False
            else:
                wait_for_event = threading.Event()
                self._inflight[key] = wait_for_event
                start_my_fetch = True

        if not start_my_fetch:
            return self._wait_for_leader(
                key, wait_for_event, ttl, leader_budget_sec, stop_event,
            )

        return self._do_fetch_as_leader(key, ttl, now, fetch_fn, wait_for_event)

    def _wait_for_leader(
        self,
        key: CacheKey,
        event: threading.Event,
        ttl: int,
        leader_budget_sec: float,
        stop_event: Optional[threading.Event] = None,
    ) -> FetchResult:
        completed = False
        end = time.monotonic() + max(0.0, leader_budget_sec)
        while True:
            left = end - time.monotonic()
            if left <= 0:
                break
            if event.wait(timeout=min(CFG.http.rate_limit_poll_sec, left)):
                completed = True
                break
            if stop_event is not None and stop_event.is_set():
                break
        if not completed:
            _log_incident(
                IncidentCode.CACHE_LEADER_FAILED, "leader timeout",
                key=str(key[2:]),
            )
        handoff_error: Optional[str] = None
        handoff_code: Optional[IncidentCode] = None
        with self._lock:
            handoff_entry = self._inflight_results.get(key, None)
            if handoff_entry is not None:
                _, handoff = handoff_entry
                if not handoff.df.empty:
                    return FetchResult(
                        df=_defensive_copy(handoff.df),
                        is_stale=handoff.is_stale,
                        fetched_at=handoff.fetched_at,
                    )
                handoff_error = handoff.error
                handoff_code = handoff.error_code
            entry = self._data.get(key)
            if entry is not None:
                # P1-8 : une entrée qui ne couvre plus la dernière bougie close
                # n'est jamais rendue comme fraîche à un suiveur.
                valid_until = _series_valid_until(entry[1], key[3])
                if valid_until is None or datetime.now(UTC) < valid_until:
                    self._touch(key)
                    return self._build_fresh_result(entry)
            stale = self._stale.get(key)
            if stale is not None:
                age = (datetime.now(UTC) - stale[0]).total_seconds()
                if age < ttl * CFG.cache.stale_max_age_multiplier:
                    _log_incident(
                        IncidentCode.CACHE_STALE_HIT, "follower stale fallback",
                        key=str(key[2:]), age_sec=int(age),
                    )
                    return self._build_stale_result(stale)
        if handoff_code is None:
            handoff_code = _reason_code(handoff_error) or IncidentCode.EXECUTOR_TIMEOUT
        return FetchResult(
            df=pd.DataFrame(), is_stale=False,
            error=handoff_error, error_code=handoff_code,
        )

    def _do_fetch_as_leader(
        self,
        key: CacheKey,
        ttl: int,
        now: datetime,
        fetch_fn: Callable[[], FetchResult],
        event: threading.Event,
    ) -> FetchResult:
        result: FetchResult = FetchResult(df=pd.DataFrame(), is_stale=False)
        try:
            try:
                result = fetch_fn()
            except Exception as exc:
                _log_incident(
                    IncidentCode.CACHE_LEADER_FAILED, "leader fetch exception",
                    key=str(key[2:]), err=type(exc).__name__, level=logging.ERROR,
                    exc_info=True,
                )
                result = FetchResult(
                    df=pd.DataFrame(), is_stale=False,
                    error="E999: echec du leader de cache",
                    error_code=IncidentCode.CACHE_LEADER_FAILED,
                )

            if not result.df.empty:
                ts = result.fetched_at or datetime.now(UTC)
                with self._lock:
                    self._data[key] = (ts, result.df)
                    self._stale[key] = (ts, result.df)
                    self._touch(key)
                    self._evict_if_needed()
                    self._inflight_results[key] = (
                        datetime.now(UTC),
                        FetchResult(
                            df=result.df, is_stale=False, fetched_at=ts,
                        ),
                    )
                return FetchResult(
                    df=_defensive_copy(result.df), is_stale=False, fetched_at=ts,
                )

            with self._lock:
                stale = self._stale.get(key)
                if stale is not None:
                    age = (now - stale[0]).total_seconds()
                    if age < ttl * CFG.cache.stale_max_age_multiplier:
                        _log_incident(
                            IncidentCode.CACHE_STALE_HIT, "leader stale fallback",
                            key=str(key[2:]), age_sec=int(age),
                        )
                        stale_result = self._build_stale_result(stale)
                        self._inflight_results[key] = (
                            datetime.now(UTC),
                            FetchResult(
                                df=stale[1], is_stale=True, fetched_at=stale[0],
                            ),
                        )
                        return stale_result
                self._inflight_results[key] = (
                    datetime.now(UTC),
                    FetchResult(
                        df=pd.DataFrame(), is_stale=False, error=result.error,
                    ),
                )
            return FetchResult(
                df=pd.DataFrame(), is_stale=False,
                error=result.error, error_code=result.error_code,
            )
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            event.set()

    def get_live_open(
        self,
        key: LiveOpenKey,
        fetch_fn: Callable[[], Optional[float]],
    ) -> Optional[float]:
        now = datetime.now(UTC)
        with self._lock:
            entry = self._live_opens.get(key)
            if entry is not None:
                ts, value = entry
                age = (now - ts).total_seconds()
                ttl = (
                    CFG.cache.ttl_live_open
                    if value is not None
                    else CFG.cache.ttl_negative_live_open
                )
                if age < ttl:
                    return value
        try:
            value = fetch_fn()
        except Exception as exc:
            _log_incident(
                IncidentCode.PRICING_UNAVAILABLE, "live_open fetch exception",
                err=type(exc).__name__, level=logging.WARNING,
            )
            value = None
        with self._lock:
            self._live_opens[key] = (datetime.now(UTC), value)
        return value

    def get_pricing(
        self,
        key: PricingKey,
        fetch_fn: Callable[[], Optional[float]],
    ) -> Optional[float]:
        now = datetime.now(UTC)
        with self._lock:
            entry = self._pricing.get(key)
            if entry is not None:
                ts, value = entry
                age = (now - ts).total_seconds()
                ttl = (
                    CFG.cache.ttl_pricing_sec
                    if value is not None
                    else CFG.cache.ttl_negative_pricing_sec
                )
                if age < ttl:
                    return value
        try:
            value = fetch_fn()
        except Exception as exc:
            _log_incident(
                IncidentCode.PRICING_UNAVAILABLE, "pricing fetch exception",
                err=type(exc).__name__, level=logging.WARNING,
            )
            value = None
        with self._lock:
            self._pricing[key] = (datetime.now(UTC), value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._stale.clear()
            self._live_opens.clear()
            self._pricing.clear()
            self._inflight.clear()
            self._inflight_results.clear()


_CANDLE_CACHE_INSTANCE: Optional[CandleCache] = None
_CANDLE_CACHE_LOCK = threading.Lock()


def _st_candle_cache_factory() -> CandleCache:
    return CandleCache(max_entries=CFG.cache.max_entries)


if _STREAMLIT_AVAILABLE:
    _st_candle_cache: Optional[Callable[[], CandleCache]] = st.cache_resource(
        show_spinner=False,
    )(_st_candle_cache_factory)
else:
    _st_candle_cache = None


def _context_limiter(ctx: Optional[RunContext]) -> _GlobalRateLimiter:
    """Limiteur du run (resolu hors worker) ou singleton de processus."""
    if ctx is not None and ctx.limiter is not None:
        return ctx.limiter
    return _get_rate_limiter()


def _context_cache(ctx: Optional[RunContext]) -> CandleCache:
    """Cache de bougies du run (resolu hors worker) ou singleton de processus."""
    if ctx is not None and ctx.cache is not None:
        return ctx.cache
    return _get_candle_cache()


def _get_candle_cache() -> CandleCache:
    global _CANDLE_CACHE_INSTANCE
    if (
        _STREAMLIT_AVAILABLE
        and _is_streamlit_runtime()
        and _st_candle_cache is not None
    ):
        try:
            return _st_candle_cache()
        except Exception as e:
            _log_incident(
                IncidentCode.UI_CALLBACK_ERROR, "streamlit candle cache failed",
                err=type(e).__name__,
            )
    if _CANDLE_CACHE_INSTANCE is None:
        with _CANDLE_CACHE_LOCK:
            if _CANDLE_CACHE_INSTANCE is None:
                _CANDLE_CACHE_INSTANCE = CandleCache(max_entries=CFG.cache.max_entries)
    return _CANDLE_CACHE_INSTANCE


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — RUN CONTROL
# ═══════════════════════════════════════════════════════════════════════════════

class _RunController:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current_stop: Optional[threading.Event] = None
        self._current_drained: Optional[threading.Event] = None

    def start_new_run(self) -> threading.Event:
        """Chaque run possède son propre stop_event (N-2).

        Un nouveau scan n'annule plus celui qui tourne : hors interface
        (processus long, harnais) deux analyses simultanées doivent cohabiter.
        """
        ev = threading.Event()
        with self._lock:
            self._current_stop = ev
            self._current_drained = threading.Event()
        return ev

    def finish_run(self, ev: threading.Event) -> None:
        with self._lock:
            if self._current_stop is ev:
                if self._current_drained is not None:
                    self._current_drained.set()
                self._current_stop = None
                self._current_drained = None


_RUN_CONTROLLER_INSTANCE: Optional[_RunController] = None
_RUN_CONTROLLER_LOCK = threading.Lock()


_RUN_CONTROLLER_SESSION_KEY: Final[str] = "_gps_run_controller"


def _get_run_controller() -> _RunController:
    """Un contrôleur PAR SESSION Streamlit : le run d'un utilisateur ne doit
    jamais interrompre celui d'un autre (st.cache_resource = global serveur).
    Hors runtime Streamlit (harnais, CLI) : singleton process."""
    global _RUN_CONTROLLER_INSTANCE
    if _STREAMLIT_AVAILABLE and _is_streamlit_runtime():
        try:
            ctrl = st.session_state.get(_RUN_CONTROLLER_SESSION_KEY)
            if ctrl is None:
                ctrl = _RunController()
                st.session_state[_RUN_CONTROLLER_SESSION_KEY] = ctrl
            return ctrl
        except Exception as e:
            _log_incident(
                IncidentCode.UI_CALLBACK_ERROR, "session run controller failed",
                err=type(e).__name__,
            )
    if _RUN_CONTROLLER_INSTANCE is None:
        with _RUN_CONTROLLER_LOCK:
            if _RUN_CONTROLLER_INSTANCE is None:
                _RUN_CONTROLLER_INSTANCE = _RunController()
    return _RUN_CONTROLLER_INSTANCE


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — DATA LAYER
# ═══════════════════════════════════════════════════════════════════════════════

def _validate_candle_ohlc(row: Mapping[str, float]) -> bool:
    try:
        h, lo, o, c = row["High"], row["Low"], row["Open"], row["Close"]
    except KeyError:
        return False
    for v in (h, lo, o, c):
        if not _is_finite_positive(v):
            return False
    if h < lo:
        return False
    if h < o or h < c:
        return False
    if lo > o or lo > c:
        return False
    return True


def _validate_candle(row: Mapping[str, float], allow_zero_volume: bool) -> bool:
    if not _validate_candle_ohlc(row):
        return False
    try:
        v = float(row.get("Volume", 0))
    except (TypeError, ValueError):
        return False
    if math.isnan(v) or math.isinf(v) or v < 0:
        return False
    if not allow_zero_volume and v == 0:
        return False
    return True


def _validate_dataframe_schema(
    df: pd.DataFrame, instrument: str, granularity: str,
) -> bool:
    if df.empty:
        return False
    missing = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing:
        _log_incident(IncidentCode.DATA_VALIDATION, "missing columns",
                      instrument=instrument, granularity=granularity,
                      missing=",".join(missing))
        return False
    if not isinstance(df.index, pd.DatetimeIndex):
        _log_incident(IncidentCode.DATA_VALIDATION, "non-datetime index",
                      instrument=instrument, granularity=granularity)
        return False
    if not df.index.is_monotonic_increasing:
        _log_incident(IncidentCode.DATA_VALIDATION, "non-monotonic index",
                      instrument=instrument, granularity=granularity)
        return False
    if df.index.has_duplicates:
        _log_incident(IncidentCode.DATA_VALIDATION, "duplicates in index",
                      instrument=instrument, granularity=granularity)
        return False
    return True


def _fallback_bid_ask(candle: Any) -> Optional[Dict[str, float]]:
    if not isinstance(candle, dict):
        return None
    try:
        bid = candle.get("bid")
        ask = candle.get("ask")
        if not isinstance(bid, dict) and not isinstance(ask, dict):
            return None
        mid: Dict[str, float] = {}
        for field_name in ("o", "h", "l", "c"):
            b = bid.get(field_name) if isinstance(bid, dict) else None
            a = ask.get(field_name) if isinstance(ask, dict) else None
            bf = _safe_float(b) if b is not None else None
            af = _safe_float(a) if a is not None else None
            if bf is not None and af is not None:
                mid[field_name] = (bf + af) / 2.0
            elif bf is not None:
                mid[field_name] = bf
            elif af is not None:
                mid[field_name] = af
            else:
                return None
        return mid
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def _extract_mid_dict(candle: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    mid_raw = candle.get("mid") if isinstance(candle, Mapping) else None
    if isinstance(mid_raw, dict):
        try:
            out: Dict[str, float] = {}
            for k in ("o", "h", "l", "c"):
                f = _safe_float(mid_raw.get(k))
                if f is None:
                    return _fallback_bid_ask(candle)
                out[k] = f
            return out
        except (KeyError, TypeError, ValueError):
            pass
    return _fallback_bid_ask(candle)


def _parse_candle_row(
    candle: Mapping[str, Any], allow_zero_volume: bool,
) -> Optional[Dict[str, Any]]:
    if not isinstance(candle, Mapping):
        return None
    mid = _extract_mid_dict(candle)
    if mid is None:
        return None
    volume_raw = candle.get("volume", 0)
    volume = _safe_float(volume_raw)
    if volume is None or volume < 0:
        volume = 0.0

    time_raw = candle.get("time")
    if not isinstance(time_raw, str) or not time_raw:
        return None

    row = {
        "date":   time_raw,
        "Open":   mid["o"],
        "High":   mid["h"],
        "Low":    mid["l"],
        "Close":  mid["c"],
        "Volume": volume,
    }
    if not _validate_candle(row, allow_zero_volume):
        return None
    return row


_TO_BUCKET_SEC: Final[Mapping[str, int]] = {
    "M15": 900, "H1": 3600, "H4": 14400, "D": 86400,
    "W": 604800, "M": 2678400,
}


def _to_bucket(to_iso: Optional[str], granularity: str) -> int:
    """CACHE-02: bucket ``to`` by TF period so replay/backtest callers
    can never share a cache slot with a now-caller, while normal runs
    (to = now) keep warm-cache hits within the same bucket."""
    if to_iso is None:
        return -1
    try:
        dtv = datetime.fromisoformat(to_iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError, TypeError):
        return 0
    step = _TO_BUCKET_SEC.get(granularity, 3600)
    return int(dtv.timestamp() // step)


def _parse_oanda_json(
    raw_json: Any, instrument: str, granularity: str, include_incomplete: bool,
) -> Tuple[List[Dict[str, Any]], int]:
    if not isinstance(raw_json, dict):
        _log_incident(IncidentCode.JSON_INVALID, "root not dict",
                      instrument=instrument, granularity=granularity)
        return [], 0
    candles = raw_json.get("candles", [])
    if not isinstance(candles, list):
        _log_incident(IncidentCode.JSON_INVALID, "candles not list",
                      instrument=instrument, granularity=granularity)
        return [], 0

    is_index = instrument in INDICES

    rows: List[Dict[str, Any]] = []
    total = 0
    errors = 0

    for candle in candles:
        if not isinstance(candle, dict):
            errors += 1
            total += 1
            continue
        if not include_incomplete and not candle.get("complete"):
            continue
        total += 1
        # Volume=0 n'est légitime que si LA BOUGIE elle-même est tombée hors
        # marché — pas si le marché est fermé au moment de l'appel API. Un
        # flag global basé sur "maintenant" relâcherait la validation pour
        # tout le lot (potentiellement des mois d'historique) dès que le scan
        # tourne un week-end ou en dehors des heures de marché.
        candle_dt = None
        time_raw = candle.get("time")
        if isinstance(time_raw, str):
            try:
                ts = pd.Timestamp(time_raw)
                candle_dt = (ts.tz_localize("UTC") if ts.tzinfo is None else ts).to_pydatetime()
            except (ValueError, TypeError):
                candle_dt = None
        market_open_at_candle = (
            is_fx_market_open(candle_dt) if candle_dt is not None else True
        )
        allow_zero_volume = is_index or not market_open_at_candle
        row = _parse_candle_row(candle, allow_zero_volume)
        if row is None:
            errors += 1
            continue
        rows.append(row)

    if total > 0:
        error_rate = errors / total
        if error_rate > 0.10:
            _log_incident(
                IncidentCode.JSON_INVALID, "high candle parse error rate",
                instrument=instrument, granularity=granularity,
                total=total, failed=errors, error_rate=f"{error_rate:.1%}",
            )
    return rows, errors


def _parse_retry_after(headers: Mapping[str, str], default: float = 5.0) -> float:
    """Retry-After en secondes ; une date HTTP retombe sur ``default``."""
    try:
        raw = headers.get("Retry-After")
    except AttributeError:
        return default
    if raw is None:
        return default
    try:
        return max(0.0, float(str(raw).strip()))
    except (TypeError, ValueError):
        return default


def _sleep_interruptible(seconds: float, stop_event: Optional[threading.Event]) -> bool:
    """Attente bornée et annulable ; rend False si ``stop_event`` est armé."""
    end = time.monotonic() + max(0.0, seconds)
    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        left = end - time.monotonic()
        if left <= 0:
            return True
        time.sleep(min(left, max(0.005, CFG.http.rate_limit_poll_sec)))


def _request_with_limits(
    url: str,
    headers: Mapping[str, str],
    params: Mapping[str, Any],
    registry: SessionRegistry,
    instrument: str,
    granularity: str,
    ctx: RunContext,
) -> Tuple[Optional[requests.Response], Optional[str]]:
    """Acquiert un jeton, envoie la requête, et gère seul les 429 (P0-1/2/3).

    Un 429 est réessayé au plus ``retry_429_max_attempts`` fois, après
    ``Retry-After`` plafonné à ``retry_429_max_wait_sec`` et toujours borné par
    l'échéance du run. Aucun refroidissement global : une seule réponse 429 ne
    fait plus échouer les autres paires.
    """
    attempt = 0
    while True:
        if ctx.cancelled():
            return None, "E051: run annulé"
        if ctx.remaining() <= 0:
            return None, "E050: budget de run épuisé"
        if not _context_limiter(ctx).acquire(instrument, ctx.deadline, ctx.stop_event):
            if ctx.cancelled():
                return None, "E051: run annulé pendant l'attente d'un jeton"
            return None, "E050: budget de run épuisé pendant l'attente d'un jeton"
        timeout = min(CFG.http.timeout_sec, max(0.5, ctx.remaining()))
        response, error = _execute_oanda_request(
            url, headers, params, registry, instrument, granularity, timeout,
        )
        if response is None:
            return None, error
        status = response.status_code
        if status == 200:
            return response, None
        if status == 429:
            attempt += 1
            if attempt >= CFG.http.retry_429_max_attempts:
                _log_incident(
                    IncidentCode.HTTP_RATELIMIT, "OANDA 429 persistant",
                    instrument=instrument, granularity=granularity,
                    attempts=attempt,
                )
                return None, f"E003: 429 persistant après {attempt} essais"
            delay = min(
                _parse_retry_after(response.headers),
                CFG.http.retry_429_max_wait_sec,
            )
            delay = min(delay, max(0.0, ctx.remaining() - 0.05))
            if delay <= 0.0:
                return None, "E003: 429 sans budget d'attente restant"
            _log_incident(
                IncidentCode.HTTP_RATELIMIT, "OANDA 429, nouvel essai",
                instrument=instrument, granularity=granularity,
                attempt=attempt, wait_sec=round(delay, 3),
            )
            if not _sleep_interruptible(delay, ctx.stop_event):
                return None, "E051: run annulé pendant l'attente 429"
            continue
        if status in (401, 403):
            _log_incident(
                IncidentCode.HTTP_AUTH, "OANDA auth failure",
                instrument=instrument, granularity=granularity,
                status=status, level=logging.ERROR,
            )
            return None, f"E004: authentification refusée ({status})"
        _log_incident(
            IncidentCode.HTTP_ERROR, "OANDA non-200",
            instrument=instrument, granularity=granularity, status=status,
        )
        return None, f"E002: HTTP {status}"


def _execute_oanda_request(
    url: str,
    headers: Mapping[str, str],
    params: Mapping[str, Any],
    registry: SessionRegistry,
    instrument: str,
    granularity: str,
    timeout_sec: float,
) -> Tuple[Optional[requests.Response], Optional[str]]:
    try:
        session = registry.get_for_thread()
    except RuntimeError:
        return None, "E052: registre de sessions fermé"
    try:
        return session.get(url, headers=headers, params=params,
                           timeout=timeout_sec), None
    except requests.exceptions.Timeout:
        _log_incident(IncidentCode.HTTP_TIMEOUT, "OANDA timeout",
                      instrument=instrument, granularity=granularity,
                      timeout_sec=round(timeout_sec, 3))
        return None, "E001: délai d'attente dépassé"
    except requests.exceptions.RequestException as e:
        _log_incident(IncidentCode.HTTP_ERROR, "OANDA request exception",
                      instrument=instrument, granularity=granularity,
                      err=type(e).__name__)
        return None, f"E002: erreur réseau ({type(e).__name__})"


def _fetch_candles_raw(
    instrument: str,
    granularity: str,
    count: int,
    account_id: str,
    access_token: SecretToken,
    registry: SessionRegistry,
    include_incomplete: bool = False,
    to_iso: Optional[str] = None,
    ctx: Optional[RunContext] = None,
) -> FetchResult:
    ctx = ctx if ctx is not None else _new_context()

    url = f"{OANDA_API_URL}/v3/accounts/{account_id}/instruments/{instrument}/candles"
    headers = {"Authorization": f"Bearer {access_token.reveal()}"}
    params: Dict[str, Any] = {
        "granularity": granularity, "count": count, "price": "M",
    }
    if to_iso is not None:
        params["to"] = to_iso

    r, error = _request_with_limits(
        url, headers, params, registry, instrument, granularity, ctx,
    )
    if r is None:
        return FetchResult(df=pd.DataFrame(), error=error, error_code=_reason_code(error))

    try:
        raw_json = r.json()
    except ValueError:
        _log_incident(IncidentCode.JSON_INVALID, "OANDA invalid JSON",
                      instrument=instrument, granularity=granularity)
        return FetchResult(
            df=pd.DataFrame(), error="E010: JSON invalide",
            error_code=IncidentCode.JSON_INVALID,
        )

    rows, dropped = _parse_oanda_json(
        raw_json, instrument, granularity, include_incomplete,
    )
    if not rows:
        return FetchResult(
            df=pd.DataFrame(), error="E020: aucune bougie exploitable",
            error_code=IncidentCode.DATA_INSUFFICIENT,
        )

    df = pd.DataFrame(rows)
    n_before = len(df)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        return FetchResult(
            df=pd.DataFrame(), error="E022: horodatages invalides",
            error_code=IncidentCode.DATA_VALIDATION,
        )
    df = df.set_index("date").sort_index()

    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    dropped += n_before - len(df)

    if not _validate_dataframe_schema(df, instrument, granularity):
        return FetchResult(
            df=pd.DataFrame(), error="E022: schéma de bougies invalide",
            error_code=IncidentCode.DATA_VALIDATION,
        )

    df.attrs["instrument"] = instrument
    df.attrs["granularity"] = granularity
    df.attrs["dropped_bars"] = max(0, int(dropped))

    return FetchResult(
        df=df,
        is_stale=False,
        fetched_at=datetime.now(UTC),
    )


def _parse_pricing_response(data: Any) -> Optional[float]:
    if not isinstance(data, dict):
        return None
    prices = data.get("prices")
    if not isinstance(prices, list) or not prices:
        return None
    p = prices[0]
    if not isinstance(p, dict):
        return None
    bids = p.get("bids")
    asks = p.get("asks")
    if not isinstance(bids, list) or not bids:
        return None
    if not isinstance(asks, list) or not asks:
        return None
    try:
        b0 = bids[0]
        a0 = asks[0]
        if not isinstance(b0, dict) or not isinstance(a0, dict):
            return None
        bid = _safe_float(b0.get("price"))
        ask = _safe_float(a0.get("price"))
        if bid is None or ask is None or bid <= 0 or ask <= 0:
            return None
        if bid >= ask:
            # P0-6 : une cotation inversée (bid >= ask) est incohérente.
            return None
        mid = (bid + ask) / 2.0
        if math.isnan(mid) or math.isinf(mid) or mid <= 0:
            return None
        return mid
    except (TypeError, IndexError):
        return None


def fetch_pricing_mid(
    instrument: str,
    account_id: str,
    account_hash: AccountHash,
    access_token: SecretToken,
    registry: SessionRegistry,
    ctx: Optional[RunContext] = None,
    notes: Optional[Dict[str, str]] = None,
) -> Optional[float]:
    key: PricingKey = (_OANDA_ENV, account_hash, instrument)
    ctx = ctx if ctx is not None else _new_context()

    def _fetch() -> Optional[float]:
        url = f"{OANDA_API_URL}/v3/accounts/{account_id}/pricing"
        headers = {"Authorization": f"Bearer {access_token.reveal()}"}
        params = {"instruments": instrument}
        r, error = _request_with_limits(
            url, headers, params, registry, instrument, "pricing", ctx,
        )
        if r is None:
            _log_incident(IncidentCode.PRICING_UNAVAILABLE, "pricing fetch failed",
                          instrument=instrument, reason=error or "inconnu")
            return None
        try:
            data = r.json()
        except ValueError:
            return None
        mid, code = _validate_pricing_payload(data, instrument)
        if notes is not None and code is not None:
            notes["spot"] = code
        return mid

    return _context_cache(ctx).get_pricing(key, _fetch)


def fetch_cached(
    instrument: str,
    granularity: str,
    count: int,
    account_id: str,
    account_hash: AccountHash,
    access_token: SecretToken,
    registry: SessionRegistry,
    to_iso: Optional[str] = None,
    ctx: Optional[RunContext] = None,
) -> FetchResult:
    key: CacheKey = (
        _OANDA_ENV, account_hash, instrument, granularity, count,
        _to_bucket(to_iso, granularity),
    )
    ttl = _CACHE_TTL.get(granularity, CFG.cache.ttl_default)
    leader_budget = CFG.http.timeout_sec * (CFG.http.retry_total + 1) * 1.5 + 5.0
    if ctx is not None:
        leader_budget = max(0.05, min(leader_budget, ctx.remaining()))
    return _context_cache(ctx).get_candles(
        key,
        ttl,
        lambda: _fetch_candles_raw(
            instrument, granularity, count, account_id, access_token, registry,
            include_incomplete=False, to_iso=to_iso, ctx=ctx,
        ),
        leader_budget_sec=leader_budget,
        stop_event=ctx.stop_event if ctx is not None else None,
    )


def fetch_live_open(
    instrument: str,
    granularity: str,
    account_id: str,
    account_hash: AccountHash,
    access_token: SecretToken,
    registry: SessionRegistry,
    ctx: Optional[RunContext] = None,
) -> Optional[float]:
    key: LiveOpenKey = (_OANDA_ENV, account_hash, instrument, granularity)
    ctx = ctx if ctx is not None else _new_context()

    def _fetch() -> Optional[float]:
        result = _fetch_candles_raw(
            instrument, granularity, 1, account_id, access_token, registry,
            include_incomplete=True, ctx=ctx,
        )
        if result.df.empty:
            return None
        try:
            last_ts = result.df.index[-1]
            now = datetime.now(UTC)
            max_age = _LIVE_OPEN_MAX_AGE.get(granularity, pd.Timedelta(days=1))
            if (now - last_ts) > max_age:
                return None
            return _safe_float(result.df["Open"].iloc[-1])
        except (IndexError, ValueError, TypeError, KeyError):
            return None

    return _context_cache(ctx).get_live_open(key, _fetch)


def _build_tf_specs() -> Dict[str, Tuple[str, int, int]]:
    return {
        "M":   ("M",   150, CFG.bars.min_bars_m),
        "W":   ("W",   250, CFG.bars.min_bars_w),
        "D":   ("D",   300, CFG.bars.min_bars_d),
        "4H":  ("H4",  300, CFG.bars.min_bars_h4),
        "1H":  ("H1",  300, CFG.bars.min_bars_h1),
        "15m": ("M15", 300, CFG.bars.min_bars_15m),
    }


def _fetch_one_tf(
    instrument: str,
    tf: str,
    spec: Tuple[str, int, int],
    account_id: str,
    account_hash: AccountHash,
    access_token: SecretToken,
    registry: SessionRegistry,
    snapshot_to_iso: Optional[str],
    ctx: Optional[RunContext] = None,
) -> Tuple[Optional[FetchResult], Optional[str], Optional[IncidentCode]]:
    gran, count, min_bars = spec
    result = fetch_cached(
        instrument, gran, count, account_id, account_hash, access_token, registry,
        to_iso=snapshot_to_iso, ctx=ctx,
    )
    if result.df.empty:
        return None, result.error or f"E020: aucune donnée sur {tf}", result.error_code
    if len(result.df) < min_bars:
        _log_incident(IncidentCode.DATA_INSUFFICIENT, "bars below minimum",
                      instrument=instrument, tf=tf,
                      bars=len(result.df), min_bars=min_bars)
        return None, f"E021: bougies insuffisantes sur {tf} ({len(result.df)} < {min_bars})", IncidentCode.DATA_INSUFFICIENT
    return result, None, None


def fetch_all_data(
    instrument: str,
    account_id: str,
    account_hash: AccountHash,
    access_token: SecretToken,
    registry: SessionRegistry,
    stop_event: threading.Event,
    snapshot_to_iso: Optional[str],
    ctx: Optional[RunContext] = None,
) -> Dict[str, Any]:
    ctx = ctx if ctx is not None else _new_context(stop_event)
    specs = _build_tf_specs()
    cache: Dict[str, Any] = {
        "_snapshot_per_tf": {},
        "_stale_tfs": [],
        "is_incomplete": False,
        "error_reason": None,
        "error_code": None,
    }

    for tf, spec in specs.items():
        if ctx.cancelled():
            cache["is_incomplete"] = True
            cache["error_reason"] = "E051: run annulé"
            cache["error_code"] = IncidentCode.EXECUTOR_CANCEL
            return cache

        result, err, err_code = _fetch_one_tf(
            instrument, tf, spec, account_id, account_hash, access_token,
            registry, snapshot_to_iso, ctx,
        )
        if result is None:
            cache["is_incomplete"] = True
            cache["error_reason"] = err
            cache["error_code"] = err_code
            return cache

        cache[tf] = result.df
        cache["_snapshot_per_tf"][tf] = result.fetched_at or datetime.now(UTC)
        if result.is_stale:
            cache["_stale_tfs"].append(tf)

    if ctx.cancelled():
        cache["is_incomplete"] = True
        cache["error_reason"] = "E051: run annulé"
        cache["error_code"] = IncidentCode.EXECUTOR_CANCEL
        return cache

    snapshot_missing = False
    try:
        run_start = datetime.fromisoformat(
            snapshot_to_iso.replace("Z", "+00:00")
        )
    except (ValueError, AttributeError, TypeError):
        run_start = None
        # C3 : sans snapshot de référence, la dérive n'est pas mesurable. On la
        # considère comme dépassée (fail-safe) au lieu de désactiver le contrôle.
        _log_incident(
            IncidentCode.DATA_VALIDATION,
            "snapshot_to_iso absent — drift control disabled",
            instrument=instrument, level=logging.WARNING,
        )
        snapshot_missing = True
    fresh = [
        v for v in cache["_snapshot_per_tf"].values()
        if v is not None and (run_start is None or v >= run_start)
    ]
    cache["_snapshot_drift_sec"] = (
        (max(fresh) - min(fresh)).total_seconds() if len(fresh) >= 2 else 0.0
    )
    cache["_snapshot_drift_exceeded"] = (
        snapshot_missing
        or cache["_snapshot_drift_sec"] > CFG.ops.snapshot_drift_max_sec
    )

    cache["_spot_mid"] = fetch_pricing_mid(
        instrument, account_id, account_hash, access_token, registry, ctx,
        notes=cache.setdefault("_price_notes", {}),
    )
    cache["_week_open"] = fetch_live_open(
        instrument, "W", account_id, account_hash, access_token, registry, ctx,
    )
    cache["_day_open"] = fetch_live_open(
        instrument, "D", account_id, account_hash, access_token, registry, ctx,
    )
    return cache


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 13 — VOTING REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class VoteSpec:
    uid: str
    fn: Callable
    critical: bool = False


class VoteRegistry:
    def __init__(self) -> None:
        self._votes: Dict[str, VoteSpec] = {}
        self._order: List[str] = []
        self._lock = threading.RLock()

    def register(self, uid: str, critical: bool = False) -> Callable:
        def decorator(fn: Callable) -> Callable:
            with self._lock:
                existing = self._votes.get(uid)
                if existing is not None and existing.fn is not fn:
                    raise ValueError(
                        f"VoteRegistry: double register of uid={uid!r} "
                        f"with different callable"
                    )
                if existing is None:
                    self._order.append(uid)
                self._votes[uid] = VoteSpec(uid=uid, fn=fn, critical=critical)
            return fn
        return decorator

    def all_votes(self) -> List[VoteSpec]:
        with self._lock:
            return [self._votes[uid] for uid in self._order]


DAILY_VOTES: Final[VoteRegistry] = VoteRegistry()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 14 — ATOMIC VOTES
# ═══════════════════════════════════════════════════════════════════════════════

def _check_swing_structure_alignment(
    last_highs: List[float], last_lows: List[float],
) -> Tuple[bool, bool]:
    all_hh = all(last_highs[i] > last_highs[i - 1] for i in range(1, len(last_highs)))
    all_hl = all(last_lows[i] > last_lows[i - 1] for i in range(1, len(last_lows)))
    all_lh = all(last_highs[i] < last_highs[i - 1] for i in range(1, len(last_highs)))
    all_ll = all(last_lows[i] < last_lows[i - 1] for i in range(1, len(last_lows)))
    return (all_hh and all_hl, all_lh and all_ll)


@DAILY_VOTES.register(uid="swing_structure", critical=True)
def _vote_swing_structure(
    h: pd.Series, lo: pd.Series, _c: pd.Series, ctx: Mapping[str, Any],
) -> VoteSignal:
    name = "swing_structure"
    wing = CFG.ind.pivot_wing
    if len(h) < 2 * wing + CFG.ind.max_pivot_age + 1:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_swing_structure,
                          0.9, False, f"série trop courte ({len(h)})")

    atr_val = ctx.get("atr_val", 0.0)
    prominence = atr_val * CFG.ind.pivot_prominence_atr_ratio if atr_val > 0 else None
    min_idx = max(0, len(h) - CFG.ind.max_pivot_age)

    sh = _find_strict_peaks(h, wing, min_idx, prominence)
    sl = _find_strict_troughs(lo, wing, min_idx, prominence)

    min_conf = CFG.ind.pivot_min_confirmations
    if len(sh) < min_conf or len(sl) < min_conf:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_swing_structure,
                          0.9, False, f"pivots insuf sh={len(sh)} sl={len(sl)}")

    last_highs = [float(h.iloc[i]) for i in sh[-min_conf:]]
    last_lows = [float(lo.iloc[i]) for i in sl[-min_conf:]]

    is_bull, is_bear = _check_swing_structure_alignment(last_highs, last_lows)

    if is_bull:
        return VoteSignal(name, Direction.BULLISH, CFG.vote.weight_swing_structure,
                          0.9, True, f"{min_conf}xHH+{min_conf}xHL")
    if is_bear:
        return VoteSignal(name, Direction.BEARISH, CFG.vote.weight_swing_structure,
                          0.9, True, f"{min_conf}xLH+{min_conf}xLL")
    return VoteSignal(name, Direction.RANGE, CFG.vote.weight_swing_structure,
                      0.9, False, "structure non confirmée")


@DAILY_VOTES.register(uid="ema_stack")
def _vote_ema_stack(_h, _lo, _c, ctx: Mapping[str, Any]) -> VoteSignal:
    name = "ema_stack"
    cur_struct = ctx.get("cur_struct")
    cur = (
        cur_struct if cur_struct is not None else ctx.get("cur")
    )
    e21 = ctx.get("e21")
    e50_cur = ctx.get("e50_cur")
    if cur is None or e21 is None or e50_cur is None:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_ema_stack,
                          0.75, False, "NaN/missing EMA")
    if cur > e21 > e50_cur:
        return VoteSignal(name, Direction.BULLISH, CFG.vote.weight_ema_stack,
                          0.75, True, "cur>e21>e50")
    if cur < e21 < e50_cur:
        return VoteSignal(name, Direction.BEARISH, CFG.vote.weight_ema_stack,
                          0.75, True, "cur<e21<e50")
    return VoteSignal(name, Direction.RANGE, CFG.vote.weight_ema_stack,
                      0.75, False, "stack non aligné")


@DAILY_VOTES.register(uid="weekly_open")
def _vote_weekly_open(_h, _lo, _c, ctx: Mapping[str, Any]) -> VoteSignal:
    name = "weekly_open"
    cur = ctx.get("cur")
    wo = ctx.get("current_week_open")
    if cur is None or wo is None:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_weekly_open,
                          0.0, False, "current_W ou spot indisponible")
    if cur > wo:
        return VoteSignal(name, Direction.BULLISH, CFG.vote.weight_weekly_open,
                          0.90, True, "spot>wo")
    if cur < wo:
        return VoteSignal(name, Direction.BEARISH, CFG.vote.weight_weekly_open,
                          0.90, True, "spot<wo")
    return VoteSignal(name, Direction.RANGE, CFG.vote.weight_weekly_open,
                      0.90, False, "spot==wo")


def _vote_prev_midpoint_indices(
    h_j1: float, lo_j1: float, c_j1: float, ctx: Mapping[str, Any],
    direction: Direction,
) -> VoteSignal:
    name = "prev_midpoint"
    rng = h_j1 - lo_j1
    if rng <= 0:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "range nul")
    try:
        o_j1 = _safe_float(ctx["df_daily"]["Open"].iloc[-1])
        if o_j1 is None:
            return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                              0.0, False, "Open J-1 NaN")
    except (KeyError, IndexError, ValueError, TypeError):
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "Open J-1 inaccessible")
    body_ratio = abs(c_j1 - o_j1) / rng
    if body_ratio < CFG.vote.body_range_strong:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, f"body/range={body_ratio:.2f}")
    rel = min(0.80, 0.60 + (body_ratio - CFG.vote.body_range_strong) * 0.5)
    return VoteSignal(name, direction, CFG.vote.weight_prev_midpoint,
                      rel, True, f"body/range={body_ratio:.2f}")


def _vote_prev_midpoint_fx(
    vol: Optional[pd.Series], direction: Direction,
) -> VoteSignal:
    name = "prev_midpoint"
    if vol is None or vol.empty:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "no_vol_data")
    try:
        vol_j1 = _safe_float(vol.iloc[-1])
        if vol_j1 is None or vol_j1 <= 0:
            return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                              0.0, False, "vol J-1 nul/NaN")
        vol_ref = vol.iloc[:-1]
        vol_ref = vol_ref[vol_ref > 0]
        if len(vol_ref) < 20:
            return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                              0.0, False, "vol_history<20")
        vol_ma = _safe_float(vol_ref.iloc[-20:].mean())
        if vol_ma is None or vol_ma <= 0:
            return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                              0.0, False, "vol_ma invalide")
        vol_ratio = vol_j1 / vol_ma
        if vol_ratio <= CFG.vote.volume_ratio_min_midpoint:
            return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                              0.0, False, f"vol_ratio={vol_ratio:.2f}")
        reliability = min(0.80, 0.65 + (vol_ratio - 1.0) * 0.05)
        return VoteSignal(name, direction, CFG.vote.weight_prev_midpoint,
                          reliability, True, f"vol_ratio={vol_ratio:.2f}")
    except (TypeError, ValueError, IndexError):
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "vol_err")


@DAILY_VOTES.register(uid="prev_midpoint")
def _vote_prev_midpoint(
    h: pd.Series, lo: pd.Series, c: pd.Series, ctx: Mapping[str, Any],
) -> VoteSignal:
    name = "prev_midpoint"
    if len(c) < 1:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "série vide")
    instrument = ctx.get("instrument", "")
    is_index = instrument in INDICES

    h_j1 = _safe_float(h.iloc[-1])
    lo_j1 = _safe_float(lo.iloc[-1])
    c_j1 = _safe_float(c.iloc[-1])
    if h_j1 is None or lo_j1 is None or c_j1 is None:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "NaN OHLC")
    mid_j1 = (h_j1 + lo_j1) / 2.0
    if c_j1 == mid_j1:
        # P1-6 : clôture pile au milieu — pas de direction, pas de vote.
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_prev_midpoint,
                          0.0, False, "clôture == milieu")
    direction = Direction.BULLISH if c_j1 > mid_j1 else Direction.BEARISH

    if is_index or instrument == "XAU_USD":
        return _vote_prev_midpoint_indices(h_j1, lo_j1, c_j1, ctx, direction)
    return _vote_prev_midpoint_fx(ctx.get("vol_series"), direction)


@DAILY_VOTES.register(uid="ema50_slope")
def _vote_ema50_slope(_h, _lo, _c, ctx: Mapping[str, Any]) -> VoteSignal:
    name = "ema50_slope"
    e50 = ctx.get("e50")
    atr_val = ctx.get("atr_val")
    threshold = CFG.vote.ema50_slope_threshold
    if e50 is None or len(e50) < 6 or atr_val is None or atr_val <= 0:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_ema50_slope,
                          0.70, False, "données insuffisantes")
    val_now = _safe_float(e50.iloc[-1])
    val_back = _safe_float(e50.iloc[-6])
    if val_now is None or val_back is None:
        return VoteSignal(name, Direction.RANGE, CFG.vote.weight_ema50_slope,
                          0.70, False, "NaN EMA")
    slope_ratio = (val_now - val_back) / atr_val
    if slope_ratio > threshold:
        return VoteSignal(name, Direction.BULLISH, CFG.vote.weight_ema50_slope,
                          0.70, True, f"slope={slope_ratio:.3f}")
    if slope_ratio < -threshold:
        return VoteSignal(name, Direction.BEARISH, CFG.vote.weight_ema50_slope,
                          0.70, True, f"slope={slope_ratio:.3f}")
    return VoteSignal(name, Direction.RANGE, CFG.vote.weight_ema50_slope,
                      0.70, False, f"slope={slope_ratio:.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 15 — AGGREGATOR
# ═══════════════════════════════════════════════════════════════════════════════

# P1-5 : poids nominal par vote, pour qu'un vote en erreur reste au denominateur.
_VOTE_WEIGHT_BY_UID: Final[Mapping[str, float]] = {
    "swing_structure": CFG.vote.weight_swing_structure,
    "ema_stack": CFG.vote.weight_ema_stack,
    "weekly_open": CFG.vote.weight_weekly_open,
    "prev_midpoint": CFG.vote.weight_prev_midpoint,
    "ema50_slope": CFG.vote.weight_ema50_slope,
}

_VOTE_NOMINAL_RELIABILITY: Final[Mapping[str, float]] = {
    "swing_structure": 0.9, "ema_stack": 0.75, "weekly_open": 0.9,
    "prev_midpoint": 0.8, "ema50_slope": 0.7,
}
_VOTE_NOMINAL_RELIABILITY_DEFAULT: Final[float] = 0.7


def _aggregate_votes(
    votes: Tuple[VoteSignal, ...], atr_val: float, degraded: bool,
) -> DailyTrendResult:
    bull_score = sum(v.weight * v.reliability for v in votes
                     if v.fired and v.direction == Direction.BULLISH)
    bear_score = sum(v.weight * v.reliability for v in votes
                     if v.fired and v.direction == Direction.BEARISH)
    fired_possible = sum(v.weight * v.reliability for v in votes if v.fired)
    possible_mass = sum(
        # un vote en erreur porte un poids nul : sa masse nominale doit rester
        # au denominateur, sinon la force augmente quand un vote echoue.
        (v.weight if v.weight > 0 else _VOTE_WEIGHT_BY_UID.get(v.name, 0.0))
        * _VOTE_NOMINAL_RELIABILITY.get(
            v.name, _VOTE_NOMINAL_RELIABILITY_DEFAULT,
        )
        for v in votes
    )
    winning_score = max(bull_score, bear_score)
    min_votes_met = winning_score >= CFG.vote.min_reliable_score

    if bull_score == bear_score or not min_votes_met:
        return DailyTrendResult(
            Direction.RANGE, CFG.vote.strength_min_range, atr_val,
            votes, degraded,
        )
    direction = Direction.BULLISH if bull_score > bear_score else Direction.BEARISH
    denom = max(fired_possible, possible_mass)
    ratio = winning_score / denom if denom > 0 else 0.0
    strength = int(min(
        CFG.vote.strength_max,
        max(CFG.vote.strength_min_range, ratio * CFG.vote.strength_scaler),
    ))
    return DailyTrendResult(
        direction, strength, atr_val, votes, degraded,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 16 — TREND ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def _run_daily_votes(
    h: pd.Series, lo: pd.Series, c: pd.Series, ctx: Mapping[str, Any],
    instrument: str,
) -> Tuple[List[VoteSignal], bool]:
    raw_votes: List[VoteSignal] = []
    degraded = False
    for spec in DAILY_VOTES.all_votes():
        try:
            v = spec.fn(h, lo, c, ctx)
            if not isinstance(v, VoteSignal):
                raise TypeError(f"Vote {spec.uid} bad return")
        except Exception as exc:
            _log_incident(
                IncidentCode.VOTE_CRITICAL_ERROR if spec.critical
                else IncidentCode.VOTE_ERROR,
                f"vote {spec.uid} error",
                instrument=instrument, err=type(exc).__name__,
                level=logging.ERROR if spec.critical else logging.WARNING,
            )
            v = VoteSignal(spec.uid, Direction.RANGE, 0.0, 0.0, False,
                           f"err:{type(exc).__name__}", errored=True)
            if spec.critical:
                degraded = True
        raw_votes.append(v)
    return raw_votes, degraded


def trend_daily(
    df: pd.DataFrame,
    instrument: str,
    bundle: IndicatorBundle,
    spot_mid: Optional[float],
    current_week_open: Optional[float],
) -> DailyTrendResult:
    h, lo, c = df["High"], df["Low"], df["Close"]
    atr_val = bundle.atr_val
    if len(df) < CFG.bars.min_bars_d or bundle.has_nan:
        guard = VoteSignal("guard", Direction.RANGE, 0.0, 1.0, False,
                           f"insuf/NaN (n={len(df)},nan={bundle.has_nan})")
        return DailyTrendResult(Direction.RANGE, 0, atr_val, (guard,), True)

    cur = spot_mid if spot_mid is not None else _safe_float(c.iloc[-1])
    if cur is None:
        guard = VoteSignal("guard", Direction.RANGE, 0.0, 1.0, False, "no spot/close")
        return DailyTrendResult(Direction.RANGE, 0, atr_val, (guard,), True)

    vol_series = (
        df["Volume"] if "Volume" in df.columns and instrument not in INDICES else None
    )

    ctx: Dict[str, Any] = {
        "cur": cur,
        "cur_struct": _safe_float(c.iloc[-1]),
        "e21": bundle.ema_short,
        "e50_cur": bundle.ema_long_cur,
        "e50": bundle.ema_long_series,
        "atr_val": atr_val,
        "df_daily": df,
        "vol_series": vol_series,
        "instrument": instrument,
        "current_week_open": current_week_open,
    }

    raw_votes, degraded = _run_daily_votes(h, lo, c, ctx, instrument)
    return _aggregate_votes(tuple(raw_votes), atr_val, degraded)


def _trend_macro_monthly(c: pd.Series, e50_series: pd.Series, atr_val: float,
                          band: float, n: int) -> TrendResult:
    if n < CFG.bars.min_bars_m:
        return TrendResult("Range", 0, atr_val)
    e100 = _ema(c, 100)
    ref = _safe_float(e100.iloc[-1])
    cur = _safe_float(e50_series.iloc[-1])
    if ref is None or cur is None or ref == 0:
        return TrendResult("Range", 40, atr_val)
    ind = CFG.ind
    if ind.monthly_strength_mode == "atr" and atr_val and atr_val > 0:
        gap = abs(cur - ref) / atr_val
        strong = gap > ind.monthly_gap_strong_atr
    else:
        gap = abs(cur - ref) / ref * 100
        strong = gap > ind.monthly_gap_strong_pct
    s = 75 if strong else 60
    if cur > ref + band:
        return TrendResult("Bullish", s, atr_val)
    if cur < ref - band:
        return TrendResult("Bearish", s, atr_val)
    return TrendResult("Range", 40, atr_val)


def _trend_macro_weekly(c: pd.Series, e50_series: pd.Series, atr_val: float,
                         band: float, n: int) -> TrendResult:
    if n < CFG.ind.sma_macro:
        return TrendResult("Range", 40, atr_val)
    s200 = _sma(c, CFG.ind.sma_macro)
    cur50 = _safe_float(e50_series.iloc[-1])
    ref200 = _safe_float(s200.iloc[-1])
    prev50 = _safe_float(e50_series.iloc[-2])
    prev200 = _safe_float(s200.iloc[-2])
    if any(v is None for v in (cur50, ref200, prev50, prev200)):
        return TrendResult("Range", 40, atr_val)
    # P1-4 : le croisement est le changement de signe de EMA50 - SMA200 entre
    # deux barres ; comparer prev200 a cur50 melangeait deux barres differentes.
    cross = (prev50 <= prev200 and cur50 > ref200) or (
        prev50 >= prev200 and cur50 < ref200
    )
    if cur50 > ref200 + band:
        return TrendResult("Bullish", 90 if cross else 75, atr_val)
    if cur50 < ref200 - band:
        return TrendResult("Bearish", 90 if cross else 75, atr_val)
    return TrendResult("Range", 40, atr_val)


def trend_macro(df: pd.DataFrame, tf: str, bundle: IndicatorBundle) -> TrendResult:
    if tf == "M":
        min_bars = CFG.bars.min_bars_m
    else:
        # P1-20 : le croisement exige la SMA200 de la barre précédente, donc
        # 201 bougies. À 200 la force W retombait silencieusement à "Range 40".
        min_bars = max(CFG.bars.min_bars_w, CFG.ind.sma_macro + 1)
    if len(df) < min_bars or bundle.has_nan:
        return TrendResult("Range", 0, bundle.atr_val)
    band = bundle.atr_val * CFG.vote.macro_band_atr_ratio
    c = df["Close"]
    if tf == "M":
        return _trend_macro_monthly(
            c, bundle.ema_long_series, bundle.atr_val, band, len(df),
        )
    return _trend_macro_weekly(
        c, bundle.ema_long_series, bundle.atr_val, band, len(df),
    )


def _trend_4h_score(
    h: pd.Series, lo: pd.Series, c: pd.Series,
    cur: float, e50_cur: float, current_day_open: Optional[float],
) -> int:
    score = 0
    close_last = _safe_float(c.iloc[-1])
    # P1-6 : une égalité est neutre, elle ne compte pas comme baissière.
    if e50_cur != 0 and close_last is not None:
        score += 1 if close_last > e50_cur else (-1 if close_last < e50_cur else 0)
    pdi, mdi = _dmi(h, lo, c, CFG.ind.atr_period)
    if pdi is not None and mdi is not None:
        score += 1 if pdi > mdi else (-1 if pdi < mdi else 0)
    if current_day_open is not None:
        score += 1 if cur > current_day_open else (-1 if cur < current_day_open else 0)
    return score


def trend_4h(
    df: pd.DataFrame,
    bundle: IndicatorBundle,
    spot_mid: Optional[float],
    current_day_open: Optional[float],
) -> TrendResult:
    h, lo, c = df["High"], df["Low"], df["Close"]
    atr_val = bundle.atr_val
    if len(df) < CFG.bars.min_bars_h4 or bundle.has_nan:
        return TrendResult("Range", 0, atr_val)
    cur = spot_mid if spot_mid is not None else _safe_float(c.iloc[-1])
    if cur is None:
        return TrendResult("Range", 0, atr_val)

    score = _trend_4h_score(h, lo, c, cur, bundle.ema_long_cur, current_day_open)
    s = abs(score)
    strength = 90 if s == 3 else 70 if s >= 1 else 40
    direction = "Bullish" if score > 0 else "Bearish" if score < 0 else "Range"
    return TrendResult(direction, strength, atr_val)


def _intraday_volume_vote(
    df: pd.DataFrame, instrument: str,
) -> Tuple[Optional[bool], Optional[bool]]:
    """Vote volume intraday.

    La moyenne de référence est calculée sur les 20 dernières barres à
    volume NON NUL (exclusion des zéros), hors bougie courante.
    """
    if instrument in INDICES or instrument == "XAU_USD" or "Volume" not in df.columns:
        return None, None
    if len(df) < 2:
        return None, None
    vol = df["Volume"]
    vol_cur = _safe_float(vol.iloc[-1])
    # F1 (ex-B2) : la bougie courante doit avoir du volume reel, et sa moyenne
    # de reference est calculee sur les 20 dernieres barres HORS bougie
    # courante — sinon la bougie courante est incluse dans sa propre moyenne
    # (auto-reference : un volume eleve gonfle la moyenne, un volume faible la
    # tire vers le bas, ce qui fausse le test dans les deux sens).
    if vol_cur is None or vol_cur <= 0:
        return None, None
    vol_nz = vol.iloc[:-1][vol.iloc[:-1] > 0]
    if len(vol_nz) < 20:
        return None, None
    vol_avg = _safe_float(vol_nz.rolling(20).mean().iloc[-1])
    if vol_avg is None or vol_avg <= 0:
        return None, None
    close_cur = _safe_float(df["Close"].iloc[-1])
    close_prev = _safe_float(df["Close"].iloc[-2])
    if close_cur is None or close_prev is None:
        return None, None
    strong_vol = vol_cur > vol_avg * CFG.vote.volume_ratio_strong_intraday
    bull_bar = close_cur > close_prev
    bear_bar = close_cur < close_prev
    return strong_vol and bull_bar, strong_vol and bear_bar


def _classify_intraday(
    vb: int, vbr: int, max_votes: int,
    cur: float, e9: float, e21: float, e50_cur: float, zlema: float, atr_val: float,
) -> TrendResult:
    def _atr_strength() -> int:
        if atr_val <= 0:
            return 60
        # P1-18 : une unanimite ne peut pas valoir moins qu'une majorite (55).
        return int(min(95, max(56, 40 + (abs(cur - zlema) / atr_val) * 25)))

    if vb == max_votes:
        return TrendResult("Bullish", _atr_strength(), atr_val)
    if vbr == max_votes:
        return TrendResult("Bearish", _atr_strength(), atr_val)
    if vb >= max_votes - 1:
        return TrendResult("Bullish", 55, atr_val)
    if vbr >= max_votes - 1:
        return TrendResult("Bearish", 55, atr_val)
    if cur < e50_cur and e9 > e21:
        return TrendResult("Retracement Bull", 45, atr_val)
    if cur > e50_cur and e9 < e21:
        return TrendResult("Retracement Bear", 45, atr_val)
    return TrendResult("Range", 30, atr_val)


def trend_intraday(
    df: pd.DataFrame,
    instrument: str,
    bundle: IndicatorBundle,
    spot_mid: Optional[float],
) -> TrendResult:
    c = df["Close"]
    atr_val = bundle.atr_val
    if len(df) < CFG.bars.min_bars_15m or bundle.has_nan:
        return TrendResult("Range", 0, atr_val)
    if bundle.has_intraday_nan:
        return TrendResult("Range", 0, atr_val)
    cur = spot_mid if spot_mid is not None else _safe_float(c.iloc[-1])
    if cur is None:
        return TrendResult("Range", 0, atr_val)

    e9 = bundle.ema_intra_fast
    e21 = bundle.ema_short
    e50_cur = bundle.ema_intra_long
    zlema = bundle.zlema
    rsi_val = bundle.rsi
    macd_cur = bundle.macd
    sig_cur = bundle.macd_signal

    bull_zlema = cur > zlema
    bear_zlema = cur < zlema
    bull_stack = e9 > e21 > e50_cur
    bear_stack = e9 < e21 < e50_cur
    if bundle.has_momentum_nan:
        bull_mom = False
        bear_mom = False
    else:
        bull_mom = rsi_val > 50 and macd_cur > sig_cur
        bear_mom = rsi_val < 50 and macd_cur < sig_cur

    votes_bull = [bull_zlema, bull_stack, bull_mom]
    votes_bear = [bear_zlema, bear_stack, bear_mom]
    max_votes = 3

    bull_vol, bear_vol = _intraday_volume_vote(df, instrument)
    if bull_vol or bear_vol:
        # P1-3 D : le vote volume n'entre que s'il est decisif ; un vote neutre
        # ne dilue plus la majorite (2/3 reste 2/3, au lieu de 2/4).
        votes_bull.append(bool(bull_vol))
        votes_bear.append(bool(bear_vol))
        max_votes = 4

    vb, vbr = sum(votes_bull), sum(votes_bear)
    return _classify_intraday(vb, vbr, max_votes, cur, e9, e21, e50_cur, zlema, atr_val)


def trend_age_daily(df: pd.DataFrame, bundle: IndicatorBundle) -> Optional[int]:
    if len(df) < CFG.bars.min_bars_d or bundle.has_nan:
        return None
    c = df["Close"]
    e50 = bundle.ema_long_series
    above = c > e50
    warmup = CFG.ind.ema_long
    above_stable = above.iloc[warmup:]
    for i in range(len(above_stable) - 1, 0, -1):
        if bool(above_stable.iloc[i]) != bool(above_stable.iloc[i - 1]):
            age = len(above_stable) - 1 - i
            return age if age > 0 else 0
    return len(above_stable)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 17 — MTF SCORING
# ═══════════════════════════════════════════════════════════════════════════════

_MTF_WEIGHTS: Final[Mapping[str, float]] = {
    "M": CFG.mtf.weight_m,
    "W": CFG.mtf.weight_w,
    "D": CFG.mtf.weight_d,
    "4H": CFG.mtf.weight_h4,
    "1H": CFG.mtf.weight_h1,
    "15m": CFG.mtf.weight_15m,
}
_MTF_TOTAL_POSSIBLE: Final[float] = sum(_MTF_WEIGHTS.values())


_BULL_TRENDS: Final[FrozenSet[str]] = frozenset({"Bullish", "Retracement Bull"})
_BEAR_TRENDS: Final[FrozenSet[str]] = frozenset({"Bearish", "Retracement Bear"})


def _bull_compat(t: str) -> bool:
    return t in _BULL_TRENDS


def _bear_compat(t: str) -> bool:
    return t in _BEAR_TRENDS


def _mtf_weighted_score(
    trends: Mapping[str, str], scores: Mapping[str, int],
) -> Tuple[float, float, int]:
    active_count = sum(1 for tf in trends if not trends[tf].startswith("Range"))
    w_bull = 0.0
    w_bear = 0.0
    for tf, trend in trends.items():
        if tf not in _MTF_WEIGHTS:
            continue
        weight = _MTF_WEIGHTS[tf]
        score = scores.get(tf, 0) / 100.0
        if trend == "Bullish":
            w_bull += weight * score
        elif trend == "Retracement Bull":
            w_bull += weight * score * 0.5
        elif trend == "Bearish":
            w_bear += weight * score
        elif trend == "Retracement Bear":
            w_bear += weight * score * 0.5
    return w_bull, w_bear, active_count


def _alignment_pairs() -> Tuple[Tuple[str, str, float, float], ...]:
    """Alignment-bonus pairs, read from CFG (N3).

    Values were formerly hardcoded here; the defaults in MtfConfig are exactly
    the previous constants so behaviour is unchanged.
    """
    m = CFG.mtf
    return (
        ("M",  "W",  m.align_mw_pure,   m.align_mw_compat),
        ("D",  "4H", m.align_d4h_pure,  m.align_d4h_compat),
    )


def _mtf_alignment_bonus(trends: Mapping[str, str], direction: str) -> int:
    if direction not in ("Bullish", "Bearish"):
        return 0
    pure = "Bullish" if direction == "Bullish" else "Bearish"
    compat = _bull_compat if direction == "Bullish" else _bear_compat
    opposite_pure = "Bearish" if direction == "Bullish" else "Bullish"
    opposite_compat = _bear_compat if direction == "Bullish" else _bull_compat
    fast_trends = [trends.get(tf, "") for tf in ("1H", "15m")]
    frontal_opposition = any(t == opposite_pure for t in fast_trends)
    soft_opposition = (
        not frontal_opposition
        and any(opposite_compat(t) for t in fast_trends)
    )
    bonus = 0
    for tf1, tf2, pure_b, compat_b in _alignment_pairs():
        t1, t2 = trends.get(tf1, ""), trends.get(tf2, "")
        if t1 == pure and t2 == pure:
            bonus += pure_b
        elif compat(t1) and compat(t2):
            bonus += compat_b
    if frontal_opposition:
        return 0
    if soft_opposition:
        return round(bonus * CFG.mtf.fast_tf_soft_opposition_factor)
    return bonus


def _mtf_dispersion_penalty(trends: Mapping[str, str], direction: str) -> float:
    if direction not in ("Bullish", "Bearish"):
        return 0.0
    conflict_weight = 0.0
    total_weight = 0.0
    for tf, trend in trends.items():
        if tf not in _MTF_WEIGHTS:
            continue
        w = _MTF_WEIGHTS[tf]
        total_weight += w
        if direction == "Bullish" and _bear_compat(trend):
            conflict_weight += w
        elif direction == "Bearish" and _bull_compat(trend):
            conflict_weight += w
    if total_weight == 0:
        return 0.0
    ratio = conflict_weight / total_weight
    return min(
        CFG.mtf.dispersion_penalty_max,
        ratio * CFG.mtf.dispersion_penalty_max * 2,
    )


def score_mtf(
    trends: Mapping[str, str], scores: Mapping[str, int],
) -> Tuple[str, float, int]:
    w_bull, w_bear, active = _mtf_weighted_score(trends, scores)
    if active < CFG.mtf.min_active_tfs:
        return "Range", 0.0, active
    if w_bull > w_bear:
        direction = "Bullish"
        raw = (w_bull / _MTF_TOTAL_POSSIBLE) * 100
    elif w_bear > w_bull:
        direction = "Bearish"
        raw = (w_bear / _MTF_TOTAL_POSSIBLE) * 100
    else:
        return "Range", 0.0, active
    bonus = _mtf_alignment_bonus(trends, direction)
    penalty = _mtf_dispersion_penalty(trends, direction)
    return direction, max(0.0, min(100.0, raw + bonus - penalty)), active


def _nc_contribution(
    trend: str, strength: int, mtf_dir: str,
) -> float:
    is_strong_pure_bull = trend == "Bullish" and strength >= CFG.mtf.nc_pure_strength_min
    is_strong_pure_bear = trend == "Bearish" and strength >= CFG.mtf.nc_pure_strength_min
    if mtf_dir == "Bullish":
        if is_strong_pure_bull:
            return 1.0
        if trend == "Retracement Bull":
            return 0.25
        if trend == "Bullish":
            # P1-2 D : tendance franche < 70 alignee = poids faible, pas nul
            return 0.25
        if is_strong_pure_bear:
            return -1.0
        if trend == "Retracement Bear":
            return -0.25
        if trend == "Bearish":
            # P1-2 D : tendance franche < 70 opposee = poids faible, pas nul
            return -0.25
    else:
        if is_strong_pure_bear:
            return 1.0
        if trend == "Retracement Bear":
            return 0.25
        if trend == "Bearish":
            return 0.25
        if is_strong_pure_bull:
            return -1.0
        if trend == "Retracement Bull":
            return -0.25
        if trend == "Bullish":
            return -0.25
    return 0.0


def _compute_nc_orthogonal(
    trends: Mapping[str, str], scores: Mapping[str, int], mtf_dir: str,
) -> int:
    if mtf_dir not in ("Bullish", "Bearish"):
        return 0
    score_f = sum(
        _nc_contribution(trends[tf], scores.get(tf, 0), mtf_dir)
        for tf in trends
    )
    sign = 1 if score_f >= 0 else -1
    return sign * math.floor(abs(score_f))


def grade_hybrid(
    scores_list: Sequence[float],
    nc_list: Sequence[Any],
    degraded_list: Sequence[bool],
) -> List[str]:
    grades: List[str] = []
    for score, nc_raw, degraded in zip(scores_list, nc_list, degraded_list):
        try:
            nc = -1 if nc_raw is None or pd.isna(nc_raw) else int(nc_raw)
        except (TypeError, ValueError):
            nc = -1
        try:
            sc = float(score)
        except (TypeError, ValueError):
            sc = 0.0
        m = CFG.mtf
        if degraded:
            ok = sc >= m.grade_b_plus_degraded_min and nc >= m.grade_b_plus_degraded_nc_min
            grades.append("B+" if ok else "B")
            continue
        if sc >= m.nc_mtf_min_for_a_plus and nc >= m.nc_min_for_a_plus:
            grades.append("A+")
        elif sc >= m.grade_a_min and nc >= m.grade_a_nc_min:
            grades.append("A")
        elif sc >= m.grade_b_plus_min:
            grades.append("B+")
        else:
            grades.append("B")
    return grades


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 18 — PIPELINE ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def _empty_pair_result(
    pair: str, reason: str, error_code: Optional[IncidentCode] = None,
) -> Dict[str, Any]:
    return {
        "Paire": pair.replace("_", "/"),
        "M": None, "W": None, "D": None,
        "4H": None, "1H": None, "15m": None,
        "MTF": None,
        "MTF_direction": None,
        "MTF_pct": None,
        "Quality": None,
        "Tradable": False,
        "Tradable_reason": reason,
        "_mtf_score": 0.0,
        "_mtf_dir": "Range",
        "_active_tfs": 0,
        "_degraded": True,
        "_stale_tfs": (),
        "_degraded_reasons": (reason,),
        "NC": None,
        "Age D1": None,
        "Age D1_censored": False,
        "ATR Daily": None,
        "ATR H4": None,
        "ATR H1": None,
        "ATR 15m": None,
        "current_price": None,
        "_error_reason": reason,
        "_error_code": error_code.value if error_code is not None else None,
    }


def _build_pair_bundles(
    cache: Mapping[str, Any],
) -> Optional[Dict[str, IndicatorBundle]]:
    bundles: Dict[str, IndicatorBundle] = {}
    for tf in ("M", "W", "D", "4H", "1H", "15m"):
        intraday = tf in ("1H", "15m")
        if tf not in cache or not isinstance(cache[tf], pd.DataFrame):
            return None
        b = compute_indicator_bundle(cache[tf], intraday=intraday)
        if b is None:
            return None
        bundles[tf] = b
    return bundles


def _indicator_nan_reasons(
    bundles: Mapping[str, IndicatorBundle],
) -> List[str]:
    """Motifs D005 (indicateurs NaN), par unité de temps.

    ``has_intraday_nan`` n'a de sens que pour une boucle calculée en mode
    intraday : il vaut toujours True pour M/W/D/4H (valeurs non calculées).
    Le tester sur ces unités rendrait les 33 paires non tradables.
    """
    reasons: List[str] = []
    for tf, bundle in bundles.items():
        if bundle.has_nan:
            reasons.append(f"D005: indicateur NaN ({tf})")
        if bundle.has_momentum_nan:
            reasons.append(f"D005: momentum NaN ({tf})")
        if tf in ("1H", "15m") and bundle.has_intraday_nan:
            reasons.append(f"D005: indicateur intraday NaN ({tf})")
    return reasons


def _compute_pair_trends(
    cache: Mapping[str, Any],
    bundles: Mapping[str, IndicatorBundle],
    pair: str,
    spot_mid: Optional[float],
    stop_event: threading.Event,
) -> Optional[Tuple[Dict[str, str], Dict[str, int], Dict[str, float], bool,
                     Tuple[VoteSignal, ...]]]:
    trends: Dict[str, str] = {}
    scores: Dict[str, int] = {}
    atrs: Dict[str, float] = {}
    degraded_daily = False

    for tf in ("M", "W"):
        tr = trend_macro(cache[tf], tf, bundles[tf])
        trends[tf], scores[tf], atrs[tf] = tr.direction, tr.strength, tr.atr_val

    if stop_event.is_set():
        return None

    daily_result = trend_daily(
        cache["D"], pair, bundles["D"], spot_mid,
        current_week_open=cache.get("_week_open"),
    )
    trends["D"] = daily_result.direction.value
    scores["D"] = daily_result.strength
    atrs["D"] = daily_result.atr_val
    if daily_result.degraded:
        degraded_daily = True

    tr4 = trend_4h(
        cache["4H"], bundles["4H"], spot_mid,
        current_day_open=cache.get("_day_open"),
    )
    trends["4H"], scores["4H"], atrs["4H"] = tr4.direction, tr4.strength, tr4.atr_val

    for tf in ("1H", "15m"):
        if stop_event.is_set():
            return None
        tri = trend_intraday(cache[tf], pair, bundles[tf], spot_mid)
        trends[tf], scores[tf], atrs[tf] = tri.direction, tri.strength, tri.atr_val

    return trends, scores, atrs, degraded_daily, tuple(daily_result.votes)


def _assemble_pair_row(
    pair: str,
    trends: Mapping[str, str],
    scores: Mapping[str, int],
    atrs: Mapping[str, float],
    mtf_dir: str,
    mtf_score: float,
    active_tfs: int,
    degraded: bool,
    stale_tfs: Tuple[str, ...],
    nc: int,
    age: Optional[int],
    current_price: Optional[float] = None,
    age_censored: bool = False,
    degraded_reasons: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    mtf_str = f"{mtf_dir} ({mtf_score:.0f}%)" if mtf_dir != "Range" else "Range"
    mtf_pct = int(round(mtf_score)) if mtf_dir != "Range" else 0
    return {
        "Paire": pair.replace("_", "/"),
        "M": trends["M"], "W": trends["W"], "D": trends["D"],
        "4H": trends["4H"], "1H": trends["1H"], "15m": trends["15m"],
        "MTF": mtf_str,
        "MTF_direction": mtf_dir,
        "MTF_pct": mtf_pct,
        "_mtf_score": mtf_score,
        "_mtf_dir": mtf_dir,
        "_active_tfs": active_tfs,
        "_degraded": degraded,
        "_stale_tfs": stale_tfs,
        "_degraded_reasons": degraded_reasons,
        "NC": int(nc),
        "Age D1": age,
        "Age D1_censored": age_censored,
        "ATR Daily": _fmt_atr(atrs["D"]),
        "ATR H4": _fmt_atr(atrs["4H"]),
        "ATR H1": _fmt_atr(atrs["1H"]),
        "ATR 15m": _fmt_atr(atrs["15m"]),
        "current_price": current_price,
    }


def analyze_pair(
    pair: str,
    account_id: str,
    account_hash: AccountHash,
    access_token: SecretToken,
    registry: SessionRegistry,
    stop_event: threading.Event,
    snapshot_to_iso: Optional[str],
    ctx: Optional[RunContext] = None,
) -> Optional[Dict[str, Any]]:
    ctx = ctx if ctx is not None else _new_context(stop_event)
    if ctx.cancelled():
        return None
    try:
        cache = fetch_all_data(
            pair, account_id, account_hash, access_token, registry, stop_event,
            snapshot_to_iso, ctx,
        )

        if cache.get("is_incomplete"):
            return _empty_pair_result(
                pair,
                cache.get("error_reason", "E020: fetch incomplet"),
                cache.get("error_code"),
            )

        degraded_reasons: List[str] = []
        if cache.get("_stale_tfs"):
            degraded_reasons.append(
                "Données obsolètes : " + ", ".join(str(t) for t in cache["_stale_tfs"])
            )
        if cache.get("_snapshot_drift_exceeded"):
            degraded_reasons.append(
                "Dérive de snapshot > %.0f s" % CFG.ops.snapshot_drift_max_sec
            )
        _dropped = sum(
            int(cache[tf].attrs.get("dropped_bars", 0))
            for tf in ("M", "W", "D", "4H", "1H", "15m")
            if isinstance(cache.get(tf), pd.DataFrame)
        )
        if _dropped > 0:
            _log_incident(
                IncidentCode.DATA_GAPS,
                "%d barres invalides ecartees" % _dropped,
                instrument=pair,
            )
            degraded_reasons.append(
                "Barres invalides écartées : %d" % _dropped
            )
        # P0-6 : la derniere bougie close ne doit pas accuser plus d'une periode
        # de retard (mesure depuis sa fin, fermeture hebdomadaire retiree).
        _price_note = (cache.get("_price_notes") or {}).get("spot")
        _market_closed = bool(
            _price_note and _price_note.startswith("D010")
        )
        _now = datetime.now(UTC)
        for _tf in ("M", "W", "D", "4H", "1H", "15m"):
            _frame = cache.get(_tf)
            if not isinstance(_frame, pd.DataFrame) or _frame.empty:
                continue
            _stale_reason = _candle_stale_reason(
                pair, _tf, _frame.index[-1].to_pydatetime(), _now,
                market_closed=_market_closed,
            )
            if _stale_reason:
                degraded_reasons.append(_stale_reason)
        # P0-4 : un intrant requis absent ne doit jamais produire une paire saine.
        if _market_closed:
            # marché fermé : l'absence d'open courant est normale ; le motif D010
            # est ajouté plus bas avec la note de prix (une seule fois).
            pass
        else:
            if cache.get("_day_open") is None:
                degraded_reasons.append("D001: open journalier indisponible")
            if cache.get("_week_open") is None:
                degraded_reasons.append("D002: open hebdomadaire indisponible")
        _w_frame = cache.get("W")
        if isinstance(_w_frame, pd.DataFrame) and len(_w_frame) < CFG.ind.sma_macro + 1:
            degraded_reasons.append(
                "D003: hebdo insuffisant (%d < %d barres)"
                % (len(_w_frame), CFG.ind.sma_macro + 1)
            )
        degraded = bool(degraded_reasons)

        bundles = _build_pair_bundles(cache)
        if bundles is None:
            return _empty_pair_result(
                pair, "E023: indicateur NaN", IncidentCode.DATA_NAN,
            )

        if ctx.cancelled():
            return None

        spot_mid = cache.get("_spot_mid")
        if spot_mid is None:
            degraded_reasons.append(_price_note or "D009: prix spot indisponible")
            degraded = True
        elif _price_note:
            degraded_reasons.append(_price_note)
            degraded = True

        computed = _compute_pair_trends(cache, bundles, pair, spot_mid, stop_event)
        if computed is None:
            return None
        trends, scores, atrs, degraded_daily, daily_votes = computed
        _errored = [v.name for v in daily_votes if v.errored]
        if _errored:
            degraded = True
            degraded_reasons.append(
                "D004: vote(s) en erreur: " + ", ".join(_errored)
            )
        elif degraded_daily:
            degraded = True
            degraded_reasons.append("D004: tendance D1 dégradée")
        _nan_reasons = _indicator_nan_reasons(bundles)
        if _nan_reasons:
            degraded = True
            degraded_reasons.extend(_nan_reasons)
        mtf_dir, mtf_score, active_tfs = score_mtf(trends, scores)
        age = trend_age_daily(cache["D"], bundles["D"])
        stable_window = max(0, len(cache["D"]) - CFG.ind.ema_long)
        age_censored = age is not None and age >= stable_window and stable_window > 0
        nc = _compute_nc_orthogonal(trends, scores, mtf_dir)

        return _assemble_pair_row(
            pair, trends, scores, atrs, mtf_dir, mtf_score, active_tfs,
            degraded, tuple(cache.get("_stale_tfs", [])), nc, age,
            current_price=spot_mid,
            age_censored=age_censored,
            degraded_reasons=tuple(degraded_reasons),
        )
    except Exception as e:
        _log_incident(
            IncidentCode.UNKNOWN, "analyze_pair exception",
            instrument=pair, err=type(e).__name__, level=logging.ERROR,
            exc_info=True,
        )
        return _empty_pair_result(
            pair, f"E999: analyse en echec ({type(e).__name__})",
            IncidentCode.UNKNOWN,
        )


def _drain_executor_strict(
    executor: ThreadPoolExecutor,
    futures: Mapping[Future, str],
    stop_event: threading.Event,
) -> None:
    stop_event.set()
    for f in futures:
        if not f.done():
            try:
                f.cancel()
            except Exception:
                pass
    deadline = time.monotonic() + CFG.ops.pool_drain_grace_sec
    while time.monotonic() < deadline:
        alive = sum(1 for f in futures if not f.done())
        if alive == 0:
            break
        time.sleep(0.05)
    # P1-9 : ne jamais attendre un worker bloque. Les requetes sont deja bornees
    # par l'echeance du run ; au pire CFG.ops.max_workers threads survivent
    # jusqu'a la fin de leur requete en cours.
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        try:
            executor.shutdown(wait=False)
        except Exception as exc:
            _log_incident(
                IncidentCode.EXECUTOR_CANCEL, "executor shutdown failed",
                err=type(exc).__name__, level=logging.ERROR,
            )
    except Exception as exc:
        _log_incident(
            IncidentCode.EXECUTOR_CANCEL, "executor shutdown failed",
            err=type(exc).__name__, level=logging.ERROR,
        )


def _process_completed_future(
    future: Future,
    inst: str,
    results: List[Dict[str, Any]],
    errors: set,
) -> None:
    try:
        row = future.result()
        if row:
            results.append(row)
        else:
            errors.add(inst)
    except Exception as e:
        errors.add(inst)
        _log_incident(
            IncidentCode.UNKNOWN, "future result error",
            instrument=inst, err=type(e).__name__, exc_info=True,
        )


# OANDA rejette (HTTP 400) un 'to' postérieur à son horloge serveur.
_OANDA_TO_SAFETY_SEC: Final[float] = 5.0


def _format_rfc3339(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _safe_callback(cb: Optional[Callable], label: str, *args: Any) -> None:
    if cb is None:
        return
    try:
        cb(*args)
    except Exception as exc:
        _log_incident(
            IncidentCode.UI_CALLBACK_ERROR, label,
            err=type(exc).__name__, level=logging.DEBUG,
        )


def _collect_pair_results(
    futures: Dict[Future, str],
    dynamic_timeout: int,
    total: int,
    progress_cb: Optional[Callable[[float], None]],
    status_cb: Optional[Callable[[str], None]],
    results: List[Dict[str, Any]],
    errors: set,
    warnings: List[str],
    stop_event: Optional[threading.Event] = None,
) -> Tuple[bool, bool]:
    done = 0
    timed_out = False
    system_degraded = False
    unknown_streak = 0
    try:
        for future in as_completed(futures, timeout=dynamic_timeout):
            inst = futures[future]
            done += 1
            _safe_callback(progress_cb, "progress_cb", done / total)
            _safe_callback(status_cb, "status_cb",
                           f"GPS ({done}/{total}) — {inst.replace('_', '/')}")
            before = len(results)
            _process_completed_future(future, inst, results, errors)
            # C1 : echecs UNKNOWN consecutifs => run signale degrade, sans
            # interruption des futures en cours.
            code = (
                results[-1].get("_error_code") if len(results) > before
                else IncidentCode.UNKNOWN.value
            )
            if code == IncidentCode.UNKNOWN.value:
                if stop_event is not None and stop_event.is_set():
                    # annulation volontaire : ce n'est pas un echec systemique
                    unknown_streak = 0
                    continue
                unknown_streak += 1
                if (
                    unknown_streak >= CFG.ops.max_consecutive_unknown
                    and not system_degraded
                ):
                    system_degraded = True
                    _log_incident(
                        IncidentCode.UNKNOWN,
                        "run degrade : echecs UNKNOWN consecutifs",
                        count=unknown_streak, level=logging.CRITICAL,
                    )
            else:
                unknown_streak = 0
    except FutureTimeoutError:
        timed_out = True
        warnings.append(
            f"Analyse interrompue après {dynamic_timeout}s — connexion OANDA dégradée."
        )
        _log_incident(
            IncidentCode.EXECUTOR_TIMEOUT, "analyze_all_core timeout",
            timeout_sec=dynamic_timeout, level=logging.ERROR,
        )
        for f, inst in futures.items():
            if not f.done():
                errors.add(inst)
    return timed_out, system_degraded


def sort_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy(deep=True)

    out["_sort_grade"] = (
        out["Quality"].map(_GRADE_RANK).fillna(len(_GRADE_ORDER)).astype(int)
        if "Quality" in out.columns
        else 0
    )
    if "Tradable" in out.columns:
        out["_sort_tradable"] = (~out["Tradable"].astype("boolean").fillna(False)).astype(int)
    else:
        out["_sort_tradable"] = 0
    if "NC" in out.columns:
        out["_sort_nc"] = pd.to_numeric(out["NC"], errors="coerce").fillna(-99).astype(float)
    else:
        out["_sort_nc"] = 0.0
    if "_mtf_score" in out.columns:
        out["_sort_mtf"] = pd.to_numeric(out["_mtf_score"], errors="coerce").fillna(0.0)
    elif "MTF_pct" in out.columns:
        out["_sort_mtf"] = pd.to_numeric(out["MTF_pct"], errors="coerce").fillna(0.0)
    else:
        out["_sort_mtf"] = 0.0
    out["_sort_pair"] = out["Paire"].astype(str) if "Paire" in out.columns else ""

    out = out.sort_values(
        ["_sort_grade", "_sort_tradable", "_sort_nc", "_sort_mtf", "_sort_pair"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    )
    attrs = dict(df.attrs)
    out = out.drop(
        columns=["_sort_grade", "_sort_tradable", "_sort_nc", "_sort_mtf", "_sort_pair"],
    ).reset_index(drop=True)
    out.attrs = attrs
    return out


def _coerce_output_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy(deep=True)
    for col in ("NC", "Age D1", "MTF_pct"):
        if col in out.columns:
            try:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
            except (TypeError, ValueError):
                pass
    if "Tradable" in out.columns:
        try:
            out["Tradable"] = out["Tradable"].astype("boolean")
        except (TypeError, ValueError):
            pass
    if "Age D1_censored" in out.columns:
        try:
            out["Age D1_censored"] = out["Age D1_censored"].fillna(False).astype("boolean")
        except (TypeError, ValueError):
            pass
    for col in ("current_price", "ATR Daily", "ATR H4", "ATR H1", "ATR 15m"):
        if col in out.columns:
            try:
                out[col] = pd.to_numeric(out[col], errors="coerce")
            except (TypeError, ValueError):
                pass
    return out


def _finalize_run(
    results: List[Dict[str, Any]],
    errors: Iterable[str],
    meta: Dict[str, Any],
    warnings: List[str],
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any], List[str]]:
    errors_sorted = sorted(errors)
    if not results:
        return pd.DataFrame(), errors_sorted, meta, warnings

    scores_list = [r["_mtf_score"] for r in results]
    nc_list = [r["NC"] for r in results]
    degraded_list = [
        bool(r["_degraded"] or "_error_reason" in r) for r in results
    ]
    grades = grade_hybrid(scores_list, nc_list, degraded_list)

    for r, g, deg in zip(results, grades, degraded_list):
        if "_error_reason" in r:
            # P1-14 : une paire non analysee n'a ni grade ni direction de signal.
            r["Quality"] = None
            r["MTF"] = None
            r["MTF_direction"] = None
            r["MTF_pct"] = None
            r["Tradable"] = False
            r["Tradable_reason"] = r["_error_reason"]
        else:
            pair_degraded = bool(r.get("_degraded"))
            if r.get("current_price") is None:
                pair_degraded = True
                r["_degraded"] = True
                rr = list(r.get("_degraded_reasons") or [])
                if "Prix spot indisponible" not in rr:
                    rr.append("Prix spot indisponible")
                r["_degraded_reasons"] = rr
                if g in ("A+", "A"):
                    g = "B+"
            r["Quality"] = g
            r["Tradable"] = not pair_degraded
            if pair_degraded:
                reasons = [x for x in (r.get("_degraded_reasons") or []) if x]
                r["Tradable_reason"] = "; ".join(reasons) or "Paire dégradée"
            else:
                r["Tradable_reason"] = None

    _log.info(
        "RUN SUMMARY completeness=%.3f errors=%d degraded=%d "
        "timed_out=%s",
        meta.get("completeness", 0.0),
        meta.get("errors_count", 0),
        len(meta.get("degraded_pairs", [])),
        meta.get("timed_out", False),
    )
    df = pd.DataFrame(results)
    df = _coerce_output_dtypes(df)
    df = sort_results(df)
    df.attrs["meta"] = meta
    return df, errors_sorted, meta, warnings


def analyze_all_core(
    account_id: str,
    access_token: SecretToken,
    progress_cb: Optional[Callable[[float], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any], List[str]]:
    results: List[Dict[str, Any]] = []
    errors: set = set()
    warnings: List[str] = []
    total = len(INSTRUMENTS)

    run_controller = _get_run_controller()
    stop_event = run_controller.start_new_run()
    # Lot 6 : registre de sessions propre au run, ferme en fin de run.
    registry = _new_session_registry()
    account_hash = _hash_account(account_id)

    snapshot_to = datetime.now(UTC) - timedelta(seconds=_OANDA_TO_SAFETY_SEC)
    snapshot_to_iso = _format_rfc3339(snapshot_to)

    meta: Dict[str, Any] = {
        "started_at": snapshot_to,
        "version": APP_VERSION,
        "env": _OANDA_ENV,
        "account_hash": account_hash,
        "snapshot_to": snapshot_to_iso,
    }

    dynamic_timeout = max(
        CFG.ops.analysis_timeout_sec,
        int(len(INSTRUMENTS) * 5.0 / CFG.ops.max_workers),
    )
    # P0-1 : échéance commune à tous les fetchs du run, en deçà du timeout de
    # collecte, pour que les workers rendent un résultat au lieu d'être coupés.
    run_context = RunContext(
        stop_event,
        time.monotonic() + max(1.0, dynamic_timeout - CFG.ops.run_budget_margin_sec),
        _get_rate_limiter(),
        _get_candle_cache(),
    )

    executor = ThreadPoolExecutor(
        max_workers=CFG.ops.max_workers, thread_name_prefix="bluestar_worker",
    )
    futures: Dict[Future, str] = {}
    timed_out = False
    system_degraded = False
    try:
        try:
            futures = {
                executor.submit(
                    analyze_pair, inst, account_id, account_hash, access_token,
                    registry, stop_event, snapshot_to_iso, run_context,
                ): inst
                for inst in INSTRUMENTS
            }
            timed_out, system_degraded = _collect_pair_results(
                futures, dynamic_timeout, total,
                progress_cb, status_cb, results, errors, warnings, stop_event,
            )
        finally:
            _drain_executor_strict(executor, futures, stop_event)
    finally:
        run_controller.finish_run(stop_event)
        registry.close_all()

    meta["finished_at"] = datetime.now(UTC)
    meta["timed_out"] = timed_out
    if system_degraded:
        meta["system_degraded"] = True

    analyzed = {r["Paire"].replace("/", "_") for r in results}
    missing_pairs = set(errors)
    for inst in INSTRUMENTS:
        if inst not in analyzed:
            results.append(
                _empty_pair_result(inst, "Non scannée (arrêt/timeout)")
            )
            missing_pairs.add(inst)
            errors.discard(inst)

    if missing_pairs:
        ordered = sorted(missing_pairs)
        sample = ", ".join(e.replace("_", "/") for e in ordered[:10])
        ellipsis = " …" if len(ordered) > 10 else ""
        warnings.append(f"{len(ordered)} paire(s) non analysée(s) : {sample}{ellipsis}")

    # P1-15 : les compteurs sont calculés apres reconciliation des 33 paires.
    soft_errors = sum(1 for r in results if "_error_reason" in r)
    meta["errors_count"] = soft_errors + len(errors)
    successes = len(results) - soft_errors
    meta["completeness"] = successes / total if total > 0 else 0.0
    meta["degraded_pairs"] = sorted(
        r["Paire"] for r in results
        if r.get("_degraded") and "_error_reason" not in r
    )

    return _finalize_run(results, errors, meta, warnings)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 19 — ANALYSIS WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_all(
    account_id: str, token: SecretToken,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    df, _errors, meta, warnings = analyze_all_core(account_id, token)
    return df, meta, warnings


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 19b — SÉRIALISATION EXPORTS
# ═══════════════════════════════════════════════════════════════════════════════

def _json_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 10)
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (list, tuple, set)):
        return [_json_scalar(v) for v in value]
    return str(value)


def build_export_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    src = sort_results(df)
    cols = [c for c in EXPORT_COLS if c in src.columns]
    records: List[Dict[str, Any]] = []
    has_score = "_mtf_score" in src.columns
    for _, row in src.iterrows():
        rec: Dict[str, Any] = {}
        for c in cols:
            rec[c] = _json_scalar(row[c])
            if c == "MTF_pct" and has_score:
                rec["MTF_score"] = _json_scalar(row["_mtf_score"])
        records.append(rec)
    return records


def _export_meta(
    df: pd.DataFrame, meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    raw = meta if isinstance(meta, dict) else (df.attrs.get("meta") or {})
    out: Dict[str, Any] = {
        "scanner": "BLUESTAR-GPS",
        "schema_version": GPS_JSON_SCHEMA,
    }
    if not raw:
        out["meta_incomplete"] = True
    # P1-17 : account_hash n'est plus exporte (aucun consommateur) ; il reste
    # une cle interne de cache, jamais publiee.
    for k in (
        "version", "env", "snapshot_to", "completeness",
        "errors_count", "degraded_pairs", "timed_out", "system_degraded",
    ):
        if k in raw:
            out[k] = _json_scalar(raw[k])
    if "version" in out:
        out["scanner_version"] = out.pop("version")
    # Configuration active : rend le run reproductible côté consommateur.
    out["config"] = asdict(CFG)
    return out


GPS_JSON_SCHEMA: Final[str] = "gps-1.1"


def export_json(
    df: pd.DataFrame, meta: Optional[Dict[str, Any]] = None,
) -> bytes:
    payload = {
        "meta": _export_meta(df, meta),
        "assets": build_export_records(df),
    }
    return json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False,
    ).encode("utf-8")


def export_csv(df: pd.DataFrame) -> bytes:
    records = build_export_records(df)
    if not records:
        return b""
    out = pd.DataFrame(records, columns=list(records[0].keys()))
    # P1-12 : texte décimal pour les ATR, identique à l'écran et au PDF
    for column in _ATR_COLUMNS:
        if column in out.columns:
            out[column] = out[column].map(
                lambda value: _fmt_atr_text(value) if value is not None else ""
            )
    return out.to_csv(index=False).encode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 20 — PDF EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_str(s: str) -> str:
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_cell_text(val: str) -> str:
    return val if _FPDF2 else _safe_str(val)


_PDF_GRADE_RGB: Final[Mapping[str, Tuple[int, int, int]]] = {
    "A+": (251, 191, 36),
    "A":  (163, 230, 53),
    "B+": (52, 211, 153),
    "B":  (96, 165, 250),
}

_PDF_NC_BANDS: Final[Tuple[
    Tuple[Tuple[int, int], Tuple[int, int, int], Tuple[int, int, int]], ...
]] = (
    ((5, 99), (46, 204, 113), (255, 255, 255)),
    ((3, 4), (39, 174, 96), (255, 255, 255)),
    ((1, 2), (241, 196, 15), (0, 0, 0)),
    ((0, 0), (230, 126, 34), (255, 255, 255)),
    ((-99, -1), (231, 76, 60), (255, 255, 255)),
)

_PDF_TREND_COLORS: Final[Tuple[
    Tuple[str, Tuple[int, int, int], Tuple[int, int, int]], ...
]] = (
    ("Retracement Bull", (125, 206, 160), (255, 255, 255)),
    ("Retracement Bear", (241, 148, 138), (255, 255, 255)),
    # P1-21 : les libellés abrégés du PDF doivent garder leur couleur propre.
    ("Retr. Bull",       (125, 206, 160), (255, 255, 255)),
    ("Retr. Bear",       (241, 148, 138), (255, 255, 255)),
    ("Bull",             (46, 204, 113),  (255, 255, 255)),
    ("Bear",             (231, 76, 60),   (255, 255, 255)),
    ("Range",            (149, 165, 166), (255, 255, 255)),
)


def _pdf_nc_color(val: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    try:
        n = int(float(val))
        for (lo, hi), fc, tc in _PDF_NC_BANDS:
            if lo <= n <= hi:
                return fc, tc
    except (ValueError, TypeError):
        pass
    return (226, 232, 240), (71, 85, 105)


def _pdf_trend_color(val: str) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    for needle, fc, tc in _PDF_TREND_COLORS:
        if needle in val:
            return fc, tc
    return (255, 255, 255), (0, 0, 0)


def _pdf_get_colors(
    col: str, val: str,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    if col == "Quality":
        return _PDF_GRADE_RGB.get(val, (156, 163, 175)), (0, 0, 0)
    if col == "Tradable":
        if val in ("NON", "False", "false", "0"):
            return (231, 76, 60), (255, 255, 255)
        if val in ("OUI", "True", "true", "1"):
            return (46, 204, 113), (255, 255, 255)
        return (226, 232, 240), (71, 85, 105)
    if col == "NC":
        return _pdf_nc_color(val)
    if col in ("Paire", "Age D1", "current_price",
               "ATR Daily", "ATR H4", "ATR H1", "ATR 15m"):
        return (255, 255, 255), (17, 24, 39)
    return _pdf_trend_color(val)


def _encode_pdf_output(out: Any) -> bytes:
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    if isinstance(out, str):
        return out.encode("latin-1", errors="replace")
    return bytes(out)


def _pdf_bytes(pdf: Any) -> bytes:
    """Return the PDF as bytes across fpdf2 versions.

    fpdf2 >= 2.2 deprecates the ``dest`` argument of output(); the modern call
    returns a bytearray directly. The legacy signature is kept only as a
    version fallback for pre-2.2 releases.
    """
    try:
        out = pdf.output()
    except TypeError:
        out = pdf.output(dest="S")
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    if isinstance(out, str):
        return out.encode("latin-1", errors="replace")
    return bytes(out)


if _FPDF2:
    from fpdf.enums import XPos, YPos  # noqa: E501
    _PDF_LN: Final[Dict[str, Any]] = {
        "new_x": XPos.LMARGIN,
        "new_y": YPos.NEXT,
    }
else:
    _PDF_LN: Final[Dict[str, Any]] = {"ln": True}


_PDF_PAGE_W: Final[float] = 297.0
_PDF_PAGE_H: Final[float] = 210.0
_PDF_MARGIN: Final[float] = 10.0
_PDF_USABLE_W: Final[float] = _PDF_PAGE_W - 2 * _PDF_MARGIN
_PDF_BOTTOM_LIMIT: Final[float] = _PDF_PAGE_H - _PDF_MARGIN - 6.0

_PDF_COLS: Final[Tuple[str, ...]] = (
    "Paire", "Quality", "MTF", "M", "W", "D", "4H", "1H", "15m",
    "NC", "Age D1", "ATR Daily", "ATR H4", "ATR H1", "ATR 15m", "Tradable",
)
_PDF_WIDTHS: Final[Mapping[str, float]] = {
    "Paire": 21, "Quality": 12, "MTF": 27,
    "M": 15, "W": 15, "D": 15, "4H": 15, "1H": 20, "15m": 20,
    "NC": 9, "Age D1": 12,
    "ATR Daily": 16, "ATR H4": 15, "ATR H1": 15, "ATR 15m": 15,
    "Tradable": 13,
}


def _pdf_fmt_value(col: str, value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return "-"
    except (TypeError, ValueError):
        if value is None:
            return "-"
    if col == "Tradable":
        return "OUI" if bool(value) else "NON"
    if col in ("NC", "Age D1"):
        try:
            return str(int(float(value)))
        except (TypeError, ValueError):
            return str(value)
    if col in _ATR_COLUMNS:
        # P1-12 : même texte qu'à l'écran et dans les exports, jamais scientifique
        return _fmt_atr_text(value)
    text = str(value)
    if col in _TF_COLS:
        text = text.replace("Retracement ", "Retr. ")
    return text


def _pdf_render_header(pdf: Any, cols: Sequence[str]) -> None:
    pdf.set_font("Helvetica", "B", 7)
    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    pdf.set_draw_color(203, 213, 225)
    for col in cols:
        label = _DISPLAY_HEADERS.get(col, col)
        pdf.cell(_PDF_WIDTHS[col], 7, _pdf_cell_text(label),
                 border=1, align="C", fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 6.5)


def _pdf_render_subtitle(pdf: Any, df: pd.DataFrame, note: str = "") -> None:
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(71, 85, 105)
    counts = {g: 0 for g in _GRADE_ORDER}
    if "Quality" in df.columns:
        for g in df["Quality"].astype(str):
            if g in counts:
                counts[g] += 1
    tradable = 0
    if "Tradable" in df.columns:
        tradable = int(df["Tradable"].fillna(False).astype(bool).sum())
    line = (
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}  |  "
        f"{len(df)} instruments  |  A+ {counts['A+']}  A {counts['A']}  "
        f"B+ {counts['B+']}  B {counts['B']}  |  Tradables: {tradable}  |  "
        "Tri: Grade > Tradable > NC > MTF%"
    )
    if note:
        line = f"{line}  |  {note}"
    pdf.cell(0, 5, _pdf_cell_text(line), align="C", **_PDF_LN)
    pdf.set_text_color(0, 0, 0)


def create_pdf(df: pd.DataFrame, note: str = "") -> BytesIO:
    buf = BytesIO()
    if not _FPDF_AVAILABLE or FPDF is None:
        buf.write(b"PDF unavailable: fpdf2 not installed")
        buf.seek(0)
        return buf

    # La vue affichée arrive déjà triée mais sans `_mtf_score` : la retrier sur
    # le pourcentage arrondi inversait des lignes par rapport à l'écran.
    data = sort_results(df) if "_mtf_score" in df.columns and not df.empty else df
    cols = [c for c in _PDF_COLS if c in data.columns]

    try:
        pdf = FPDF(orientation="L", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=False)
        pdf.set_margins(_PDF_MARGIN, _PDF_MARGIN, _PDF_MARGIN)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 15)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 9, _pdf_cell_text(f"BLUESTAR GPS V{APP_VERSION}"),
                 align="C", **_PDF_LN)
        _pdf_render_subtitle(pdf, data, note)
        pdf.ln(3)

        rh = 5.5
        _pdf_render_header(pdf, cols)
        for _, row in data.iterrows():
            if pdf.get_y() + rh > _PDF_BOTTOM_LIMIT:
                pdf.add_page()
                _pdf_render_header(pdf, cols)
            for col in cols:
                raw_value = row.get(col)
                text = _pdf_fmt_value(col, raw_value)
                # P1-21 : la couleur se lit sur le libellé complet, pas sur
                # l'abréviation « Retr. » utilisée pour l'affichage.
                color_key = (
                    str(raw_value)
                    if col in _TF_COLS and raw_value is not None
                    else text
                )
                fc, tc = _pdf_get_colors(col, color_key)
                pdf.set_fill_color(*fc)
                pdf.set_text_color(*tc)
                pdf.set_draw_color(203, 213, 225)
                if col == "Paire":
                    pdf.set_font("Helvetica", "B", 6.5)
                elif col == "Quality":
                    pdf.set_font("Helvetica", "B", 7)
                else:
                    pdf.set_font("Helvetica", "", 6.5)
                pdf.cell(_PDF_WIDTHS[col], rh, _pdf_cell_text(text),
                         border=1, align="C", fill=True)
            pdf.ln()

        buf.write(_pdf_bytes(pdf))
        buf.seek(0)
        return buf
    except Exception as e:
        # P1-13 : ne jamais livrer un PDF « erreur » comme un succes.
        _log_incident(
            IncidentCode.PDF_ERROR, "PDF generation failed",
            err=type(e).__name__, level=logging.ERROR, exc_info=True,
        )
        raise


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 21 — SECRETS LOADING
# ═══════════════════════════════════════════════════════════════════════════════

_OANDA_ACCOUNT_PATTERN: Final[re.Pattern] = re.compile(
    r"^\d{3}-\d{3}-\d{4,}-\d{3,}$"
)


def _validate_secret_format(account_id: str, token: str) -> bool:
    if not account_id or not token:
        return False
    if not _OANDA_ACCOUNT_PATTERN.match(account_id):
        _log_incident(IncidentCode.HTTP_AUTH, "account_id format invalid")
        return False
    if len(token) < 32:
        _log_incident(IncidentCode.HTTP_AUTH, "token too short")
        return False
    return True


def _load_secrets() -> Tuple[Optional[str], Optional[SecretToken]]:
    acc: Optional[str] = None
    tok: Optional[str] = None
    if _STREAMLIT_AVAILABLE:
        try:
            acc = st.secrets["OANDA_ACCOUNT_ID"]
            tok = st.secrets["OANDA_ACCESS_TOKEN"]
        except (KeyError, FileNotFoundError):
            acc, tok = None, None
        except Exception as exc:
            _log_incident(
                IncidentCode.HTTP_AUTH, "secrets read error",
                err=type(exc).__name__, level=logging.ERROR,
            )
            acc, tok = None, None
    if acc is None or tok is None:
        acc = os.environ.get("OANDA_ACCOUNT_ID", "").strip()
        tok = os.environ.get("OANDA_ACCESS_TOKEN", "").strip()

    if not isinstance(acc, str) or not isinstance(tok, str):
        return None, None
    acc, tok = acc.strip(), tok.strip()
    if not _validate_secret_format(acc, tok):
        return None, None
    secret = SecretToken(tok)
    _SecretScrubFilter.register_secret(secret)
    return acc, secret


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 22 — RENDU "PREMIUM" DU TABLEAU (UX-1)
# ═══════════════════════════════════════════════════════════════════════════════

_PREMIUM_CSS: Final[str] = """
<style>
.bs-wrap{
  --bg:#0b1220; --panel:#0f172a; --line:rgba(148,163,184,.16);
  --txt:#e2e8f0; --muted:#94a3b8;
  position:relative; border-radius:16px; overflow:hidden;
  border:1px solid var(--line);
  box-shadow:0 18px 45px -20px rgba(2,6,23,.85), 0 2px 6px rgba(2,6,23,.4);
  background:linear-gradient(180deg,#0f172a 0%,#0b1220 100%);
  font-family:"Inter","SF Pro Display",-apple-system,BlinkMacSystemFont,
    "Segoe UI",Roboto,Helvetica,Arial,sans-serif;
}
.bs-scroll{ overflow-x:auto; overflow-y:auto; max-height:__MAXH__px;
  scrollbar-width:thin; scrollbar-color:#334155 transparent; }
.bs-scroll::-webkit-scrollbar{height:9px;width:9px}
.bs-scroll::-webkit-scrollbar-thumb{background:#334155;border-radius:8px}
.bs-scroll::-webkit-scrollbar-track{background:transparent}
table.bs{ border-collapse:separate; border-spacing:0; width:100%;
  min-width:1180px; color:var(--txt); font-size:12.5px; }
table.bs thead th{
  position:sticky; top:0; z-index:5;
  background:linear-gradient(180deg,#111c33 0%,#0d1729 100%);
  color:#cbd5e1; font-weight:600; font-size:10.5px; letter-spacing:.09em;
  text-transform:uppercase; text-align:center; white-space:nowrap;
  padding:11px 10px; border-bottom:1px solid rgba(148,163,184,.22);
}
table.bs thead th:first-child{ left:0; z-index:7; text-align:left; }
table.bs tbody td{
  padding:7px 9px; text-align:center; white-space:nowrap;
  border-bottom:1px solid rgba(148,163,184,.07);
}
table.bs tbody tr:hover td{ background:rgba(96,165,250,.07); }
table.bs tbody tr:last-child td{ border-bottom:none; }
td.bs-pair, th.bs-pair{
  position:sticky; left:0; z-index:4; text-align:left !important;
  background:#0f172a; font-weight:650; letter-spacing:.2px;
  box-shadow:1px 0 0 rgba(148,163,184,.16); min-width:104px;
}
table.bs tbody tr:hover td.bs-pair{ background:#152238; }
tr.bs-off td{ opacity:.46; }
tr.bs-off td.bs-pair{ opacity:.75; }
.chip{ display:inline-block; min-width:74px; padding:3.5px 9px;
  border-radius:999px; font-size:10.5px; font-weight:600; letter-spacing:.02em;
  border:1px solid transparent; line-height:1.45; }
.c-bull{ background:rgba(16,185,129,.16); color:#6ee7b7;
  border-color:rgba(16,185,129,.42); }
.c-bear{ background:rgba(244,63,94,.15); color:#fda4af;
  border-color:rgba(244,63,94,.40); }
.c-rbull{ background:rgba(16,185,129,.09); color:#86efac;
  border-color:rgba(16,185,129,.26); font-style:italic; }
.c-rbear{ background:rgba(244,63,94,.09); color:#fecdd3;
  border-color:rgba(244,63,94,.26); font-style:italic; }
.c-range{ background:rgba(148,163,184,.12); color:#cbd5e1;
  border-color:rgba(148,163,184,.28); }
.c-void{ color:#64748b; font-size:12px; }
.grade{ display:inline-flex; align-items:center; justify-content:center;
  min-width:38px; height:23px; border-radius:7px; font-weight:800;
  font-size:11.5px; letter-spacing:.03em; color:#0b1220;
  box-shadow:0 2px 8px -2px rgba(0,0,0,.65); }
.g-ap{ background:linear-gradient(135deg,#fde68a,#f59e0b); }
.g-a { background:linear-gradient(135deg,#d9f99d,#84cc16); }
.g-bp{ background:linear-gradient(135deg,#a7f3d0,#10b981); }
.g-b { background:linear-gradient(135deg,#bfdbfe,#60a5fa); }
.mtf{ display:flex; flex-direction:column; gap:3px; align-items:stretch;
  min-width:118px; }
.mtf-top{ display:flex; justify-content:space-between; align-items:baseline;
  font-size:10.5px; }
.mtf-dir{ font-weight:650; letter-spacing:.02em; }
.mtf-pct{ font-variant-numeric:tabular-nums; color:#e2e8f0; font-weight:700; }
.mtf-bar{ height:4px; border-radius:99px; background:rgba(148,163,184,.16);
  overflow:hidden; }
.mtf-fill{ height:100%; border-radius:99px; }
.f-bull{ background:linear-gradient(90deg,#34d399,#10b981); }
.f-bear{ background:linear-gradient(90deg,#fb7185,#e11d48); }
.f-range{ background:linear-gradient(90deg,#94a3b8,#64748b); }
.nc{ display:inline-flex; align-items:center; justify-content:center;
  min-width:26px; height:23px; padding:0 7px; border-radius:7px;
  font-weight:750; font-size:11.5px; font-variant-numeric:tabular-nums; }
.nc5{ background:rgba(16,185,129,.22); color:#6ee7b7;
  border:1px solid rgba(16,185,129,.5); }
.nc3{ background:rgba(16,185,129,.14); color:#86efac;
  border:1px solid rgba(16,185,129,.34); }
.nc1{ background:rgba(245,158,11,.16); color:#fcd34d;
  border:1px solid rgba(245,158,11,.4); }
.nc0{ background:rgba(148,163,184,.13); color:#cbd5e1;
  border:1px solid rgba(148,163,184,.3); }
.ncn{ background:rgba(244,63,94,.16); color:#fda4af;
  border:1px solid rgba(244,63,94,.42); }
.num{ font-variant-numeric:tabular-nums; font-feature-settings:"tnum";
  color:#dbeafe; font-size:12px; }
.num-soft{ font-variant-numeric:tabular-nums; color:#93a3b8; font-size:11.5px; }
.dot{ display:inline-flex; align-items:center; gap:6px; font-size:10.5px;
  color:#cbd5e1; }
.dot i{ width:7px; height:7px; border-radius:50%; display:inline-block; }
.dot-on i{ background:#34d399; box-shadow:0 0 8px rgba(52,211,153,.85); }
.dot-off i{ background:#f43f5e; box-shadow:0 0 8px rgba(244,63,94,.75); }
.bs-foot{ display:flex; flex-wrap:wrap; gap:14px; padding:9px 14px;
  border-top:1px solid var(--line); background:rgba(2,6,23,.5);
  color:var(--muted); font-size:10.5px; letter-spacing:.02em; }
</style>
"""

_TREND_CHIP_CLASS: Final[Mapping[str, str]] = {
    "Bullish": "c-bull",
    "Bearish": "c-bear",
    "Retracement Bull": "c-rbull",
    "Retracement Bear": "c-rbear",
    "Range": "c-range",
}
_TREND_CHIP_LABEL: Final[Mapping[str, str]] = {
    "Bullish": "Bullish",
    "Bearish": "Bearish",
    "Retracement Bull": "Retr. Bull",
    "Retracement Bear": "Retr. Bear",
    "Range": "Range",
}
_GRADE_CLASS: Final[Mapping[str, str]] = {
    "A+": "g-ap", "A": "g-a", "B+": "g-bp", "B": "g-b",
}


def _esc(value: Any) -> str:
    return _html.escape("" if value is None else str(value), quote=True)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _cell_trend(value: Any) -> str:
    if _is_missing(value):
        return '<span class="c-void">—</span>'
    key = str(value)
    css = _TREND_CHIP_CLASS.get(key, "c-range")
    label = _TREND_CHIP_LABEL.get(key, key)
    return f'<span class="chip {css}">{_esc(label)}</span>'


def _cell_grade(value: Any) -> str:
    if _is_missing(value):
        return '<span class="c-void">—</span>'
    g = str(value)
    return f'<span class="grade {_GRADE_CLASS.get(g, "g-b")}">{_esc(g)}</span>'


def _cell_mtf(direction: Any, pct: Any) -> str:
    if _is_missing(direction):
        return '<span class="c-void">—</span>'
    d = str(direction)
    try:
        p = 0 if _is_missing(pct) else int(float(pct))
    except (TypeError, ValueError):
        p = 0
    p = max(0, min(100, p))
    if d == "Bullish":
        fill, color = "f-bull", "#6ee7b7"
    elif d == "Bearish":
        fill, color = "f-bear", "#fda4af"
    else:
        fill, color = "f-range", "#cbd5e1"
    return (
        '<div class="mtf"><div class="mtf-top">'
        f'<span class="mtf-dir" style="color:{color}">{_esc(d)}</span>'
        f'<span class="mtf-pct">{p}%</span></div>'
        f'<div class="mtf-bar"><div class="mtf-fill {fill}" style="width:{p}%"></div>'
        "</div></div>"
    )


def _cell_nc(value: Any) -> str:
    if _is_missing(value):
        return '<span class="c-void">—</span>'
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return f'<span class="nc nc0">{_esc(value)}</span>'
    if n >= 5:
        css = "nc5"
    elif n >= 3:
        css = "nc3"
    elif n >= 1:
        css = "nc1"
    elif n == 0:
        css = "nc0"
    else:
        css = "ncn"
    return f'<span class="nc {css}">{n}</span>'


def _cell_atr(value: Any) -> str:
    if _is_missing(value):
        return '<span class="c-void">—</span>'
    return f'<span class="num-soft">{_esc(_fmt_atr_text(value))}</span>'


def _cell_num(value: Any, soft: bool = False) -> str:
    if _is_missing(value):
        return '<span class="c-void">—</span>'
    css = "num-soft" if soft else "num"
    return f'<span class="{css}">{_esc(_fmt_display_num(value))}</span>'


def _cell_status(tradable: Any, reason: Any) -> str:
    ok = False if _is_missing(tradable) else bool(tradable)
    if ok:
        return '<span class="dot dot-on"><i></i>OK</span>'
    label = "—" if _is_missing(reason) else str(reason)
    short = label if len(label) <= 26 else label[:24] + "…"
    return (
        f'<span class="dot dot-off" title="{_esc(label)}"><i></i>{_esc(short)}</span>'
    )


def _render_row_html(row: Mapping[str, Any], cols: Sequence[str]) -> str:
    tradable = row.get("Tradable")
    off = "" if (not _is_missing(tradable) and bool(tradable)) else " class=\"bs-off\""
    cells: List[str] = []
    for col in cols:
        if col == "Paire":
            cells.append(f'<td class="bs-pair">{_esc(row.get("Paire"))}</td>')
        elif col == "Quality":
            cells.append(f"<td>{_cell_grade(row.get('Quality'))}</td>")
        elif col == "MTF":
            cells.append(
                f"<td>{_cell_mtf(row.get('MTF_direction'), row.get('MTF_pct'))}</td>"
            )
        elif col in _TF_COLS:
            cells.append(f"<td>{_cell_trend(row.get(col))}</td>")
        elif col == "NC":
            cells.append(f"<td>{_cell_nc(row.get('NC'))}</td>")
        elif col == "Tradable":
            cells.append(
                f"<td>{_cell_status(tradable, row.get('Tradable_reason'))}</td>"
            )
        elif col in ("Age D1", "current_price"):
            cells.append(f"<td>{_cell_num(row.get(col))}</td>")
        elif col in _ATR_COLUMNS:
            cells.append(f"<td>{_cell_atr(row.get(col))}</td>")
        else:
            cells.append(f"<td>{_cell_num(row.get(col), soft=True)}</td>")
    return f"<tr{off}>" + "".join(cells) + "</tr>"


def render_premium_table(df: pd.DataFrame) -> str:
    cols = [c for c in DISPLAY_COLS if c in df.columns or c == "MTF"]
    max_h = int(min(760, max(320, len(df) * 39 + 64)))
    head = "".join(
        f'<th class="bs-pair">{_esc(_DISPLAY_HEADERS.get(c, c))}</th>'
        if c == "Paire"
        else f"<th>{_esc(_DISPLAY_HEADERS.get(c, c))}</th>"
        for c in cols
    )
    body = "".join(
        _render_row_html(row, cols) for row in df.to_dict(orient="records")
    )
    foot = (
        '<div class="bs-foot">'
        "<span>Tri : Grade › Tradable › NC › MTF %</span>"
        "<span>Chips pleines = tendance franche · italique = retracement</span>"
        "<span>Lignes atténuées = non tradables (survolez le statut)</span>"
        "</div>"
    )
    return (
        _PREMIUM_CSS.replace("__MAXH__", str(max_h))
        + '<div class="bs-wrap"><div class="bs-scroll"><table class="bs">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        f"{foot}</div>"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 23 — STREAMLIT UI HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _check_running_flag_ttl() -> None:
    started_at = st.session_state.get("_analysis_started_at")
    run_id = st.session_state.get("_analysis_run_id")
    if started_at and run_id:
        elapsed = (datetime.now(UTC) - started_at).total_seconds()
        if elapsed > CFG.ops.streamlit_running_flag_ttl_sec:
            st.session_state["_analysis_running"] = False
            st.session_state["_analysis_started_at"] = None
            st.session_state["_analysis_run_id"] = None


def _style_trend(v: Any) -> str:
    if not isinstance(v, str):
        return ""
    if "Retracement Bull" in v:
        return f"background-color:{TREND_COLORS['Retracement Bull']};color:white"
    if "Retracement Bear" in v:
        return f"background-color:{TREND_COLORS['Retracement Bear']};color:white"
    if "Bull" in v:
        return f"background-color:{TREND_COLORS['Bullish']};color:white;font-weight:bold"
    if "Bear" in v:
        return f"background-color:{TREND_COLORS['Bearish']};color:white;font-weight:bold"
    if "Range" in v:
        return f"background-color:{TREND_COLORS['Range']};color:white"
    return ""


def _style_quality(s: pd.Series) -> List[str]:
    grade_css = {"A+": "#fbbf24", "A": "#a3e635", "B+": "#34d399", "B": "#60a5fa"}
    if s.name != "Quality":
        return [""] * len(s)
    return [
        f"color:black;font-weight:bold;background-color:{grade_css.get(str(x), '#9ca3af')}"
        for x in s
    ]


def _style_nc(s: pd.Series) -> List[str]:
    if s.name != "NC":
        return [""] * len(s)
    out: List[str] = []
    for v in s:
        try:
            if v is None or pd.isna(v):
                out.append("")
                continue
            n = int(v)
            if n >= 5:
                out.append("background-color:#1D9E75;color:white;font-weight:bold")
            elif n >= 3:
                out.append("background-color:#27ae60;color:white;font-weight:bold")
            elif n >= 1:
                out.append("background-color:#f39c12;color:white;font-weight:bold")
            elif n == 0:
                out.append("background-color:#e67e22;color:white")
            else:
                out.append("background-color:#e74c3c;color:white;font-weight:bold")
        except (ValueError, TypeError):
            out.append("")
    return out


def _sidebar_config() -> Tuple[bool, bool]:
    with st.sidebar:
        st.header("⚙️ Configuration")
        only_best = st.checkbox("Afficher uniquement Grade A+ / A", value=False)
        premium = st.toggle(
            "Vue premium (recommandée)", value=True,
            help="Désactivez pour retrouver le tableau interactif Streamlit "
                 "(tri par clic sur les en-têtes).",
        )
        st.info(
            f"Workers : {CFG.ops.max_workers} · Timeout : {CFG.ops.analysis_timeout_sec}s\n\n"
            f"Cache TTL : M={CFG.cache.ttl_m // 60}m W={CFG.cache.ttl_w // 60}m "
            f"D={CFG.cache.ttl_d // 60}m"
        )
        if not is_fx_market_open():
            st.warning("📅 Marché FX fermé — données potentiellement obsolètes.")
        st.markdown("---")
        if st.button("🗑️ Vider le cache", width="stretch"):
            _get_candle_cache().clear()
            if _STREAMLIT_AVAILABLE and _is_streamlit_runtime():
                try:
                    st.cache_data.clear()
                except Exception as e:
                    _log.debug("Streamlit cache_data clear failed: %s", e)
            for key in (
                "df", "df_ts", "df_meta", "pdf_buf", "pdf_buf_hash",
                "_last_run_failed",
            ):
                st.session_state.pop(key, None)
            st.success("Cache vidé.")
    return only_best, premium


def _render_metrics(df: pd.DataFrame) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Instruments", len(df))
    c2.metric("Setups A+", int((df["Quality"] == "A+").sum()))
    c3.metric("Setups A", int((df["Quality"] == "A").sum()))
    c4.metric("Setups B", int(df["Quality"].isin(["B+", "B"]).sum()))
    if "Tradable" in df.columns:
        c5.metric("Tradables", int(df["Tradable"].fillna(False).astype(bool).sum()))
    else:
        c5.metric("Tradables", "—")


def _emit_warnings(warnings: List[str], meta: Dict[str, Any]) -> None:
    if meta.get("timed_out"):
        st.error("⏱️ Analyse interrompue — connexion OANDA dégradée.")
    if meta.get("system_degraded"):
        st.error(
            "🛑 Run dégradé : échecs répétés non identifiés — "
            "résultats à vérifier avant usage."
        )
    completeness = meta.get("completeness", 0.0)
    if completeness < 1.0:
        st.markdown(
            f"<div class='degraded-warning'>ℹ️ <b>Couverture</b> : "
            f"<b>{completeness:.0%}</b> des instruments analysés.</div>",
            unsafe_allow_html=True,
        )
    for w in warnings:
        st.warning(f"⚠️ {w}")


def _hash_dataframe_for_pdf(df: pd.DataFrame) -> str:
    try:
        h = hashlib.sha256()
        h.update(str(len(df)).encode())
        for col in (
            "Paire", "Quality", "MTF", "NC", "current_price",
            "ATR Daily", "ATR H4", "ATR H1", "ATR 15m",
            "Tradable", "Tradable_reason",
        ):
            if col in df.columns:
                h.update(col.encode())
                h.update(str(df[col].tolist()).encode())
        return h.hexdigest()
    except Exception:
        return str(time.time())


def _run_analysis_action(acc: str, tok: SecretToken) -> None:
    run_id = datetime.now(UTC).isoformat()
    st.session_state["_analysis_running"] = True
    st.session_state["_analysis_started_at"] = datetime.now(UTC)
    st.session_state["_analysis_run_id"] = run_id
    try:
        with st.spinner("Analyse Multi-Timeframe en cours..."):
            df, meta, warnings = analyze_all(acc, tok)
            _emit_warnings(warnings, meta)
            # P1-22 : un run sans aucune paire exploitable ne remplace pas le
            # tableau precedent ; il est signale et les exports sont coupes.
            usable = (
                not df.empty
                and float(meta.get("completeness", 0.0) or 0.0) > 0.0
            )
            if usable:
                st.session_state["df"] = df
                st.session_state["df_ts"] = datetime.now(UTC)
                st.session_state["df_meta"] = meta
                st.session_state.pop("pdf_buf", None)
                st.session_state.pop("pdf_buf_hash", None)
                st.session_state["_last_run_failed"] = False
            else:
                st.session_state["_last_run_failed"] = True
    except Exception as exc:
        _log_incident(
            IncidentCode.UNKNOWN, "main analysis failed",
            err=type(exc).__name__, level=logging.ERROR, exc_info=True,
        )
        st.session_state["_last_run_failed"] = True
        st.error(f"❌ Erreur critique : {type(exc).__name__}")
    finally:
        if st.session_state.get("_analysis_run_id") == run_id:
            st.session_state["_analysis_running"] = False
            st.session_state["_analysis_started_at"] = None
            st.session_state["_analysis_run_id"] = None


def _prepare_display_df(only_best: bool) -> pd.DataFrame:
    df = st.session_state["df"].copy(deep=True)
    if only_best:
        df = df[df["Quality"].isin(["A+", "A"])].copy(deep=True)
    df = sort_results(df)
    return df.drop(columns=list(_INTERNAL_COLS), errors="ignore").copy(deep=True)


def _get_pdf_buffer(df_clean: pd.DataFrame, note: str = "") -> BytesIO:
    df_hash = _hash_dataframe_for_pdf(df_clean)
    if note:
        df_hash = f"{df_hash}:{note}"
    if (
        st.session_state.get("pdf_buf") is None
        or st.session_state.get("pdf_buf_hash") != df_hash
    ):
        st.session_state["pdf_buf"] = create_pdf(df_clean, note)
        st.session_state["pdf_buf_hash"] = df_hash
    buf: BytesIO = st.session_state["pdf_buf"]
    try:
        buf.seek(0)
    except (ValueError, AttributeError):
        pass
    return buf


def _export_timestamp(meta: Any) -> str:
    """Horodatage des fichiers : instant du snapshot, pas du rendu (P1-16)."""
    raw = meta.get("snapshot_to") if isinstance(meta, Mapping) else None
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(
                raw.replace("Z", "+00:00")
            ).strftime("%Y%m%d_%H%M")
        except ValueError:
            pass
    return datetime.now(UTC).strftime("%Y%m%d_%H%M")


def _render_downloads(
    df_clean: pd.DataFrame,
    df_full: Optional[pd.DataFrame] = None,
    enabled: bool = True,
) -> None:
    if not enabled:
        st.info("Téléchargements désactivés : le dernier run a échoué.")
        return
    df_data = df_full if df_full is not None else df_clean
    ts = _export_timestamp(st.session_state.get("df_meta"))
    note = ""
    if df_full is not None and len(df_clean) != len(df_data):
        note = f"vue filtrée : {len(df_clean)}/{len(df_data)} instruments"
    c1, c2, c3 = st.columns(3)
    with c1:
        try:
            pdf_bytes = _get_pdf_buffer(df_clean, note).getvalue()
        except Exception as exc:  # P1-13 : aucun téléchargement en cas d'échec
            _log_incident(
                IncidentCode.PDF_ERROR, "PDF export failed",
                err=type(exc).__name__, level=logging.ERROR,
            )
            st.error(f"📄 PDF indisponible : {type(exc).__name__}")
        else:
            st.download_button(
                "📄 PDF", data=pdf_bytes,
                file_name=f"Bluestar_GPS_{ts}.pdf",
                mime="application/pdf", width="stretch",
            )
    with c2:
        st.download_button(
            "📊 CSV", data=export_csv(df_data),
            file_name=f"Bluestar_GPS_{ts}.csv",
            mime="text/csv", width="stretch",
        )
    with c3:
        st.download_button(
            "🗂️ JSON", data=export_json(df_data, st.session_state.get("df_meta")),
            file_name=f"Bluestar_GPS_{ts}.json",
            mime="application/json", width="stretch",
        )


def _render_interactive_table(df_clean: pd.DataFrame) -> None:
    cols_present = [c for c in DISPLAY_COLS if c in df_clean.columns]
    if "Tradable_reason" in df_clean.columns:
        cols_present.append("Tradable_reason")
    num_cols = [c for c in _NUMERIC_DISPLAY_COLS if c in cols_present]
    formatters = {
        c: (_fmt_atr_text if c in _ATR_COLUMNS else _fmt_display_num)
        for c in num_cols
    }
    styled = (
        df_clean[cols_present].style
        .format(formatters, na_rep="—")
        .apply(_style_quality, axis=0)
        .apply(_style_nc, axis=0)
        .map(_style_trend)
    )
    st.dataframe(
        styled,
        height=min(800, max(400, (len(df_clean) + 1) * 38 + 10)),
        width="stretch",
        hide_index=True,
    )


def _init_session_state() -> None:
    defaults = {
        "_analysis_run_id": None,
        "_analysis_running": False,
        "_analysis_started_at": None,
        "_last_run_failed": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    _configure_streamlit_ui()

    st.markdown(
        f"<div class='main-header'><h1>🧭 BLUESTAR HEDGE FUND GPS V{APP_VERSION}</h1>"
        "<p style='margin:6px 0 0;font-size:.85em;opacity:.78;letter-spacing:.06em'>"
        "INSTITUTIONAL MULTI-TIMEFRAME ENGINE</p></div>",
        unsafe_allow_html=True,
    )

    acc, tok = _load_secrets()
    if not acc or not tok:
        st.error(
            "❌ Secrets OANDA manquants ou invalides — "
            "configurez OANDA_ACCOUNT_ID (XXX-XXX-XXXXXX-XXX) "
            "et OANDA_ACCESS_TOKEN (≥32 chars)."
        )
        st.stop()

    _init_session_state()
    _check_running_flag_ttl()
    only_best, premium = _sidebar_config()

    is_running = bool(st.session_state.get("_analysis_running", False))
    if st.button(
        "🚀 LANCER L'ANALYSE TOUS ACTIFS",
        type="primary",
        width="stretch",
        disabled=is_running,
    ):
        _run_analysis_action(acc, tok)

    if "df" not in st.session_state:
        return

    df_ts = st.session_state.get("df_ts")
    if df_ts:
        age_min = (datetime.now(UTC) - df_ts).total_seconds() / 60
        if age_min > CFG.ops.data_max_age_min:
            st.markdown(
                f"<div class='stale-warning'>⏰ <b>Données périmées</b> — "
                f"dernière analyse il y a <b>{age_min:.0f} min</b>. Relancez.</div>",
                unsafe_allow_html=True,
            )

    run_failed = bool(st.session_state.get("_last_run_failed"))
    if run_failed:
        st.markdown(
            "<div class='stale-warning'>⚠️ <b>Dernier run en échec</b> — "
            "tableau du run précédent conservé, téléchargements désactivés.</div>",
            unsafe_allow_html=True,
        )

    df_clean = _prepare_display_df(only_best)
    if df_clean.empty:
        st.info("Aucun résultat à afficher pour les filtres actuels.")
        return

    _render_metrics(df_clean)
    st.write("")

    if premium:
        st.markdown(render_premium_table(df_clean), unsafe_allow_html=True)
    else:
        _render_interactive_table(df_clean)

    st.write("")
    _render_downloads(df_clean, st.session_state["df"], enabled=not run_failed)


if __name__ == "__main__":
    main()
