"""
security.py — Protocolos de seguridad y uso responsable para MedImage.

IE8: Integra protocolos de seguridad considerando criterios eticos,
     normativos y de privacidad en contextos de produccion.

Implementa:
- Sanitizacion de inputs para prevenir inyeccion
- Rate limiting basico por sesion
- Anonimizacion de datos sensibles en logs
- Validacion de RUT chileno
- Politicas de privacidad (Ley 19.628)
"""

import re
import time
import logging
from collections import defaultdict

logger = logging.getLogger("medimage.security")

# ---------------------------------------------------------------------------
# Rate limiting por sesion
# ---------------------------------------------------------------------------
_rate_limits: dict[str, list[float]] = defaultdict(list)
MAX_REQUESTS_PER_MINUTE = 20
RATE_WINDOW_SECONDS = 60


def check_rate_limit(session_id: str) -> bool:
    now = time.time()
    _rate_limits[session_id] = [
        t for t in _rate_limits[session_id]
        if now - t < RATE_WINDOW_SECONDS
    ]

    if len(_rate_limits[session_id]) >= MAX_REQUESTS_PER_MINUTE:
        logger.warning(
            "Rate limit excedido | session=%s | requests=%d",
            session_id[:8],
            len(_rate_limits[session_id]),
        )
        return False

    _rate_limits[session_id].append(now)
    return True


# ---------------------------------------------------------------------------
# Sanitizacion de inputs
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    r"(?i)(drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set)",
    r"(?i)(union\s+select|or\s+1\s*=\s*1)",
    r"<script[^>]*>",
    r"javascript:",
    r"on\w+\s*=",
]


def sanitize_input(text: str) -> str:
    text = text.strip()
    if len(text) > 2000:
        text = text[:2000]
        logger.warning("Input truncado a 2000 caracteres")

    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, text):
            logger.warning("Patron sospechoso detectado en input: %s", pattern)
            text = re.sub(pattern, "[FILTRADO]", text)

    return text


# ---------------------------------------------------------------------------
# Anonimizacion de datos sensibles en logs
# ---------------------------------------------------------------------------
def anonymize_rut(rut: str) -> str:
    if not rut:
        return rut
    clean = rut.replace(".", "").replace("-", "")
    if len(clean) >= 4:
        return clean[:2] + "*" * (len(clean) - 4) + clean[-2:]
    return "***"


def anonymize_name(name: str) -> str:
    if not name:
        return name
    parts = name.split()
    if len(parts) >= 2:
        return parts[0] + " " + parts[-1][0] + "***"
    return name[0] + "***"


def anonymize_for_log(text: str) -> str:
    rut_pattern = r'\b\d{1,2}\.?\d{3}\.?\d{3}-?[\dkK]\b'
    text = re.sub(rut_pattern, "[RUT_ANONIMIZADO]", text)
    return text


# ---------------------------------------------------------------------------
# Validacion de RUT chileno
# ---------------------------------------------------------------------------
def validar_rut(rut: str) -> bool:
    clean = rut.replace(".", "").replace("-", "").upper()
    if len(clean) < 2:
        return False

    body = clean[:-1]
    dv = clean[-1]

    if not body.isdigit():
        return False

    total = 0
    factor = 2
    for digit in reversed(body):
        total += int(digit) * factor
        factor = factor + 1 if factor < 7 else 2

    remainder = 11 - (total % 11)
    expected = "K" if remainder == 10 else ("0" if remainder == 11 else str(remainder))

    return dv == expected


# ---------------------------------------------------------------------------
# Politicas de privacidad
# ---------------------------------------------------------------------------
PRIVACY_NOTICE = """
AVISO DE PRIVACIDAD — Centro MedImage

De acuerdo con la Ley 19.628 sobre Proteccion de la Vida Privada:

1. Los datos personales recopilados (nombre, RUT) se utilizan exclusivamente
   para la gestion de citas medicas.
2. No se comparten datos con terceros sin consentimiento explicito.
3. Los datos se almacenan de forma segura en el servidor local del centro.
4. El paciente tiene derecho a solicitar la eliminacion de sus datos.
5. Las conversaciones se registran para mejorar la calidad del servicio,
   con datos sensibles anonimizados en los logs.
"""


def get_security_headers() -> dict:
    return {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
        "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    }
