"""NavIC / GNSS positioning interface and NMEA 0183 parser for AEGIS.

Design & integrity rules:
- Distinguishes NavIC-indicated NMEA streams (talker 'GI' or NMEA 4.11 GSA
  System ID 6), standard multi-GNSS ('GP'/'GL'/'GA'/'GN' without NavIC),
  manual coordinate entry, and clearly labeled Demonstration (Simulated) mode.
- NMEA XOR checksums verify message integrity only; they do NOT authenticate
  a physical NavIC receiver.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


TALKER_CONSTELLATION_MAP = {
    "GI": "NavIC (IRNSS)",
    "GP": "GPS",
    "GL": "GLONASS",
    "GA": "Galileo",
    "GB": "BeiDou",
    "BD": "BeiDou",
    "GN": "Multi-GNSS",
}


@dataclass
class GNSSHardwareStatus:
    """Honest report of local GNSS/NavIC receiver hardware availability."""

    detected_devices: list[str]
    navic_hardware_verified: bool
    status_summary: str


@dataclass
class GNSSIncidentReport:
    """Timestamped, georeferenced field or UAV observation."""

    report_id: str
    timestamp_utc: str
    latitude: float
    longitude: float
    accuracy_m: Optional[float]
    constellation: str
    positioning_mode: str  # NAVIC_INDICATED_NMEA | STANDARD_GNSS | MANUAL_ENTRY | DEMONSTRATION_SIMULATED
    source_label: str
    observer_type: str  # "Ground Team" | "UAV" | "Emergency Dispatch"
    notes: str
    satellites_used: Optional[int] = None
    hdop: Optional[float] = None
    navic_satellites_in_view: int = 0
    in_flood_zone: Optional[bool] = None
    nearest_corridor: Optional[str] = None
    raw_nmea_talkers: list[str] = field(default_factory=list)


def check_local_gnss_hardware() -> GNSSHardwareStatus:
    """Check for local serial GNSS/NavIC receivers without faking availability."""
    candidates = sorted(
        glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/gps*")
    )
    if not candidates:
        return GNSSHardwareStatus(
            detected_devices=[],
            navic_hardware_verified=False,
            status_summary="No local serial GNSS/NavIC receiver detected (/dev/ttyACM*, /dev/ttyUSB*). Using NMEA upload, manual entry, or Demonstration Mode.",
        )
    return GNSSHardwareStatus(
        detected_devices=candidates,
        navic_hardware_verified=False,
        status_summary=f"Serial device(s) present ({', '.join(candidates)}), but NavIC capability is unverified until NMEA 'GI' / System ID 6 sentences are parsed.",
    )


def _verify_nmea_checksum(sentence: str) -> bool:
    """Validate NMEA 0183 XOR checksum if present."""
    if "*" not in sentence:
        return True
    body, _, chk = sentence.partition("*")
    body = body.lstrip("$!")
    try:
        expected = int(chk[:2], 16)
    except ValueError:
        return False
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    return calc == expected


def _nmea_deg_to_decimal(raw_val: str, hemi: str) -> Optional[float]:
    """Convert NMEA ddmm.mmmm / dddmm.mmmm to signed decimal degrees."""
    if not raw_val or not hemi or "." not in raw_val:
        return None
    try:
        dot_idx = raw_val.index(".")
        deg_digits = dot_idx - 2
        if deg_digits <= 0:
            return None
        degrees = float(raw_val[:deg_digits])
        minutes = float(raw_val[deg_digits:])
        decimal = degrees + minutes / 60.0
        if hemi in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except ValueError:
        return None


MAX_NMEA_CHARS = 50_000
MAX_NMEA_LINES = 500


def parse_nmea_sentences(
    nmea_text: str,
    is_demo: bool = False,
    observer_type: str = "Ground Team",
    notes: str = "",
    report_id: str = "NMEA-01",
) -> GNSSIncidentReport:
    """Parse NMEA 0183 sentences ($GIGGA, $GNGGA, $GIRMC, $GNRMC, $GIGSA, $GIGSV)."""
    if len(nmea_text) > MAX_NMEA_CHARS:
        raise ValueError(f"NMEA input exceeds maximum allowed length ({MAX_NMEA_CHARS:,} characters).")
    lines_list = nmea_text.splitlines()
    if len(lines_list) > MAX_NMEA_LINES:
        raise ValueError(f"NMEA input exceeds maximum allowed line count ({MAX_NMEA_LINES} lines).")
    lat: Optional[float] = None
    lon: Optional[float] = None
    utc_time: Optional[str] = None
    sats_used: Optional[int] = None
    hdop: Optional[float] = None
    fix_quality: int = 0
    talkers: set[str] = set()
    navic_sats_in_view = 0
    has_navic_signal = False

    for raw_line in nmea_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("$"):
            continue
        if not _verify_nmea_checksum(line):
            continue

        body = line.split("*")[0][1:]
        fields = body.split(",")
        if not fields or len(fields[0]) < 5:
            continue

        header = fields[0].upper()
        talker = header[:2]
        msg_type = header[2:]
        talkers.add(talker)

        if talker == "GI":
            has_navic_signal = True

        if msg_type == "GGA" and len(fields) >= 10:
            utc_time = fields[1] or utc_time
            parsed_lat = _nmea_deg_to_decimal(fields[2], fields[3])
            parsed_lon = _nmea_deg_to_decimal(fields[4], fields[5])
            if parsed_lat is not None and parsed_lon is not None:
                lat, lon = parsed_lat, parsed_lon
            try:
                fix_quality = int(fields[6]) if fields[6] else fix_quality
            except ValueError:
                pass
            try:
                sats_used = int(fields[7]) if fields[7] else sats_used
            except ValueError:
                pass
            try:
                hdop = float(fields[8]) if fields[8] else hdop
            except ValueError:
                pass

        elif msg_type == "RMC" and len(fields) >= 7:
            if fields[2] == "A":
                utc_time = fields[1] or utc_time
                parsed_lat = _nmea_deg_to_decimal(fields[3], fields[4])
                parsed_lon = _nmea_deg_to_decimal(fields[5], fields[6])
                if parsed_lat is not None and parsed_lon is not None:
                    lat, lon = parsed_lat, parsed_lon
                    if fix_quality == 0:
                        fix_quality = 1

        elif msg_type == "GSA" and len(fields) >= 19:
            # NMEA 4.11 GSA trailing field is GNSS System ID (6 = NavIC/IRNSS)
            if fields[-1].strip() == "6":
                has_navic_signal = True

        elif msg_type == "GSV" and len(fields) >= 4:
            if talker == "GI":
                has_navic_signal = True
                try:
                    navic_sats_in_view = max(navic_sats_in_view, int(fields[3]))
                except ValueError:
                    pass

    if lat is None or lon is None:
        raise ValueError("No valid GGA or RMC coordinates found in NMEA input.")

    constellations = [TALKER_CONSTELLATION_MAP.get(t, t) for t in sorted(talkers)]
    if has_navic_signal and "NavIC (IRNSS)" not in constellations:
        constellations.insert(0, "NavIC (IRNSS)")
    constellation_str = " + ".join(constellations) if constellations else "Unknown"

    # Estimate horizontal accuracy from HDOP (standard ~2.5m UERE heuristic)
    est_accuracy_m = round(hdop * 2.5, 1) if hdop is not None else None

    if is_demo:
        mode = "DEMONSTRATION_SIMULATED"
        source_label = "Demonstration Mode (Simulated NMEA)"
    elif has_navic_signal and fix_quality > 0:
        mode = "NAVIC_INDICATED_NMEA"
        source_label = "Parsed NMEA (NavIC/IRNSS Indicated — Unauthenticated Stream)"
    else:
        mode = "STANDARD_GNSS"
        source_label = "Parsed NMEA (Standard GNSS — No NavIC Talker)"

    ts_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if utc_time and len(utc_time) >= 6:
        ts_iso = f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}T{utc_time[0:2]}:{utc_time[2:4]}:{utc_time[4:6]}Z"

    return GNSSIncidentReport(
        report_id=report_id,
        timestamp_utc=ts_iso,
        latitude=lat,
        longitude=lon,
        accuracy_m=est_accuracy_m,
        constellation=constellation_str,
        positioning_mode=mode,
        source_label=source_label,
        observer_type=observer_type,
        notes=notes or "Parsed from NMEA 0183 stream",
        satellites_used=sats_used,
        hdop=hdop,
        navic_satellites_in_view=navic_sats_in_view,
        raw_nmea_talkers=sorted(talkers),
    )


def _with_nmea_checksum(body: str) -> str:
    """Attach a valid NMEA 0183 XOR checksum to a sentence body."""
    clean = body.lstrip("$!")
    calc = 0
    for ch in clean:
        calc ^= ord(ch)
    return f"${clean}*{calc:02X}"


def _decimal_to_nmea(val: float, is_lat: bool) -> tuple[str, str]:
    """Convert decimal degrees to NMEA ddmm.mmmm / dddmm.mmmm and hemisphere."""
    hemi = ("N" if val >= 0 else "S") if is_lat else ("E" if val >= 0 else "W")
    abs_val = abs(val)
    deg = int(abs_val)
    mins = (abs_val - deg) * 60.0
    fmt = f"{deg:02d}{mins:07.4f}" if is_lat else f"{deg:03d}{mins:07.4f}"
    return fmt, hemi


def get_demo_nmea_for_coords(lat: float = 26.9520, lon: float = 94.1650) -> str:
    """Return a clearly labeled simulated NMEA 0183 sample for given coordinates (default: Majuli, Assam)."""
    lat_str, lat_h = _decimal_to_nmea(lat, is_lat=True)
    lon_str, lon_h = _decimal_to_nmea(lon, is_lat=False)
    lines = [
        f"GIGGA,044510.00,{lat_str},{lat_h},{lon_str},{lon_h},1,08,1.1,85.0,M,-52.0,M,,",
        "GIGSV,1,1,05,01,62,145,42,02,58,198,40,03,49,112,38,06,54,230,41,6",
        f"GNRMC,044510.00,A,{lat_str},{lat_h},{lon_str},{lon_h},0.0,0.0,011226,,,A",
    ]
    return "\n".join(_with_nmea_checksum(line) for line in lines)


def get_demo_incidents_from_region(region: Any) -> list[GNSSIncidentReport]:
    """Build clearly labeled DEMONSTRATION_SIMULATED incidents from a RegionConfig."""
    incidents: list[GNSSIncidentReport] = []
    for item in getattr(region, "demo_incidents", []):
        incidents.append(
            GNSSIncidentReport(
                report_id=item["report_id"],
                timestamp_utc=item["timestamp_utc"],
                latitude=float(item["latitude"]),
                longitude=float(item["longitude"]),
                accuracy_m=item.get("accuracy_m"),
                constellation="NavIC (IRNSS) + Multi-GNSS (Simulated)",
                positioning_mode="DEMONSTRATION_SIMULATED",
                source_label="Demonstration Mode (Simulated)",
                observer_type=item.get("observer_type", "Ground Team"),
                notes=item.get("notes", "Simulated demonstration report"),
                satellites_used=item.get("sats_used"),
                hdop=item.get("hdop"),
                navic_satellites_in_view=int(item.get("navic_sats", 0)),
                nearest_corridor=item.get("corridor"),
            )
        )
    return incidents


def get_demo_chennai_nmea_sample() -> str:
    """Backward-compatible wrapper returning simulated NMEA sample."""
    return get_demo_nmea_for_coords(13.0125, 80.2465)


def get_demo_chennai_incidents() -> list[GNSSIncidentReport]:
    """Return clearly labeled demonstration field incidents in Chennai (Adyar & Cooum corridors)."""
    return [
        GNSSIncidentReport(
            report_id="DEMO-ADYAR-01",
            timestamp_utc="2026-12-01T04:45:10Z",
            latitude=13.0125,
            longitude=80.2465,
            accuracy_m=2.8,
            constellation="NavIC (IRNSS) + Multi-GNSS (Simulated)",
            positioning_mode="DEMONSTRATION_SIMULATED",
            source_label="Demonstration Mode (Simulated)",
            observer_type="Ground Team",
            notes="Simulated field report: Waterlogging near Kotturpuram / Adyar River bridge approach.",
            satellites_used=7,
            hdop=1.1,
            navic_satellites_in_view=5,
            nearest_corridor="Adyar River Corridor",
        ),
        GNSSIncidentReport(
            report_id="DEMO-COOUM-02",
            timestamp_utc="2026-12-01T04:50:22Z",
            latitude=13.0732,
            longitude=80.2608,
            accuracy_m=3.5,
            constellation="NavIC (IRNSS) + GPS (Simulated)",
            positioning_mode="DEMONSTRATION_SIMULATED",
            source_label="Demonstration Mode (Simulated)",
            observer_type="UAV",
            notes="Simulated UAV observation: Cooum River embankment overflow check near Chintadripet.",
            satellites_used=9,
            hdop=1.4,
            navic_satellites_in_view=4,
            nearest_corridor="Cooum River Corridor",
        ),
    ]
