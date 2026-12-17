#!/usr/bin/env python3
"""
Prepare the BWDF dataset for DMA 3.

Inputs:
  - InflowData.xlsx
  - WeatherData.xlsx

Output:
  - bwdf_dma3_preprocessed.csv

The script:
  1. Reads the two BWDF XLSX files using only Python's standard library.
  2. Selects DMA 3 water demand (L/s).
  3. Resolves CET/CEST timestamps and converts them to UTC.
  4. Merges demand and weather on the corrected UTC timestamp.
  5. Imputes missing demand, humidity, and wind values by time interpolation.
  6. Preserves flags showing which values were originally missing.
  7. Adds calendar and cyclic time features derived from the local timestamp.
  8. Performs basic sanity checks and writes a clean CSV.

Important modeling note:
  - No scaling/normalization is done here. Fit scalers on the training split only.
  - EVT thresholds must also be estimated on the training split only.
  - Rows where demand was originally missing should not be used as ground-truth
    targets during final evaluation; the flag is preserved for this purpose.
"""

from __future__ import annotations

import csv
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INLET_FILE = Path("data/raw/InflowData.xlsx")
WEATHER_FILE = Path("data/raw/WeatherData.xlsx")
OUTPUT_FILE = Path("data/processed/bwdf_dma3_preprocessed.csv")

# The BWDF timestamps are labeled CET-CEST and are local Italian time.
LOCAL_TZ_NAME = "Europe/Rome"

# Column positions in the official BWDF files.
DMA3_COL = 3  # zero-based: timestamp=0, DMA1=1, DMA2=2, DMA3=3


# ---------------------------------------------------------------------------
# Minimal XLSX reader (standard library only)
# ---------------------------------------------------------------------------
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS = {"m": MAIN_NS}


def excel_col_to_index(col_letters: str) -> int:
    """Convert Excel column letters (A, B, ..., AA) to a zero-based index."""
    n = 0
    for ch in col_letters.upper():
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def read_first_sheet_rows(path: Path) -> list[list[str]]:
    """Read the first worksheet from a simple XLSX workbook."""
    with zipfile.ZipFile(path, "r") as z:
        names = set(z.namelist())

        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                parts = [t.text or "" for t in si.iter(f"{{{MAIN_NS}}}t")]
                shared_strings.append("".join(parts))

        # The BWDF files have a single worksheet. Read sheet1 directly.
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        all_rows: list[list[str]] = []

        for row in root.findall(".//m:sheetData/m:row", NS):
            cells: dict[int, str] = {}

            for cell in row.findall("m:c", NS):
                ref = cell.attrib.get("r", "")
                match = re.match(r"([A-Z]+)", ref)
                if not match:
                    continue

                col_index = excel_col_to_index(match.group(1))
                cell_type = cell.attrib.get("t")
                value_node = cell.find("m:v", NS)
                raw = "" if value_node is None else (value_node.text or "")

                if cell_type == "s" and raw != "":
                    raw = shared_strings[int(raw)]

                cells[col_index] = raw

            if cells:
                max_index = max(cells)
                values = [""] * (max_index + 1)
                for index, value in cells.items():
                    values[index] = value
                all_rows.append(values)

        return all_rows


# ---------------------------------------------------------------------------
# Parsing / time-zone handling
# ---------------------------------------------------------------------------

def parse_local_timestamp(text: str) -> datetime:
    return datetime.strptime(text.strip(), "%d/%m/%Y %H:%M")


def attach_rome_timezone(naive_dt: datetime, occurrence_index: int) -> datetime:
    """
    Attach Europe/Rome timezone to a local timestamp.

    On the autumn DST rollback, 02:00 occurs twice. The first occurrence is
    treated as the DST occurrence (fold=0), and the second as standard time
    (fold=1). On the spring-forward transition, the nonexistent 02:00 local
    time is absent from the source data, so no special action is required.
    """
    # Only the second occurrence of an ambiguous local timestamp gets fold=1.
    return naive_dt.replace(tzinfo=LOCAL_TZ, fold=occurrence_index)


def localize_in_order(rows: list[tuple[datetime, float | None]]) -> list[tuple[datetime, float | None, datetime]]:
    """Convert ordered naive local timestamps to timezone-aware UTC timestamps."""
    counts: Counter[datetime] = Counter()
    result = []

    for local_dt, value in rows:
        occurrence = counts[local_dt]
        counts[local_dt] += 1

        # fold must be 0 or 1; the BWDF data only duplicate an ambiguous hour once.
        fold = min(occurrence, 1)
        aware_local = attach_rome_timezone(local_dt, fold)
        aware_utc = aware_local.astimezone(timezone.utc)
        result.append((local_dt, value, aware_utc))

    return result


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

def parse_number(text: str) -> float | None:
    if text is None:
        return None
    s = text.strip()
    if s == "" or s.lower() in {"nan", "na", "null", "n/a"}:
        return None
    return float(s)


def causal_forward_fill(values: list[float | None], limit: int = 48) -> list[float | None]:
    """
    Fill missing numeric values using strictly past information (forward fill).
    Limit the number of consecutive filled values to avoid filling huge gaps blindly.
    """
    result = list(values)
    last_valid = None
    fill_count = 0
    
    for i in range(len(result)):
        v = result[i]
        if v is not None and math.isfinite(v):
            last_valid = float(v)
            fill_count = 0
            result[i] = last_valid
        else:
            if last_valid is not None and fill_count < limit:
                result[i] = last_valid
                fill_count += 1
            else:
                result[i] = None
    return result


def add_gap_flag(original: list[float | None]) -> list[int]:
    return [1 if v is None or not math.isfinite(v) else 0 for v in original]


# ---------------------------------------------------------------------------
# Main preprocessing
# ---------------------------------------------------------------------------

def main() -> None:
    global LOCAL_TZ

    if not INLET_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INLET_FILE.resolve()}")
    if not WEATHER_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {WEATHER_FILE.resolve()}")

    try:
        LOCAL_TZ = ZoneInfo(LOCAL_TZ_NAME)
    except ZoneInfoNotFoundError as exc:
        raise RuntimeError(
            "Python could not find the IANA timezone database. "
            "On Windows, install it once with: pip install tzdata"
        ) from exc

    inflow_rows = read_first_sheet_rows(INLET_FILE)
    weather_rows = read_first_sheet_rows(WEATHER_FILE)

    if not inflow_rows or not weather_rows:
        raise ValueError("One of the XLSX files is empty.")

    # Validate headers against the files you are using.
    inflow_header = inflow_rows[0]
    weather_header = weather_rows[0]

    expected_inflow = "DMA 3 (L/s)"
    expected_weather = [
        "Rainfall depth (mm)",
        "Air temperature (°C)",
        "Air humidity (%)",
        "Windspeed (km/h)",
    ]

    if len(inflow_header) <= DMA3_COL or inflow_header[DMA3_COL] != expected_inflow:
        raise ValueError(
            f"Unexpected inflow header. Expected column '{expected_inflow}', "
            f"got: {inflow_header}"
        )

    if weather_header[1:5] != expected_weather:
        raise ValueError(
            "Unexpected weather header. Expected: " + str(expected_weather) +
            f"; got: {weather_header[1:5]}"
        )

    # Parse DMA 3.
    demand_local: list[tuple[datetime, float | None]] = []
    for row in inflow_rows[1:]:
        if len(row) <= DMA3_COL:
            continue
        local_dt = parse_local_timestamp(row[0])
        demand_local.append((local_dt, parse_number(row[DMA3_COL])))

    # Parse weather.
    weather_local: list[tuple[datetime, dict[str, float | None]]] = []
    for row in weather_rows[1:]:
        if len(row) < 5:
            continue
        local_dt = parse_local_timestamp(row[0])
        weather_local.append(
            (
                local_dt,
                {
                    "rainfall_mm": parse_number(row[1]),
                    "temperature_c": parse_number(row[2]),
                    "humidity_pct": parse_number(row[3]),
                    "wind_speed_kmh": parse_number(row[4]),
                },
            )
        )

    # Resolve DST duplicates in both files in the same chronological order.
    demand_zoned = localize_in_order(demand_local)

    weather_raw_pairs = [(local_dt, None) for local_dt, _ in weather_local]
    weather_zoned = localize_in_order(weather_raw_pairs)

    # Merge weather into a dictionary keyed by the corrected UTC timestamp.
    weather_by_utc: dict[datetime, dict[str, float | None]] = {}
    for (_, _, utc_dt), (_, weather_values) in zip(weather_zoned, weather_local):
        weather_by_utc[utc_dt] = weather_values

    records = []
    for local_dt, demand_value, utc_dt in demand_zoned:
        weather_values = weather_by_utc.get(utc_dt)
        if weather_values is None:
            raise ValueError(f"No matching weather row for {utc_dt.isoformat()}")

        records.append(
            {
                "timestamp_utc": utc_dt,
                "timestamp_local": local_dt,
                "demand_lps_raw": demand_value,
                "rainfall_mm_raw": weather_values["rainfall_mm"],
                "temperature_c_raw": weather_values["temperature_c"],
                "humidity_pct_raw": weather_values["humidity_pct"],
                "wind_speed_kmh_raw": weather_values["wind_speed_kmh"],
            }
        )

    # Sort by true chronological order after timezone conversion.
    records.sort(key=lambda r: r["timestamp_utc"])

    # Basic timestamp checks.
    utc_timestamps = [r["timestamp_utc"] for r in records]
    if len(set(utc_timestamps)) != len(utc_timestamps):
        raise ValueError("Duplicate UTC timestamps remain after DST handling.")

    # The hourly BWDF series should have a continuous 1-hour UTC grid after DST handling.
    for prev, curr in zip(utc_timestamps, utc_timestamps[1:]):
        delta_hours = (curr - prev).total_seconds() / 3600.0
        if abs(delta_hours - 1.0) > 1e-9:
            raise ValueError(
                f"Non-hourly or missing timestamp interval: {prev} -> {curr} "
                f"({delta_hours} h)"
            )

    # Flags before imputation.
    demand_missing = [r["demand_lps_raw"] is None for r in records]
    humidity_missing = [r["humidity_pct_raw"] is None for r in records]
    wind_missing = [r["wind_speed_kmh_raw"] is None for r in records]
    rainfall_missing = [r["rainfall_mm_raw"] is None for r in records]
    temperature_missing = [r["temperature_c_raw"] is None for r in records]

    # Extract columns for imputation.
    demand_values = [r["demand_lps_raw"] for r in records]
    rainfall_values = [r["rainfall_mm_raw"] for r in records]
    temperature_values = [r["temperature_c_raw"] for r in records]
    humidity_values = [r["humidity_pct_raw"] for r in records]
    wind_values = [r["wind_speed_kmh_raw"] for r in records]

    import yaml
    with open('configs/experiment.yaml', 'r') as f:
        config = yaml.safe_load(f)
    train_start = datetime.fromisoformat(config['data']['train_start']).replace(tzinfo=timezone.utc)
    train_end = datetime.fromisoformat(config['data']['train_end']).replace(tzinfo=timezone.utc)

    demand_filled = causal_forward_fill(demand_values, limit=24)
    rainfall_filled = causal_forward_fill(rainfall_values, limit=48)
    temperature_filled = causal_forward_fill(temperature_values, limit=48)
    humidity_filled = causal_forward_fill(humidity_values, limit=48)
    wind_filled = causal_forward_fill(wind_values, limit=48)

    # Calculate fallback statistics strictly from training data
    def get_train_median(filled_list):
        train_vals = [
            v for r, v in zip(records, filled_list)
            if v is not None and train_start <= r["timestamp_utc"] < train_end
        ]
        return median(train_vals) if train_vals else 0.0

    fallback_demand = get_train_median(demand_filled)
    fallback_rainfall = get_train_median(rainfall_filled)
    fallback_temperature = get_train_median(temperature_filled)
    fallback_humidity = get_train_median(humidity_filled)
    fallback_wind = get_train_median(wind_filled)

    demand_filled = [v if v is not None else fallback_demand for v in demand_filled]
    rainfall_filled = [v if v is not None else fallback_rainfall for v in rainfall_filled]
    temperature_filled = [v if v is not None else fallback_temperature for v in temperature_filled]
    humidity_filled = [v if v is not None else fallback_humidity for v in humidity_filled]
    wind_filled = [v if v is not None else fallback_wind for v in wind_filled]

    # Conservative physical bounds after imputation
    humidity_filled = [min(100.0, max(0.0, v)) for v in humidity_filled]
    rainfall_filled = [max(0.0, v) for v in rainfall_filled]
    wind_filled = [max(0.0, v) for v in wind_filled]
    demand_filled = [max(0.0, v) for v in demand_filled]

    # Create final modeling records.
    output_rows = []
    for i, r in enumerate(records):
        local_dt = r["timestamp_local"]
        aware_local = local_dt.replace(
            tzinfo=LOCAL_TZ,
            fold=r["timestamp_utc"].astimezone(LOCAL_TZ).fold,
        )

        # Calendar features must be based on local civil time, not UTC.
        hour = local_dt.hour
        dow = local_dt.weekday()  # Monday=0 ... Sunday=6
        doy = local_dt.timetuple().tm_yday
        month = local_dt.month
        day_of_month = local_dt.day
        is_weekend = int(dow >= 5)
        is_dst = int(bool(aware_local.dst()))

        # Cyclic encodings.
        hour_angle = 2.0 * math.pi * hour / 24.0
        dow_angle = 2.0 * math.pi * dow / 7.0
        doy_angle = 2.0 * math.pi * (doy - 1) / 365.25

        output_rows.append(
            {
                "timestamp_utc": r["timestamp_utc"].isoformat().replace("+00:00", "Z"),
                "timestamp_local": aware_local.isoformat(),
                "demand_lps": f"{demand_filled[i]:.6f}",
                "rainfall_mm": f"{rainfall_filled[i]:.6f}",
                "temperature_c": f"{temperature_filled[i]:.6f}",
                "humidity_pct": f"{humidity_filled[i]:.6f}",
                "wind_speed_kmh": f"{wind_filled[i]:.6f}",
                "hour": hour,
                "day_of_week": dow,
                "day_of_month": day_of_month,
                "month": month,
                "day_of_year": doy,
                "is_weekend": is_weekend,
                "is_dst": is_dst,
                "hour_sin": f"{math.sin(hour_angle):.6f}",
                "hour_cos": f"{math.cos(hour_angle):.6f}",
                "dow_sin": f"{math.sin(dow_angle):.6f}",
                "dow_cos": f"{math.cos(dow_angle):.6f}",
                "doy_sin": f"{math.sin(doy_angle):.6f}",
                "doy_cos": f"{math.cos(doy_angle):.6f}",
                "demand_was_missing": int(demand_missing[i]),
                "humidity_was_missing": int(humidity_missing[i]),
                "wind_was_missing": int(wind_missing[i]),
                "rainfall_was_missing": int(rainfall_missing[i]),
                "temperature_was_missing": int(temperature_missing[i]),
            }
        )

    # Output.
    fieldnames = list(output_rows[0].keys())
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    # Report.
    print("=" * 72)
    print("BWDF DMA 3 preprocessing complete")
    print("=" * 72)
    print(f"Rows:                    {len(output_rows):,}")
    print(f"Time range (local):      {output_rows[0]['timestamp_local']} -> {output_rows[-1]['timestamp_local']}")
    print(f"Time range (UTC):        {output_rows[0]['timestamp_utc']} -> {output_rows[-1]['timestamp_utc']}")
    print(f"DMA 3 missing demand:    {sum(demand_missing):,} ({100 * sum(demand_missing) / len(demand_missing):.3f}%)")
    print(f"Missing humidity:        {sum(humidity_missing):,} ({100 * sum(humidity_missing) / len(humidity_missing):.3f}%)")
    print(f"Missing wind:            {sum(wind_missing):,} ({100 * sum(wind_missing) / len(wind_missing):.3f}%)")
    print(f"Missing rainfall:        {sum(rainfall_missing):,}")
    print(f"Missing temperature:     {sum(temperature_missing):,}")
    print(f"Output:                  {OUTPUT_FILE.resolve()}")
    print()
    print("Important: demand_was_missing marks target values reconstructed during cleaning.")
    print("Exclude those rows from final ground-truth test metrics.")
    print("Fit scalers and EVT thresholds on the training split only.")


if __name__ == "__main__":
    main()
