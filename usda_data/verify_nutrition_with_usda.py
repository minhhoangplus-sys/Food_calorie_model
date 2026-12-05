import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.nal.usda.gov/fdc/v1/food/{fdc_id}?api_key={key}"


def fetch(fdc_id, key, retries=3):
    url = API.format(fdc_id=fdc_id, key=key)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print("  (bị giới hạn lượt gọi, chờ 60 giây...)")
                time.sleep(60)
                continue
            if e.code == 404:
                return None
            raise
        except urllib.error.URLError:
            time.sleep(3)
    return "ERROR"


def get_kcal(food):
    found = {}
    for fn in food.get("foodNutrients", []):
        nut = fn.get("nutrient", {})
        if nut.get("unitName", "").lower() == "kcal" and fn.get("amount") is not None:
            found[nut.get("id")] = fn["amount"]
    for nid in (1008, 2047, 2048):
        if nid in found:
            return found[nid]
    return None


def get_portions(food):
    out = []
    for p in food.get("foodPortions", []):
        g = p.get("gramWeight")
        if g is None:
            continue
        label = p.get("portionDescription") or p.get("modifier") or ""
        amt = p.get("amount")
        unit = (p.get("measureUnit") or {}).get("name", "")
        out.append((float(g), f"{amt if amt is not None else ''} {unit} {label}".strip()))
    return out


def norm(s):
    return " ".join(s.lower().replace('"', "").replace(",", " ").split())


def verify_row(row_type: str, label_prefix: str, name: str, r: dict, api_key: str, dry_run: bool) -> tuple[dict, bool]:
    fdc = str(r.get("fdc_id", "")).strip()
    if dry_run:
        print(f"{label_prefix} {name:16s} fdc_id={fdc} ... [dry-run] queued ({row_type})")
        return (
            dict(
                row_type=row_type,
                class_name=name,
                fdc_id=fdc,
                status="DRY_RUN",
                usda_description="",
                csv_description=r["usda_description"],
                usda_kcal="",
                csv_kcal=r["kcal_per_100g"],
                csv_standard_serving_g=r["standard_serving_g"],
                serving_matches="",
                usda_portions="",
                note="Dry run - no API call made",
            ),
            False,
        )

    print(f"{label_prefix} {name:16s} fdc_id={fdc} ... ", end="", flush=True)
    food = fetch(fdc, api_key)
    if food in (None, "ERROR"):
        print("KHÔNG LẤY ĐƯỢC" if food == "ERROR" else "KHÔNG TỒN TẠI (fdc_id sai?)")
        return (
            dict(
                row_type=row_type,
                class_name=name,
                fdc_id=fdc,
                status="NOT_FOUND",
                note="fdc_id không tồn tại hoặc không gọi được API",
            ),
            True,
        )

    usda_desc = food.get("description", "")
    usda_kcal = get_kcal(food)
    csv_kcal = float(r["kcal_per_100g"])
    csv_serv = float(r["standard_serving_g"])
    portions = get_portions(food)

    desc_ok = norm(usda_desc) == norm(r["usda_description"])
    kcal_ok = usda_kcal is not None and abs(usda_kcal - csv_kcal) <= 1.0
    serv_match = [lab for g, lab in portions if abs(g - csv_serv) <= 0.6]
    # chấp nhận bội số 0.5 / 2 / 3 của một khẩu phần (vd 3 lát bacon, 2 cái pancake)
    serv_multiple = [
        lab
        for g, lab in portions
        if any(abs(g * m - csv_serv) <= 0.6 for m in (0.5, 2, 3, 4))
    ]

    problems = []
    if not desc_ok:
        problems.append(f"MÔ TẢ KHÁC: USDA='{usda_desc}'")
    if not kcal_ok:
        problems.append(f"KCAL KHÁC: USDA={usda_kcal} vs CSV={csv_kcal}")
    if not serv_match and not serv_multiple:
        problems.append(f"KHẨU PHẦN {csv_serv} g KHÔNG có trong danh sách USDA")

    status = "OK" if not problems else "CHECK"
    print(status if not problems else "; ".join(problems))
    if status == "CHECK" and portions:
        print("      Khẩu phần USDA có: " + " | ".join(f"{g:g} g = {lab}" for g, lab in portions[:8]))

    time.sleep(1.0)  # nhẹ tay với API
    return (
        dict(
            row_type=row_type,
            class_name=name,
            fdc_id=fdc,
            status=status,
            usda_description=usda_desc,
            csv_description=r["usda_description"],
            usda_kcal=usda_kcal,
            csv_kcal=csv_kcal,
            csv_standard_serving_g=csv_serv,
            serving_matches=";".join(serv_match) or ";".join(serv_multiple),
            usda_portions=" | ".join(f"{g:g} g = {lab}" for g, lab in portions),
            note="; ".join(problems),
        ),
        status != "OK",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--variants-csv", default=None)
    ap.add_argument("--api-key", default="DEMO_KEY")
    ap.add_argument("--out", default="usda_verification_report.csv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    variants_path = (
        Path(args.variants_csv)
        if args.variants_csv
        else csv_path.parent / "nutrition_variants.csv"
    )
    variant_rows = []
    if variants_path.is_file():
        with variants_path.open(encoding="utf-8", newline="") as f:
            variant_rows = list(csv.DictReader(f))

    report = []
    n_bad = 0
    n_derived = 0
    n_checked = 0

    for r in rows:
        name = r["class_name"]
        is_group = str(r.get("is_group", "")).strip().lower() in ("true", "1", "yes")
        fdc = str(r.get("fdc_id", "")).strip()
        if is_group or not fdc:
            print(f"[{r['yolo_id']:>2}] {name:16s} ... derived (group row, skipped USDA lookup)")
            report.append(
                dict(
                    row_type="group",
                    class_name=name,
                    fdc_id="",
                    status="DERIVED",
                    usda_description="",
                    csv_description=r["usda_description"],
                    usda_kcal="",
                    csv_kcal=r["kcal_per_100g"],
                    csv_standard_serving_g=r["standard_serving_g"],
                    serving_matches="",
                    usda_portions="",
                    note="Group row derived from variants; see nutrition_variants.csv",
                )
            )
            n_derived += 1
            continue

        rep_row, is_bad = verify_row("class", f"[{r['yolo_id']:>2}]", name, r, args.api_key, args.dry_run)
        report.append(rep_row)
        n_checked += 1
        n_bad += int(is_bad)

    for vr in variant_rows:
        rep_row, is_bad = verify_row(
            "variant",
            f"[var:{vr['parent_class']}]",
            vr["variant_name"],
            vr,
            args.api_key,
            args.dry_run,
        )
        report.append(rep_row)
        n_checked += 1
        n_bad += int(is_bad)

    if args.dry_run:
        print(
            f"\n[dry-run] Planned: {len(rows)} main rows ({n_derived} derived/skipped, "
            f"{len(rows) - n_derived} direct classes) + {len(variant_rows)} variant rows "
            f"= {n_checked} USDA lookups. No report written."
        )
        return

    fields = [
        "row_type",
        "class_name",
        "fdc_id",
        "status",
        "usda_description",
        "csv_description",
        "usda_kcal",
        "csv_kcal",
        "csv_standard_serving_g",
        "serving_matches",
        "usda_portions",
        "note",
    ]
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in report:
            w.writerow({k: row.get(k, "") for k in fields})

    print(
        f"\nTổng: {len(report)} dòng ({n_derived} derived, {n_checked} USDA) | "
        f"OK: {n_checked - n_bad} | cần xem lại: {n_bad}"
    )
    print(f"Đã lưu: {args.out}")
    if n_bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
