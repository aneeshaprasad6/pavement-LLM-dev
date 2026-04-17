"""
generate_descriptions_v2.py

Run this INSTEAD of generate_descriptions.py when you want to use the new
structured prompt.  It saves to descriptions_v2.json so the original
descriptions.json is never touched.

Usage:
    python generate_descriptions_v2.py
"""

import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
import os

from config import CONFIG

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Output file — separate from the original descriptions.json
OUTPUT_FILE = "./descriptions_v2.json"

# ---------------------------------------------------------------------------
# THE NEW STRUCTURED PROMPT
# ---------------------------------------------------------------------------
# Why each question is here:
#   Q1  crack orientation  ->  separates longitudinal vs transverse vs massive
#   Q2  crack density      ->  identifies massive_crack (alligator = widespread)
#   Q3  prior repair       ->  identifies mending class
#   Q4  surface material   ->  identifies loose class (crumbling aggregate)
#   Q5  cement joints      ->  identifies cementation_fissures
#   Q6  location           ->  adds spatial context the original prompt lacked
#   Q7  severity           ->  calibrates how bad the damage is

PROMPT_V2 = """\
You are an expert civil engineer performing a forensic inspection of road pavement.
Analyze the image carefully and answer EVERY question below with a SHORT, specific answer.
Do NOT guess - if something is not visible, write "not visible".

1. CRACK ORIENTATION: Are cracks primarily longitudinal (running along the road), \
transverse (across the road), branching/network pattern, or absent?
2. CRACK DENSITY: Is cracking isolated (one or two cracks), moderate (several), \
or widespread/alligator pattern (covers large area)?
3. PRIOR REPAIR: Is there evidence of patching, sealing, or prior repair work \
(darker fill material, irregular patches)? Yes / No / Partial
4. SURFACE MATERIAL: Is the surface loose, crumbling, or showing aggregate loss? \
Or is the bound surface intact?
5. CEMENT / JOINT FISSURES: Are there block-pattern cracks or straight-line fissures \
that follow cement joint lines? Yes / No
6. DAMAGE LOCATION: Where on the road surface is the primary damage? \
(e.g. centre lane, wheel path left/right, edge, full width)
7. SEVERITY: Rate overall damage severity as Low / Medium / High and justify in one sentence.

Respond ONLY in this exact format (fill in after each colon):
1. Crack orientation:
2. Crack density:
3. Prior repair:
4. Surface material:
5. Cement/joint fissures:
6. Damage location:
7. Severity:
"""

# ---------------------------------------------------------------------------
# Coverage analysis
# ---------------------------------------------------------------------------
# After generating descriptions, we automatically check each one for
# incomplete or hedged answers.  This tells you which images the LLM
# failed to describe properly.

HEDGE_PATTERNS = [
    r"\bnot visible\b",
    r"\bnot applicable\b",
    r"\bcannot (be )?determined\b",
    r"\bunclear\b",
    r"\bdifficult to (say|tell|determine)\b",
    r"\bn/a\b",
    r"\bno information\b",
]

REQUIRED_FIELDS = [
    "crack orientation",
    "crack density",
    "prior repair",
    "surface material",
    "cement/joint fissures",
    "damage location",
    "severity",
]


def analyse_coverage(description: str) -> dict:
    """
    Check one description for missing or hedged answers.
    Returns a dict with:
        complete        : True if all fields answered properly
        missing_fields  : fields not found in the response at all
        hedged_fields   : fields answered with vague/absent language
        issues          : plain-English list of problems found
    """
    desc_lower = description.lower()
    missing = []
    hedged = []
    issues = []

    for field in REQUIRED_FIELDS:
        field_key = field.split("/")[0].strip()
        found = False

        for line in desc_lower.splitlines():
            if field_key in line and ":" in line:
                found = True
                answer = line.split(":", 1)[-1].strip()
                for pattern in HEDGE_PATTERNS:
                    if re.search(pattern, answer):
                        hedged.append(field)
                        issues.append(
                            f"HEDGED '{field}' -> '{answer[:60]}'"
                        )
                break

        if not found:
            missing.append(field)
            issues.append(f"MISSING field '{field}' not answered")

    if len(description.strip()) < 50:
        issues.append("SUSPICIOUS: response is very short, possible API error")

    return {
        "complete": len(missing) == 0 and len(hedged) == 0,
        "missing_fields": missing,
        "hedged_fields": hedged,
        "issues": issues,
    }


def print_coverage_report(cache: dict, images: list):
    """Print a summary of how complete the descriptions are."""
    total = len(images)
    analysed = 0
    complete_count = 0
    incomplete_list = []

    for img_path in images:
        key = str(img_path)
        if key not in cache:
            continue
        analysed += 1
        report = analyse_coverage(cache[key])
        if report["complete"]:
            complete_count += 1
        elif report["issues"]:
            incomplete_list.append({
                "image": img_path.name,
                "class": img_path.parent.name,
                "issues": report["issues"],
            })

    print(f"\n{'=' * 65}")
    print(f"  COVERAGE REPORT")
    print(f"{'=' * 65}")
    print(f"  Total images       : {total}")
    print(f"  Descriptions made  : {analysed}")
    print(f"  Fully complete     : {complete_count} / {analysed}")
    print(f"  Incomplete/hedged  : {len(incomplete_list)}")
    print(f"{'=' * 65}")

    if incomplete_list:
        print("\n  Images where the LLM missed or hedged crack features:\n")
        for item in incomplete_list[:30]:
            print(f"  !! {item['class']}/{item['image']}")
            for issue in item["issues"]:
                print(f"       - {issue}")
        if len(incomplete_list) > 30:
            print(f"\n  ...and {len(incomplete_list) - 30} more (see coverage_report.json)")
    else:
        print("\n  All descriptions are complete.")

    # Save the full report to a JSON file you can open later
    report_path = Path("./coverage_report.json")
    with open(report_path, "w") as f:
        json.dump({
            "total_images": total,
            "analysed": analysed,
            "complete": complete_count,
            "incomplete_count": len(incomplete_list),
            "incomplete_images": incomplete_list,
        }, f, indent=2)
    print(f"\n  Full report saved to: {report_path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def collect_images(data_dir: Path) -> list:
    images = []
    for split in ("train", "val", "test"):
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir() or class_dir.name.lower() == "normal":
                continue
            for img in sorted(class_dir.rglob("*")):
                if img.is_file() and img.suffix.lower() in VALID_SUFFIXES:
                    images.append(img)
    return images


def load_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        with open(cache_path, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, cache_path: Path):
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)


def describe_image(client, image_path: Path) -> str:
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    mime_map = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".bmp": "image/bmp",
        ".tif": "image/tiff", ".tiff": "image/tiff",
        ".webp": "image/webp",
    }
    mime = mime_map.get(image_path.suffix.lower(), "image/jpeg")

    response = client.models.generate_content(
        model=CONFIG["gemini_model"],
        contents=[
            PROMPT_V2,
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
        ],
    )
    return response.text.strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. "
            "Make sure you have a .env file with GEMINI_API_KEY=your_key"
        )

    client = genai.Client(api_key=api_key)
    data_dir = Path(CONFIG["subset_data_dir"])
    cache_path = Path(OUTPUT_FILE)
    delay = 60.0 / CONFIG["gemini_rpm_limit"]

    images = collect_images(data_dir)
    cache = load_cache(cache_path)

    print(f"Output file : {OUTPUT_FILE}")
    print(f"Found       : {len(images)} images")
    print(f"Already done: {len(cache)} descriptions")

    pending = [img for img in images if str(img) not in cache]
    print(f"To generate : {len(pending)} descriptions\n")

    for i, img_path in enumerate(pending):
        key = str(img_path)
        try:
            desc = describe_image(client, img_path)
            cache[key] = desc

            # Show a quick pass/fail indicator as it runs
            cov = analyse_coverage(desc)
            status = "OK" if cov["complete"] else "INCOMPLETE: " + cov["issues"][0]
            print(f"  [{i+1}/{len(pending)}] {img_path.parent.name}/{img_path.name}")
            print(f"           {status}")

        except Exception as e:
            print(f"  [{i+1}/{len(pending)}] FAILED {img_path.name}: {e}")
            cache[key] = (
                f"Road pavement image showing "
                f"{img_path.parent.name.replace('_', ' ')} damage."
            )

        # Save every 10 images so you don't lose progress
        if (i + 1) % 10 == 0:
            save_cache(cache, cache_path)

        time.sleep(delay)

    save_cache(cache, cache_path)
    print(f"\nDone. {len(cache)} descriptions saved to {OUTPUT_FILE}")

    # Run coverage analysis on everything
    print_coverage_report(cache, images)


if __name__ == "__main__":
    main()
