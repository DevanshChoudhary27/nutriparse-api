import re
from typing import Any, Dict, List, Optional


def parse_serving_size_grams(serving_size: Optional[str]) -> Optional[float]:
    if not serving_size:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*(g|gm|gms|gram|grams|ml|milliliters?)", str(serving_size).lower())
    if match:
        return float(match.group(1))
    num_match = re.search(r"(\d+(?:\.\d+)?)", str(serving_size))
    return float(num_match.group(1)) if num_match else None


def normalize_nutrition(
    nutrition: Dict[str, Optional[float]],
    basis: str = "per_100g",
    serving_size_str: Optional[str] = None
) -> Dict[str, Any]:
    serving_g = parse_serving_size_grams(serving_size_str)
    factor_to_100 = 1.0
    factor_to_serving = (serving_g / 100.0) if serving_g else None

    if basis == "per_serving":
        if serving_g and serving_g > 0:
            factor_to_100 = 100.0 / serving_g
            factor_to_serving = 1.0
        else:
            factor_to_100 = 1.0
            factor_to_serving = 1.0

    raw = {k: float(v) for k, v in nutrition.items() if v is not None}

    # Resolve sodium (mg) <-> salt (g) equivalence (1g salt = 400mg sodium)
    if "sodium_mg" in raw and "salt_g" not in raw:
        raw["salt_g"] = round((raw["sodium_mg"] * 2.5) / 1000.0, 3)
    elif "salt_g" in raw and "sodium_mg" not in raw:
        raw["sodium_mg"] = round(raw["salt_g"] * 400.0, 1)

    per_100g = {k: round(v * factor_to_100, 2) for k, v in raw.items()}
    per_serving = (
        {k: round(v * factor_to_serving, 2) for k, v in per_100g.items()}
        if factor_to_serving is not None
        else {}
    )

    return {
        "serving_size_parsed_g_or_ml": serving_g,
        "input_basis": basis,
        "per_100g_or_ml": per_100g,
        "per_serving": per_serving,
    }


def evaluate_profile_rules(
    normalized_nutrition: Dict[str, Any],
    parsed_ingredients: List[Dict[str, Any]],
    raw_ingredients_text: str = "",
    profile: Optional[Dict[str, Any]] = None,
    is_beverage: bool = False
) -> Dict[str, Any]:
    profile = profile or {}
    per_100 = normalized_nutrition.get("per_100g_or_ml", {})
    per_serve = normalized_nutrition.get("per_serving", {})
    ref = per_serve if per_serve else per_100
    ref_label = "per serving" if per_serve else "per 100g/ml"

    alerts: List[Dict[str, str]] = []
    daily_limit_pct: Dict[str, float] = {}

    # WHO & ICMR Daily Reference Benchmarks (Adult)
    # Free/Added Sugars: WHO conditional <25g/day, max <50g/day
    # Sodium: WHO <2000mg/day (Salt <5g/day)
    # Saturated Fat: WHO <22g/day (10% of 2000 kcal)
    sugars = ref.get("added_sugars_g") if ref.get("added_sugars_g") is not None else ref.get("total_sugars_g")
    sodium_mg = ref.get("sodium_mg")
    sat_fat = ref.get("saturated_fat_g")
    trans_fat = ref.get("trans_fat_g")
    fiber = ref.get("dietary_fiber_g")
    protein = ref.get("protein_g")

    if sugars is not None:
        daily_limit_pct["sugar_pct_of_25g_who_ideal"] = round((sugars / 25.0) * 100, 1)
    if sodium_mg is not None:
        daily_limit_pct["sodium_pct_of_2000mg_who_limit"] = round((sodium_mg / 2000.0) * 100, 1)
    if sat_fat is not None:
        daily_limit_pct["saturated_fat_pct_of_22g_limit"] = round((sat_fat / 22.0) * 100, 1)

    # Traffic-light thresholds per 100g (or half for beverages)
    div = 2.0 if is_beverage else 1.0
    sugars_100 = per_100.get("added_sugars_g") if per_100.get("added_sugars_g") is not None else per_100.get("total_sugars_g")
    sodium_100 = per_100.get("sodium_mg")
    sat_fat_100 = per_100.get("saturated_fat_g")

    nutrient_levels = {}
    if sugars_100 is not None:
        nutrient_levels["sugars"] = "HIGH" if sugars_100 > (22.5 / div) else ("MODERATE" if sugars_100 > (5.0 / div) else "LOW")
    if sodium_100 is not None:
        nutrient_levels["sodium"] = "HIGH" if sodium_100 > (600.0 / div) else ("MODERATE" if sodium_100 > (120.0 / div) else "LOW")
    if sat_fat_100 is not None:
        nutrient_levels["saturated_fat"] = "HIGH" if sat_fat_100 > (5.0 / div) else ("MODERATE" if sat_fat_100 > (1.5 / div) else "LOW")

    # 1. Diabetes / Blood Sugar Watch Rules
    diabetes_mode = bool(profile.get("diabetes_watch", False))
    if sugars is not None and (nutrient_levels.get("sugars") == "HIGH" or (diabetes_mode and sugars >= 5.0)):
        alerts.append({
            "severity": "HIGH" if diabetes_mode else "MODERATE",
            "category": "Sugar & Glycemic Load",
            "title": f"High Sugar Content ({sugars}g {ref_label})",
            "detail": f"Supplies {daily_limit_pct.get('sugar_pct_of_25g_who_ideal', 0)}% of the WHO 25g ideal daily free-sugar limit."
        })

    high_gi_ids = {"maltodextrin", "invert_sugar_syrup", "dextrose", "refined_wheat_flour"}
    found_high_gi = [item["canonical_name"] for item in parsed_ingredients if item.get("id") in high_gi_ids]
    if found_high_gi and (diabetes_mode or len(found_high_gi) >= 2):
        alerts.append({
            "severity": "HIGH" if diabetes_mode else "INFO",
            "category": "Glycemic Ingredients",
            "title": "Rapid Blood-Glucose Ingredients Detected",
            "detail": f"Contains {', '.join(found_high_gi)}, which can cause faster blood sugar spikes."
        })

    # 2. Hypertension / Blood Pressure (Sodium) Rules
    bp_mode = bool(profile.get("hypertension_watch", False))
    if sodium_mg is not None and (nutrient_levels.get("sodium") == "HIGH" or (bp_mode and sodium_mg >= 300.0)):
        alerts.append({
            "severity": "HIGH" if bp_mode else "MODERATE",
            "category": "Sodium & Blood Pressure",
            "title": f"High Sodium ({sodium_mg}mg {ref_label})",
            "detail": f"Accounts for {daily_limit_pct.get('sodium_pct_of_2000mg_who_limit', 0)}% of the WHO 2000mg daily sodium ceiling."
        })

    # 3. Heart Health / Saturated & Trans Fat Rules
    heart_mode = bool(profile.get("heart_health_watch", False))
    if trans_fat is not None and trans_fat > 0.2:
        alerts.append({
            "severity": "HIGH",
            "category": "Trans Fat",
            "title": f"Trans Fat Present ({trans_fat}g {ref_label})",
            "detail": "Industrial trans fats raise LDL and lower HDL cholesterol; WHO advises avoiding them."
        })
    if sat_fat is not None and (nutrient_levels.get("saturated_fat") == "HIGH" or (heart_mode and sat_fat >= 3.0)):
        alerts.append({
            "severity": "HIGH" if heart_mode else "MODERATE",
            "category": "Saturated Fat",
            "title": f"High Saturated Fat ({sat_fat}g {ref_label})",
            "detail": f"Provides {daily_limit_pct.get('saturated_fat_pct_of_22g_limit', 0)}% of the 22g daily saturated fat limit."
        })

    # 4. Child Profile Rules (Synthetic Azo Dyes, Caffeine, Sweeteners, MSG)
    if profile.get("child_profile", False):
        child_flag_ids = {
            "tartrazine", "sunset_yellow", "carmoisine", "ponceau_4r", "allura_red",
            "monosodium_glutamate", "disodium_guanylate", "disodium_inosinate", "disodium_ribonucleotides",
            "aspartame", "acesulfame_potassium", "sucralose"
        }
        flagged_for_kids = [item["canonical_name"] for item in parsed_ingredients if item.get("id") in child_flag_ids]
        if flagged_for_kids:
            alerts.append({
                "severity": "HIGH",
                "category": "Child Sensitivity",
                "title": "Additives Not Recommended for Children",
                "detail": f"Contains {', '.join(flagged_for_kids)}, flagged under FSSAI/pediatric sensitivity guidelines."
            })

    # 5. Allergen & Intolerance Screening
    user_allergens = [a.strip().lower() for a in profile.get("allergens", []) if a.strip()]
    combined_text = (raw_ingredients_text + " " + " ".join(
        item.get("canonical_name", "") + " " + item.get("safety_note", "") for item in parsed_ingredients
    )).lower()

    allergen_keywords = {
        "milk": ["milk", "whey", "casein", "lactose", "butter", "cheese", "cream", "ghee", "curd", "paneer"],
        "soy": ["soy", "soya", "lecithin", "ins 322", "e322"],
        "gluten": ["wheat", "maida", "gluten", "barley", "rye", "oats", "semolina", "suji"],
        "nuts": ["almond", "cashew", "walnut", "pistachio", "hazelnut", "peanut", "groundnut", "tree nut"],
        "sulphites": ["sulphite", "sulfite", "metabisulphite", "223", "224", "150d"],
    }

    for allergen in user_allergens:
        keywords = allergen_keywords.get(allergen, [allergen])
        matched_kw = [kw for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", combined_text)]
        if matched_kw:
            alerts.append({
                "severity": "CRITICAL",
                "category": "Allergen Match",
                "title": f"Allergen Alert: {allergen.upper()}",
                "detail": f"Matched ingredient term(s): {', '.join(sorted(set(matched_kw)))}."
            })

    # 6. Positive Highlights
    positives = []
    if fiber is not None and fiber >= 3.0:
        positives.append(f"Good source of dietary fiber ({fiber}g {ref_label})")
    if protein is not None and protein >= 8.0:
        positives.append(f"Good protein contribution ({protein}g {ref_label})")
    if nutrient_levels.get("sugars") == "LOW":
        positives.append("Low in sugars per 100g/ml")
    if nutrient_levels.get("sodium") == "LOW":
        positives.append("Low in sodium per 100g/ml")

    # Overall Risk Verdict
    severities = {a["severity"] for a in alerts}
    if "CRITICAL" in severities:
        overall_verdict = "AVOID_ALLERGEN_MATCH"
    elif "HIGH" in severities:
        overall_verdict = "HIGH_CAUTION_FOR_PROFILE"
    elif "MODERATE" in severities:
        overall_verdict = "MODERATE_CONSUME_OCCASIONALLY"
    else:
        overall_verdict = "GENERALLY_ALIGNED_WITH_PROFILE"

    return {
        "overall_verdict": overall_verdict,
        "nutrient_traffic_lights_per_100g": nutrient_levels,
        "daily_limit_percentages": daily_limit_pct,
        "alerts": alerts,
        "positive_highlights": positives,
    }
