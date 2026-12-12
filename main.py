from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Literal, Optional
from groq import Groq
import pandas as pd
import requests
import json
import re
import os
import threading

from rule_engine import normalize_nutrition, evaluate_profile_rules

load_dotenv()

app = FastAPI(title="Ingredient Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
_groq_client: Optional[Groq] = None
_db_lock = threading.Lock()
_http_session = requests.Session()
_http_session.headers.update({"User-Agent": "NutriParse-India/1.0"})


def get_groq_client() -> Groq:
    global _groq_client
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY not found in environment variables",
        )
    if _groq_client is None:
        _groq_client = Groq(api_key=api_key)
    return _groq_client


# 1. Load local Indian FMCG CSV into memory
df = pd.read_csv("indian_fmcg_products.csv", dtype={"code": str}).fillna("")
df["code"] = df["code"].str.strip()

# 2. Load external ingredient knowledge base + optional writable AI cache
INGREDIENTS_FILE = "ingredients.json"
CACHE_FILE = os.environ.get("AI_INGREDIENT_CACHE_FILE", "/tmp/ai_ingredients_cache.json")

with open(INGREDIENTS_FILE, "r", encoding="utf-8") as f:
    INGREDIENT_DB: List[dict] = json.load(f)


def _load_writable_cache_into_db() -> None:
    try:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list):
                existing_ids = {item.get("id") for item in INGREDIENT_DB}
                for entry in cached:
                    if isinstance(entry, dict) and entry.get("id") not in existing_ids:
                        INGREDIENT_DB.append(entry)
                        existing_ids.add(entry.get("id"))
    except Exception as exc:
        print(f"[AI Cache Load Warning] {exc}")


_load_writable_cache_into_db()


def _save_to_writable_cache(entry: dict) -> None:
    try:
        cache_dir = os.path.dirname(CACHE_FILE)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        existing: List[dict] = []
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    existing = loaded
        if not any(item.get("id") == entry.get("id") for item in existing):
            existing.append(entry)
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        # Read-only or ephemeral filesystem: keep in-memory cache
        print(f"[AI Cache Write Skipped] {exc}")


# 3. Shared Data Contracts
class IngredientSchema(BaseModel):
    id: str
    canonical_name: str
    aliases: List[str]
    additive_code: str
    category: str
    common_name: str
    function: str
    safety_note: str
    conditions_or_limits: str
    source_title: str
    source_url: str
    last_verified: str
    evidence_status: str


class LLMIngredientPayload(BaseModel):
    is_valid_ingredient: bool
    not_found_message: str
    id: str
    canonical_name: str
    aliases: List[str]
    additive_code: str
    category: str
    common_name: str
    function: str
    safety_note: str
    conditions_or_limits: str
    source_title: str
    source_url: str
    last_verified: str
    evidence_status: Literal["ai_generated"]


class ProductResponse(BaseModel):
    barcode: str
    product_name: str
    brands: str
    data_source: str
    raw_ingredients: str
    analyzed_ingredients: List[IngredientSchema]


class LabelRequest(BaseModel):
    raw_ingredients: str


class NutritionInput(BaseModel):
    energy_kcal: Optional[float] = None
    protein_g: Optional[float] = None
    carbohydrates_g: Optional[float] = None
    total_sugars_g: Optional[float] = None
    added_sugars_g: Optional[float] = None
    total_fat_g: Optional[float] = None
    saturated_fat_g: Optional[float] = None
    trans_fat_g: Optional[float] = None
    dietary_fiber_g: Optional[float] = None
    sodium_mg: Optional[float] = None
    salt_g: Optional[float] = None


class UserHealthProfile(BaseModel):
    diabetes_watch: bool = False
    hypertension_watch: bool = False
    heart_health_watch: bool = False
    child_profile: bool = False
    allergens: List[str] = []


class FullAnalysisRequest(BaseModel):
    product_name: Optional[str] = "Scanned Packaged Food"
    ingredients_text: str = ""
    serving_size: Optional[str] = "30 g"
    nutrition_basis: str = "per_100g"  # "per_100g" or "per_serving"
    is_beverage: bool = False
    nutrition: Optional[NutritionInput] = None
    profile: Optional[UserHealthProfile] = None


def analyze_text(raw_text: str) -> List[dict]:
    """Scans raw ingredient text against all aliases in INGREDIENT_DB."""
    if not raw_text:
        return []
    raw_lower = raw_text.lower()
    detected = []
    with _db_lock:
        snapshot = list(INGREDIENT_DB)
    for item in snapshot:
        aliases = [
            a.strip().lower()
            for a in item.get("aliases", [])
            if isinstance(a, str) and a.strip()
        ]
        if any(re.search(rf"\b{re.escape(alias)}\b", raw_lower) for alias in aliases):
            detected.append(item)
    return detected


def _find_in_local_db(clean_query: str) -> Optional[dict]:
    with _db_lock:
        for item in INGREDIENT_DB:
            aliases_lower = [
                a.strip().lower()
                for a in item.get("aliases", [])
                if isinstance(a, str)
            ]
            if (
                clean_query == str(item.get("id", "")).lower()
                or clean_query == str(item.get("canonical_name", "")).lower()
                or clean_query == str(item.get("additive_code", "")).lower()
                or clean_query in aliases_lower
            ):
                return item
    return None


def extract_off_nutrition(nutriments: dict) -> dict:
    """Extracts standard per-100g nutrients from Open Food Facts nutriments JSON."""
    if not isinstance(nutriments, dict):
        nutriments = {}

    def safe_float(key: str) -> Optional[float]:
        val = nutriments.get(key)
        try:
            if val is None or val == "":
                return None
            num = float(val)
            return None if pd.isna(num) else num
        except (ValueError, TypeError):
            return None

    sodium_g = safe_float("sodium_100g")
    sodium_mg = round(sodium_g * 1000.0, 1) if sodium_g is not None else None

    return {
        "energy_kcal": safe_float("energy-kcal_100g"),
        "protein_g": safe_float("proteins_100g"),
        "carbohydrates_g": safe_float("carbohydrates_100g"),
        "total_sugars_g": safe_float("sugars_100g"),
        "added_sugars_g": safe_float("added-sugars_100g"),
        "total_fat_g": safe_float("fat_100g"),
        "saturated_fat_g": safe_float("saturated-fat_100g"),
        "trans_fat_g": safe_float("trans-fat_100g"),
        "dietary_fiber_g": safe_float("fiber_100g"),
        "sodium_mg": sodium_mg,
        "salt_g": safe_float("salt_100g"),
    }


def _strict_json_schema(model_cls: type[BaseModel]) -> dict:
    """Builds a JSON Schema object compatible with Groq Structured Outputs."""
    schema = model_cls.model_json_schema()

    def _enforce(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                props = node.get("properties")
                if isinstance(props, dict):
                    node["required"] = list(props.keys())
                node["additionalProperties"] = False
            for value in node.values():
                _enforce(value)
        elif isinstance(node, list):
            for item in node:
                _enforce(item)

    _enforce(schema)
    return schema


def _extract_json_object(raw_content: str) -> str:
    text = (raw_content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _call_groq_for_ingredient(raw_query: str, clean_query: str) -> LLMIngredientPayload:
    client = get_groq_client()

    prompt = f"""
You are a food science and FSSAI regulatory assistant for an Indian FMCG ingredient scanner app.
Evaluate the user query: "{raw_query}" (normalized: "{clean_query}").

Decide if "{raw_query}" is a real packaged food ingredient, food additive, INS/E-code, or common food/culinary ingredient.
- If it is NOT a valid or identifiable food ingredient/additive (e.g., random gibberish, non-food object, or unclear text):
  Set "is_valid_ingredient": false.
  Set "not_found_message" to a clear, helpful message saying no ingredient info was found for "{raw_query}" and asking the user to check the spelling or INS/E-code.
  Still fill all required string/list fields with clean empty/placeholder strings (e.g., "" or "N/A", "aliases": [], "evidence_status": "ai_generated").
- If it IS a valid food ingredient or additive:
  Set "is_valid_ingredient": true.
  Set "not_found_message": "".
  Set "id": lowercase snake_case version of canonical_name (e.g., "xanthan_gum").
  Set "canonical_name": clear ingredient name.
  Set "aliases": list of lowercase variations, INS code, E-code if applicable, and "{clean_query}".
  Set "additive_code": INS or E-code if applicable (e.g., "INS 415 / E415"), otherwise "N/A".
  Set "category": ingredient or additive category.
  Set "common_name": plain-English description of what it is.
  Set "function": role in packaged food.
  Set "safety_note": concise, objective health/safety summary in plain English.
  Set "conditions_or_limits": FSSAI, ICMR, WHO, or Codex guidance/limits if applicable, or "General food use".
  Set "source_title": reference FSSAI, Codex Alimentarius, or ICMR where applicable.
  Set "source_url": "" if not verified.
  Set "last_verified": "2026-12-02".
  Set "evidence_status": "ai_generated".
""".strip()

    messages = [
        {
            "role": "system",
            "content": "Respond strictly with a single valid JSON object matching the requested fields.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "llm_ingredient_payload",
                    "strict": True,
                    "schema": _strict_json_schema(LLMIngredientPayload),
                },
            },
            temperature=0.2,
        )
        content = completion.choices[0].message.content or ""
        return LLMIngredientPayload.model_validate_json(_extract_json_object(content))
    except Exception as schema_err:
        print(f"[Groq strict json_schema fallback] {schema_err}")
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        content = completion.choices[0].message.content or ""
        return LLMIngredientPayload.model_validate_json(_extract_json_object(content))


def _fetch_off_product(barcode: str, api_v2: bool = False) -> Optional[dict]:
    version = "v2" if api_v2 else "v0"
    url = f"[https://world.openfoodfacts.org/api/](https://world.openfoodfacts.org/api/){version}/product/{barcode}.json"
    try:
        response = _http_session.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == 1 and isinstance(data.get("product"), dict):
                return data["product"]
    except Exception:
        return None
    return None


@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "Ingredient Intelligence API",
        "local_indian_products_loaded": len(df),
        "known_ingredients_loaded": len(INGREDIENT_DB),
        "docs_path": "/docs",
    }


@app.get("/scan/{barcode}", response_model=ProductResponse)
def scan_barcode(barcode: str):
    clean_code = barcode.strip()
    if not clean_code:
        raise HTTPException(status_code=400, detail="Barcode cannot be empty")

    # TIER 1: Local Indian FMCG CSV
    match = df[df["code"] == clean_code]
    if not match.empty:
        product = match.iloc[0]
        raw_text = str(product.get("ingredients_text") or "")
        return {
            "barcode": clean_code,
            "product_name": str(product.get("product_name") or "Unknown Product"),
            "brands": str(product.get("brands") or "Unknown Brand"),
            "data_source": "Local Indian FMCG Database",
            "raw_ingredients": raw_text,
            "analyzed_ingredients": analyze_text(raw_text),
        }

    # TIER 2: Live Open Food Facts API
    prod = _fetch_off_product(clean_code, api_v2=False)
    if prod is not None:
        raw_text = str(prod.get("ingredients_text") or "")
        return {
            "barcode": clean_code,
            "product_name": str(prod.get("product_name") or "Unknown Product"),
            "brands": str(prod.get("brands") or "Unknown Brand"),
            "data_source": "Open Food Facts Live API",
            "raw_ingredients": raw_text,
            "analyzed_ingredients": analyze_text(raw_text),
        }

    raise HTTPException(status_code=404, detail="Product not found in local or global database")


@app.get("/scan-and-analyze/{barcode}")
def scan_and_analyze_barcode(
    barcode: str,
    diabetes_watch: bool = False,
    hypertension_watch: bool = False,
    heart_health_watch: bool = False,
    child_profile: bool = False,
    allergens: List[str] = Query(default=[]),
):
    clean_code = barcode.strip()
    if not clean_code:
        raise HTTPException(status_code=400, detail="Barcode cannot be empty")

    product_name = "Unknown Product"
    brands = "Unknown Brand"
    data_source = ""
    raw_text = ""
    serving_size = "30 g"
    nutrition_dict = {}

    # 1. Check Local CSV first
    match = df[df["code"] == clean_code]
    if not match.empty:
        product = match.iloc[0]
        product_name = str(product.get("product_name") or "Unknown Product")
        brands = str(product.get("brands") or "Unknown Brand")
        raw_text = str(product.get("ingredients_text") or "")
        data_source = "Local Indian FMCG Database"

    # 2. Query Open Food Facts for full nutrition & serving size
    prod = _fetch_off_product(clean_code, api_v2=True)
    if prod is not None:
        if not data_source:
            product_name = str(prod.get("product_name") or "Unknown Product")
            brands = str(prod.get("brands") or "Unknown Brand")
            raw_text = str(prod.get("ingredients_text") or "")
            data_source = "Open Food Facts Live API"
        else:
            data_source = "Local Indian FMCG + OFF Nutrition"
        if prod.get("serving_size"):
            serving_size = str(prod["serving_size"])
        nutrition_dict = extract_off_nutrition(prod.get("nutriments", {}))

    if not data_source:
        raise HTTPException(status_code=404, detail="Product not found in local or global database")

    detected_ingredients = analyze_text(raw_text)
    normalized_nutrition = normalize_nutrition(
        nutrition=nutrition_dict,
        basis="per_100g",
        serving_size_str=serving_size,
    )
    profile_dict = {
        "diabetes_watch": diabetes_watch,
        "hypertension_watch": hypertension_watch,
        "heart_health_watch": heart_health_watch,
        "child_profile": child_profile,
        "allergens": allergens,
    }
    rule_evaluation = evaluate_profile_rules(
        normalized_nutrition=normalized_nutrition,
        parsed_ingredients=detected_ingredients,
        raw_ingredients_text=raw_text,
        profile=profile_dict,
    )

    return {
        "barcode": clean_code,
        "product_name": product_name,
        "brands": brands,
        "data_source": data_source,
        "overall_verdict": rule_evaluation["overall_verdict"],
        "alerts": rule_evaluation["alerts"],
        "positive_highlights": rule_evaluation["positive_highlights"],
        "nutrient_traffic_lights_per_100g": rule_evaluation["nutrient_traffic_lights_per_100g"],
        "daily_limit_percentages": rule_evaluation["daily_limit_percentages"],
        "normalized_nutrition": normalized_nutrition,
        "raw_ingredients": raw_text,
        "analyzed_ingredients": detected_ingredients,
    }


@app.post("/analyze-label", response_model=List[IngredientSchema])
def analyze_full_label(payload: LabelRequest):
    return analyze_text(payload.raw_ingredients)


@app.post("/analyze")
def analyze_product_comprehensive(payload: FullAnalysisRequest):
    detected_ingredients = analyze_text(payload.ingredients_text)

    nutrition_dict = payload.nutrition.model_dump() if payload.nutrition else {}
    normalized_nutrition = normalize_nutrition(
        nutrition=nutrition_dict,
        basis=payload.nutrition_basis,
        serving_size_str=payload.serving_size,
    )

    profile_dict = payload.profile.model_dump() if payload.profile else {}
    rule_evaluation = evaluate_profile_rules(
        normalized_nutrition=normalized_nutrition,
        parsed_ingredients=detected_ingredients,
        raw_ingredients_text=payload.ingredients_text,
        profile=profile_dict,
        is_beverage=payload.is_beverage,
    )

    return {
        "product_name": payload.product_name,
        "overall_verdict": rule_evaluation["overall_verdict"],
        "alerts": rule_evaluation["alerts"],
        "positive_highlights": rule_evaluation["positive_highlights"],
        "nutrient_traffic_lights_per_100g": rule_evaluation["nutrient_traffic_lights_per_100g"],
        "daily_limit_percentages": rule_evaluation["daily_limit_percentages"],
        "normalized_nutrition": normalized_nutrition,
        "analyzed_ingredients": detected_ingredients,
    }


@app.get("/explain-unknown/{ingredient_name}", response_model=IngredientSchema)
def explain_unknown_ingredient(ingredient_name: str):
    clean_query = re.sub(r"\s+", " ", ingredient_name.strip().lower())
    if not clean_query or len(clean_query) > 80:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid ingredient name or INS/E-code.",
        )

    # 1. Check local ingredients.json / INGREDIENT_DB first
    local_match = _find_in_local_db(clean_query)
    if local_match is not None:
        return local_match

    # 2. Not in local JSON -> use LLM fallback
    try:
        llm_res = _call_groq_for_ingredient(ingredient_name.strip(), clean_query)
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[Groq Lookup Error] {repr(exc)}")
        raise HTTPException(
            status_code=502,
            detail=f"AI ingredient lookup is temporarily unavailable ({type(exc).__name__}). Please try again.",
        )

    # 3. Wrong ingredient / no info -> clear message
    if not llm_res.is_valid_ingredient or not llm_res.canonical_name.strip():
        raise HTTPException(
            status_code=404,
            detail=llm_res.not_found_message.strip()
            or f"No ingredient information found for '{ingredient_name}'. Please check the spelling or INS/E-code.",
        )

    slug_id = re.sub(r"[^a-z0-9]+", "_", llm_res.id.strip().lower()).strip("_")
    if not slug_id:
        slug_id = re.sub(r"[^a-z0-9]+", "_", llm_res.canonical_name.strip().lower()).strip("_") or "ai_ingredient"

    aliases = list(
        dict.fromkeys(
            [a.strip().lower() for a in llm_res.aliases if isinstance(a, str) and a.strip()]
            + [clean_query, llm_res.canonical_name.strip().lower()]
        )
    )

    new_entry = IngredientSchema(
        id=slug_id,
        canonical_name=llm_res.canonical_name.strip(),
        aliases=aliases,
        additive_code=(llm_res.additive_code or "N/A").strip(),
        category=(llm_res.category or "Food Ingredient").strip(),
        common_name=(llm_res.common_name or llm_res.canonical_name).strip(),
        function=(llm_res.function or "Used in food formulations").strip(),
        safety_note=(llm_res.safety_note or "No specific safety warning noted.").strip(),
        conditions_or_limits=(llm_res.conditions_or_limits or "General food use").strip(),
        source_title=(llm_res.source_title or "FSSAI / Food Science Reference").strip(),
        source_url=(llm_res.source_url or "").strip(),
        last_verified=(llm_res.last_verified or "2026-12-02").strip(),
        evidence_status="ai_generated",
    ).model_dump()

    with _db_lock:
        if not any(item.get("id") == new_entry["id"] for item in INGREDIENT_DB):
            INGREDIENT_DB.append(new_entry)
        _save_to_writable_cache(new_entry)

    return new_entry