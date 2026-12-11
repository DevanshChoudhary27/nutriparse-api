from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from groq import Groq
import pandas as pd
import requests
import json
import re
import os

from rule_engine import normalize_nutrition, evaluate_profile_rules

load_dotenv()

app = FastAPI(title="Ingredient Intelligence API")

# Allow your friend's Flutter app (mobile or web) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the Groq client (automatically reads GROQ_API_KEY from environment variables)
groq_client = Groq()
GROQ_MODEL = "openai/gpt-oss-120b"  #

# 1. Load your local Indian FMCG CSV into memory
df = pd.read_csv("indian_fmcg_products.csv", dtype={"code": str})
df["code"] = df["code"].str.strip()

# 2. Load your external ingredient knowledge base
INGREDIENTS_FILE = "ingredients.json"
with open(INGREDIENTS_FILE, "r", encoding="utf-8") as f:
    INGREDIENT_DB = json.load(f)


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
    """Scans raw ingredient text against all aliases in ingredients.json"""
    raw_lower = raw_text.lower()
    detected = []
    for item in INGREDIENT_DB:
        if any(re.search(rf"\b{re.escape(alias)}\b", raw_lower) for alias in item["aliases"]):
            detected.append(item)
    return detected


def extract_off_nutrition(nutriments: dict) -> dict:
    """Extracts standard per-100g nutrients from Open Food Facts nutriments JSON"""
    def safe_float(key: str) -> Optional[float]:
        val = nutriments.get(key)
        try:
            return float(val) if val is not None and val != "" else None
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


@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "Ingredient Intelligence API",
        "local_indian_products_loaded": len(df),
        "known_ingredients_loaded": len(INGREDIENT_DB),
        "interactive_docs": "http://127.0.0.1:8000/docs"
    }


@app.get("/scan/{barcode}", response_model=ProductResponse)
def scan_barcode(barcode: str):
    clean_code = barcode.strip()

    # TIER 1: Search local 8,706 Indian products CSV first
    match = df[df["code"] == clean_code]

    if not match.empty:
        product = match.iloc[0]
        raw_text = str(product.get("ingredients_text", ""))
        return {
            "barcode": clean_code,
            "product_name": str(product.get("product_name", "Unknown Product")),
            "brands": str(product.get("brands", "Unknown Brand")),
            "data_source": "Local Indian FMCG Database",
            "raw_ingredients": raw_text,
            "analyzed_ingredients": analyze_text(raw_text)
        }

    # TIER 2: Fallback to live Open Food Facts API if not in local CSV
    url = f"https://world.openfoodfacts.org/api/v0/product/{clean_code}.json"
    response = requests.get(url, timeout=5)

    if response.status_code == 200:
        data = response.json()
        if data.get("status") == 1:
            prod = data.get("product", {})
            raw_text = prod.get("ingredients_text", "")
            return {
                "barcode": clean_code,
                "product_name": prod.get("product_name", "Unknown Product"),
                "brands": prod.get("brands", "Unknown Brand"),
                "data_source": "Open Food Facts Live API",
                "raw_ingredients": raw_text,
                "analyzed_ingredients": analyze_text(raw_text)
            }

    raise HTTPException(status_code=404, detail="Product not found in local or global database")


# One-Step Barcode Scan + Full Phase 2 Health Profile Analysis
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
        product_name = str(product.get("product_name", "Unknown Product"))
        brands = str(product.get("brands", "Unknown Brand"))
        raw_text = str(product.get("ingredients_text", ""))
        data_source = "Local Indian FMCG Database"

    # 2. Query Open Food Facts for full nutrition & serving size (or fallback if not in CSV)
    try:
        url = f"https://world.openfoodfacts.org/api/v2/product/{clean_code}.json"
        response = requests.get(url, headers={"User-Agent": "NutriParse-India/1.0"}, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == 1:
                prod = data.get("product", {})
                if not data_source:
                    product_name = prod.get("product_name", "Unknown Product")
                    brands = prod.get("brands", "Unknown Brand")
                    raw_text = prod.get("ingredients_text", "")
                    data_source = "Open Food Facts Live API"
                else:
                    data_source = "Local Indian FMCG + OFF Nutrition"
                if prod.get("serving_size"):
                    serving_size = str(prod.get("serving_size"))
                nutrition_dict = extract_off_nutrition(prod.get("nutriments", {}))
    except Exception:
        pass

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


# Bulk OCR text analysis endpoint
@app.post("/analyze-label", response_model=List[IngredientSchema])
def analyze_full_label(payload: LabelRequest):
    return analyze_text(payload.raw_ingredients)


# Phase 2: Nutrition Normalization + Profile-Aware Rule Engine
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


# TIER 3: Groq Fallback + Auto-Caching into ingredients.json
@app.get("/explain-unknown/{ingredient_name}", response_model=IngredientSchema)
def explain_unknown_ingredient(ingredient_name: str):
    clean_query = ingredient_name.strip().lower()

    # Return cached entry immediately if already in ingredients.json
    for item in INGREDIENT_DB:
        if clean_query == item["canonical_name"].lower() or clean_query in [a.lower() for a in item["aliases"]]:
            return item

    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not found in environment variables")

    prompt = f"""
    You are a food science and FSSAI regulatory assistant for an Indian FMCG ingredient scanner app.
    Analyze the following packaged food ingredient or additive: "{ingredient_name}".

    Provide an accurate, plain-English breakdown tailored to Indian food labels (INS/E-codes, FSSAI rules).
    Rules for the fields:
- id: lowercase snake_case version of canonical_name (e.g., "xanthan_gum")
- aliases: include lowercase variations, INS code, and E-code if applicable, plus "{clean_query}"
- additive_code: INS or E-code if applicable (e.g., "INS 415 / E415"), otherwise "N/A"
- safety_note: Concise, objective health/safety summary in plain English
- source_title: Reference FSSAI, Codex Alimentarius, or ICMR where applicable
- source_url: Leave as "" if you do not have an exact verified URL
- last_verified: "2026-12-02"
- evidence_status: Always set this to "ai_generated"
    """

    try:
        completion = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Respond strictly with valid JSON matching the requested schema.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "ingredient_schema",
                    "strict": True,
                    "schema": _strict_json_schema(IngredientSchema),
                },
            },
            temperature=0.2,
        )
        content = completion.choices[0].message.content
        validated = IngredientSchema.model_validate_json(content)
        new_entry = validated.model_dump()

        # Save the newly generated ingredient to memory and ingredients.json
        INGREDIENT_DB.append(new_entry)
        with open(INGREDIENTS_FILE, "w", encoding="utf-8") as f:
            json.dump(INGREDIENT_DB, f, indent=2, ensure_ascii=False)

        return new_entry
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq generation failed: {str(e)}")