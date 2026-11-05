import time
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from google import genai
from dotenv import load_dotenv
import os
import io
import json

# ---------------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if API_KEY:
    client = genai.Client(api_key=API_KEY)
else:
    client = None


# ---------------------------------------------------------
# CREATE FASTAPI APP
# ---------------------------------------------------------

app = FastAPI(
    title="AI Food Recognition & Calorie Estimation API",
    description="Backend API for AI Food Recognition and Calorie Estimation",
    version="2.0.0"
)


# ---------------------------------------------------------
# CORS CONFIGURATION
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# FOOD DATABASE
# Approximate calories per 100 grams
# ---------------------------------------------------------

FOOD_DATABASE = {
    "apple": {"calories": 52, "serving_size": "100 g"},
    "banana": {"calories": 89, "serving_size": "100 g"},
    "orange": {"calories": 47, "serving_size": "100 g"},
    "mango": {"calories": 60, "serving_size": "100 g"},
    "grapes": {"calories": 69, "serving_size": "100 g"},
    "watermelon": {"calories": 30, "serving_size": "100 g"},
    "pineapple": {"calories": 50, "serving_size": "100 g"},
    "papaya": {"calories": 43, "serving_size": "100 g"},
    "rice": {"calories": 130, "serving_size": "100 g"},
    "fried rice": {"calories": 163, "serving_size": "100 g"},
    "biryani": {"calories": 180, "serving_size": "100 g"},
    "pizza": {"calories": 266, "serving_size": "100 g"},
    "burger": {"calories": 295, "serving_size": "100 g"},
    "sandwich": {"calories": 250, "serving_size": "100 g"},
    "dosa": {"calories": 168, "serving_size": "100 g"},
    "idli": {"calories": 146, "serving_size": "100 g"},
    "chapati": {"calories": 297, "serving_size": "100 g"},
    "roti": {"calories": 297, "serving_size": "100 g"},
    "samosa": {"calories": 262, "serving_size": "100 g"},
    "vada": {"calories": 290, "serving_size": "100 g"},
    "paratha": {"calories": 260, "serving_size": "100 g"},
    "pasta": {"calories": 131, "serving_size": "100 g"},
    "noodles": {"calories": 138, "serving_size": "100 g"},
    "dal": {"calories": 116, "serving_size": "100 g"},
    "chicken": {"calories": 239, "serving_size": "100 g"},
    "chicken curry": {"calories": 180, "serving_size": "100 g"},
    "fish": {"calories": 206, "serving_size": "100 g"},
    "egg": {"calories": 155, "serving_size": "100 g"},
    "boiled egg": {"calories": 155, "serving_size": "100 g"},
    "salad": {"calories": 33, "serving_size": "100 g"},
    "cake": {"calories": 257, "serving_size": "100 g"},
    "ice cream": {"calories": 207, "serving_size": "100 g"}
}


# ---------------------------------------------------------
# HOME ENDPOINT
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "AI Food Recognition & Calorie Estimation API is running",
        "status": "success",
        "endpoint": "/predict"
    }


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Backend server is running",
        "gemini_configured": client is not None
    }


# ---------------------------------------------------------
# GEMINI FOOD RECOGNITION FUNCTION
# ---------------------------------------------------------


def recognize_food_with_gemini(image):

    prompt = """
    You are an AI food recognition and calorie estimation assistant.

    Analyze the uploaded food image carefully.

    Identify the main food item visible in the image.

    Estimate:
    1. Food name
    2. Portion weight in grams
    3. Calories per 100 grams
    4. Total estimated calories
    5. Confidence score between 0 and 100

    If the image does not contain recognizable food,
    return Unknown Food.

    Return ONLY valid JSON in this exact format:

    {
        "food_name": "Food name",
        "estimated_grams": 150,
        "calories_per_100g": 130,
        "total_calories": 195,
        "confidence": 90
    }

    All calorie values must be numeric.
    Do not include Markdown or explanations outside JSON.
    """

    models = [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash"
    ]

    errors = []

    for model in models:

        for attempt in range(2):

            try:
                print(f"Trying Gemini model: {model}")

                response = client.models.generate_content(
                    model=model,
                    contents=[prompt, image],
                    config={
                        "response_mime_type": "application/json"
                    }
                )

                response_text = response.text

                if not response_text:
                    raise ValueError("Gemini returned an empty response.")

                result = json.loads(response_text)

                food_name = str(
                    result.get("food_name", "Unknown Food")
                )

                estimated_grams = float(
                    result.get("estimated_grams", 100)
                )

                calories_per_100g = float(
                    result.get("calories_per_100g", 0)
                )

                confidence = int(
                    result.get("confidence", 0)
                )

                if (
                    estimated_grams <= 0
                    or calories_per_100g < 0
                    or not 0 <= confidence <= 100
                ):
                    raise ValueError("Invalid prediction values.")

                total_calories = round(
                    estimated_grams * calories_per_100g / 100
                )

                print(f"Food successfully recognized using {model}")

                return {
                    "food_name": food_name,
                    "estimated_grams": round(estimated_grams),
                    "calories_per_100g": round(calories_per_100g),
                    "total_calories": total_calories,
                    "confidence": confidence
                }

            except Exception as e:

                print(f"Model {model}, attempt {attempt + 1} failed: {repr(e)}")
                errors.append(f"{model}: {str(e)}")

                if attempt == 0:
                    time.sleep(2)

                else:
                    break

    raise HTTPException(
        status_code=503,
        detail="All Gemini models are temporarily unavailable. Please try again later."
    )

        # Validate numerical values

        if (
            estimated_grams <= 0
            or calories_per_100g < 0
            or not 0 <= confidence <= 100
        ):
            raise ValueError("Invalid prediction values.")

        # Calculate total calories

        total_calories = round(
            estimated_grams * calories_per_100g / 100
        )

        return {
            "food_name": food_name,
            "estimated_grams": round(estimated_grams),
            "calories_per_100g": round(calories_per_100g),
            "total_calories": total_calories,
            "confidence": confidence
        }

    except Exception as e:

        print("Gemini recognition error:", repr(e))

        raise HTTPException(
            status_code=503,
            detail=f"Gemini service temporarily unavailable:{str(e)}"
        )


# ---------------------------------------------------------
# PREDICTION ENDPOINT
# ---------------------------------------------------------

@app.post("/predict")
async def predict_food(file: UploadFile = File(...)):

    # Check API key

    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    # Check file type

    allowed_types = {
        "image/jpeg",
        "image/png"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported."
        )

    # Read uploaded image

    try:

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        # Verify and prepare image

        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:

            uploaded_image.verify()

        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:

            image = uploaded_image.convert("RGB")

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    finally:

        await file.close()

    # Recognize food using Gemini Vision

    prediction = recognize_food_with_gemini(image)

    food_name = prediction["food_name"]

    # Check existing food database

    food_info = FOOD_DATABASE.get(
        food_name.lower()
    )

    # Use database calories if available.
    # Otherwise use Gemini's estimated calories.

    if food_info:

        calories_per_100g = food_info["calories"]

        total_calories = round(
            prediction["estimated_grams"]
            * calories_per_100g / 100
        )

    else:

        calories_per_100g = prediction["calories_per_100g"]

        total_calories = prediction["total_calories"]

    # Return final response

    return {
        "success": True,
        "food_name": food_name,
        "estimated_grams": prediction["estimated_grams"],
        "calories": total_calories,
        "calories_per_100g": calories_per_100g,
        "confidence": prediction["confidence"],
        "serving_size": f'{prediction["estimated_grams"]} g',
        "message": "Food analysis completed successfully."
    }


# ---------------------------------------------------------
# RUN SERVER
# ---------------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=False
    )
