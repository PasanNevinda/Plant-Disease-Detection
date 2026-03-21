from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import json
from utils import load_model, predict

app = FastAPI()

# Allow Streamlit to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model()

with open("classes.json") as f:
    class_names = json.load(f)

with open("treatments.json") as f:
    treatments = json.load(f)

@app.get("/")
def home():
    return {"message": "Plant Disease API Running"}

@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    results = predict(image, model, class_names)

    best = results[0]["class"]

    return {
        "predictions": results,
        "treatment": treatments.get(best, "No treatment found"),
        "is_healthy": "healthy" in best.lower()
    }