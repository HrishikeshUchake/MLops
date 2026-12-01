import io
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
import torch
import torchvision.transforms as transforms

from train import LogisticRegression

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MODEL_PATH = Path(__file__).with_name("model.pt")

app = FastAPI(title="MNIST Classifier API")

model = LogisticRegression(input_dim=28 * 28, output_dim=10)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    payload = await file.read(MAX_IMAGE_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 5 MB limit.")

    try:
        image = Image.open(io.BytesIO(payload)).convert("L")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file.")

    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        confidence, pred = torch.max(probs, dim=0)

    return {"prediction": int(pred.item()), "confidence": round(float(confidence.item()), 4)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
