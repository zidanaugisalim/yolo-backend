from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, Response
from ultralytics import YOLO
from PIL import Image
import io
import numpy as np

import yaml
from pathlib import Path
import uvicorn

app = FastAPI()

# load model sekali
model = YOLO("best.pt")



# fallback names dari data.yaml kalau model.names tidak sesuai
yaml_path = Path("data.yaml")
if yaml_path.exists():
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if "names" in data and isinstance(data["names"], list):
        # Update names in the underlying model
        model.model.names = {i: name for i, name in enumerate(data["names"])}
def pil_to_np(img: Image.Image):
    return np.array(img.convert("RGB"))

@app.get("/")
def root():
    return {"status": "ok", "msg": "YOLOv8 API ready"}

@app.post("/predict-json")
async def predict_json(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes))
    img_np = pil_to_np(img)

    results = model.predict(img_np, verbose=False)[0]

    preds = []
    if results.boxes is not None:
        for b in results.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            x1, y1, x2, y2 = [float(x) for x in b.xyxy[0]]
            preds.append({
                "class_id": cls_id,
                "class_name": model.names.get(cls_id, str(cls_id)),
                "confidence": conf,
                "box_xyxy": [x1, y1, x2, y2]
            })

    return JSONResponse({
        "filename": file.filename,
        "total": len(preds),
        "predictions": preds
    })

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes))
    img_np = pil_to_np(img)

    results = model.predict(img_np, verbose=False)[0]
    annotated = results.plot()

    annotated_rgb = annotated[:, :, ::-1]
    out_img = Image.fromarray(annotated_rgb)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")

    return Response(content=buf.getvalue(), media_type="image/png")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
