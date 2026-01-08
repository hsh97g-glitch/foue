from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
import numpy as np
import uuid
import os

import torch
from realesrgan import RealESRGAN
from codeformer import CodeFormer

app = FastAPI(title="AI Image Enhance Server")

# مجلد مؤقت لحفظ الصور
os.makedirs("temp", exist_ok=True)

# ===============================
# تحميل النماذج مرة واحدة
# ===============================
device = "cpu"  # لأن Hugging Face CPU فقط في Free Spaces

# نموذج رفع الدقة
upscaler = RealESRGAN(device=device)
upscaler.load_weights("RealESRGAN_x2.pth")  # النسخة الخفيفة x2 أسرع

# نموذج تحسين الوجه
face_restorer = CodeFormer(
    device=device,
    weight=0.6  # كلما قل = طبيعي أكثر
)

# ===============================
# API لتحسين الصور
# ===============================
@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):

    # أسماء الملفات المؤقتة
    input_path = f"temp/{uuid.uuid4()}_input.jpg"
    output_path = f"temp/{uuid.uuid4()}_output.jpg"

    # حفظ الصورة المرفوعة
    with open(input_path, "wb") as f:
        f.write(await file.read())

    # فتح الصورة
    img = Image.open(input_path).convert("RGB")
    img_np = np.array(img)

    # 1️⃣ تحسين الوجه
    restored = face_restorer.enhance(img_np)

    # 2️⃣ رفع الدقة
    upscaled = upscaler.enhance(restored)

    # حفظ الصورة الناتجة
    Image.fromarray(upscaled).save(output_path)

    # إرجاع الصورة للمستخدم
    return FileResponse(
        output_path,
        media_type="image/jpeg",
        filename="enhanced.jpg"
    )

# ===============================
# اختبار السيرفر
# ===============================
@app.get("/")
def root():
    return {"status": "running 🚀"}