# مدیریت چرخه عمر برنامه FastAPI
from contextlib import asynccontextmanager

# خواندن تصویر از حافظه بدون ذخیره روی دیسک
from io import BytesIO

# پردازش تصاویر
from PIL import Image, UnidentifiedImageError

# کتابخانه PyTorch برای اجرای مدل هوش مصنوعی
import torch

# ابزارهای موردنیاز FastAPI
from fastapi import FastAPI, UploadFile, File, HTTPException, Query

# بارگذاری مدل و پردازشگر تصویر DINOv2
from transformers import AutoImageProcessor, AutoModel

# اتصال به دیتابیس برداری Qdrant
from qdrant_client import QdrantClient


# ============================================================
# 2. Configuration
# ============================================================

# نام مدل DINOv2 مورد استفاده
MODEL_NAME = "facebook/dinov2-small"

# آدرس سرور Qdrant
QDRANT_URL = "http://localhost:6333"

# نام Collection در Qdrant
COLLECTION_NAME = "atramart_products"

# تعداد ابعاد بردار خروجی مدل DINOv2
VECTOR_SIZE = 384

# اجرای مدل فقط روی CPU
DEVICE = torch.device("cpu")

# حداکثر حجم تصویر ورودی: 10 مگابایت
MAX_IMAGE_SIZE = 10 * 1024 * 1024

# فرمت‌های تصویری مجاز
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


# ============================================================
# 3. Global Variables
# ============================================================

# پردازشگر تصویر DINOv2
processor = None

# مدل DINOv2
model = None

# کلاینت اتصال به Qdrant
client = None


# ============================================================
# 4. Application Lifespan
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # دسترسی به متغیرهای سراسری
    global processor, model, client

    # ----------------------------------------
    # Startup: بارگذاری منابع هنگام اجرای API
    # ----------------------------------------

    print("Loading DINOv2 processor...")

    # بارگذاری پردازشگر تصویر
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    print("Loading DINOv2 model...")

    # بارگذاری مدل DINOv2
    model = AutoModel.from_pretrained(MODEL_NAME)

    # انتقال مدل به CPU
    model.to(DEVICE)

    # قرار دادن مدل در حالت ارزیابی
    model.eval()

    print("Connecting to Qdrant...")

    # ایجاد اتصال به Qdrant
    client = QdrantClient(url=QDRANT_URL)

    # بررسی وجود Collection موردنظر
    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' does not exist."
        )

    print("Atramart Visual Search API is ready.")

    # API در این نقطه آماده دریافت درخواست است
    yield

    # ----------------------------------------
    # Shutdown: آزادسازی منابع هنگام توقف API
    # ----------------------------------------

    if client is not None:
        client.close()

    print("Qdrant connection closed.")


# ============================================================
# 5. Create FastAPI Application
# ============================================================

# ایجاد برنامه اصلی FastAPI
app = FastAPI(
    title="Atramart Visual Search API",
    description="Product image similarity search API",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# 6. Extract Image Embedding
# ============================================================

def extract_embedding(image: Image.Image):
    """
    دریافت تصویر و تبدیل آن به بردار ویژگی 384 بعدی
    با استفاده از مدل DINOv2.
    """

    # آماده‌سازی تصویر برای ورود به مدل
    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    # اجرای مدل بدون محاسبه گرادیان
    with torch.inference_mode():

        # استخراج ویژگی‌های تصویر
        outputs = model(**inputs)

        # دریافت بردار CLS Token
        embedding = outputs.last_hidden_state[:, 0, :]

        # نرمال‌سازی بردار برای جستجوی Cosine
        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

    # تبدیل Tensor به لیست اعداد پایتون
    return embedding[0].cpu().tolist()


# ============================================================
# 7. Search Similar Images in Qdrant
# ============================================================


def find_similar_images(embedding, limit):
    """
    جستجوی تصاویر مشابه در Qdrant.
    تعداد بیشتری تصویر دریافت می‌کنیم تا پس از حذف
    محصولات تکراری، نتایج کافی باقی بماند.
    """

    # محاسبه تعداد تصاویر کاندیدا
    # حداقل 50 تصویر و حداکثر 500 تصویر دریافت می‌کنیم
    candidate_limit = min(max(limit * 10, 50), 500)

    # جستجوی برداری در Qdrant
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=embedding,
        limit=candidate_limit,
        with_payload=True
    )

    # بازگرداندن نتایج جستجو
    return search_results.points




# ============================================================
# 8. Remove Duplicate Products
# ============================================================

def rank_unique_products(similar_matches, limit):
    """
    حذف تصاویر تکراری متعلق به یک محصول
    و نگهداری بهترین تصویر هر محصول.
    """

    # دیکشنری برای نگهداری محصولات یکتا
    unique_products = {}

    # پیمایش نتایج جستجوی Qdrant
    # نتایج Qdrant بر اساس امتیاز شباهت مرتب هستند
    for point in similar_matches:

        # دریافت اطلاعات ذخیره‌شده در Payload
        payload = point.payload or {}

        # دریافت شناسه محصول
        product_id = payload.get("product_id")

        # نادیده گرفتن رکوردهایی که شناسه محصول ندارند
        if product_id is None:
            continue

        # اگر محصول قبلاً ثبت نشده باشد،
        # اولین تصویر آن را نگهداری می‌کنیم.
        # چون نتایج مرتب هستند، این تصویر بالاترین امتیاز را دارد.
        if product_id not in unique_products:

            unique_products[product_id] = {
                "product_id": product_id,
                "image_id": payload.get("image_id"),
                "image_path": payload.get("image_path"),
                "image_url": payload.get("image_url"),
                "score": point.score
            }

    # تبدیل دیکشنری محصولات به لیست
    results = list(unique_products.values())

    # محدود کردن تعداد نتایج به مقدار درخواستی کاربر
    return results[:limit]


# ============================================================
# 9. Health Check Endpoint
# ============================================================

@app.get("/health")
def health_check():
    """
    بررسی آماده بودن API و اتصال به منابع اصلی.
    """

    # بررسی بارگذاری مدل و اتصال به Qdrant
    if model is None or client is None:
        raise HTTPException(
            status_code=503,
            detail="API services are not ready."
        )

    try:
        # بررسی وجود Collection در Qdrant
        collection_exists = client.collection_exists(
            COLLECTION_NAME
        )

        if not collection_exists:
            raise HTTPException(
                status_code=503,
                detail="Qdrant collection is unavailable."
            )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Qdrant."
        )

    # بازگرداندن وضعیت سرویس
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "collection": COLLECTION_NAME
    }


# ============================================================
# 10. Image Search Endpoint
# ============================================================

@app.post("/search")
def search_image(
    # تصویر ارسالی کاربر
    image: UploadFile = File(...),

    # تعداد محصولات موردنظر
    # حداقل 1 و حداکثر 50 نتیجه
    limit: int = Query(default=5, ge=1, le=50)
):
    """
    دریافت تصویر کاربر و پیدا کردن محصولات مشابه.
    """

    # ----------------------------------------
    # Step 1: Read uploaded image
    # ----------------------------------------

    # خواندن تصویر با محدودیت حجم
    image_bytes = image.file.read(MAX_IMAGE_SIZE + 1)

    # بررسی حجم فایل
    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 10 MB."
        )

    # بررسی خالی نبودن فایل
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    # ----------------------------------------
    # Step 2: Validate and open image
    # ----------------------------------------

    try:

        # باز کردن تصویر از حافظه
        uploaded_image = Image.open(
            BytesIO(image_bytes)
        )

        # بررسی فرمت واقعی تصویر
        if uploaded_image.format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Only JPEG, PNG and WEBP images are supported."
            )

        # تبدیل تصویر به RGB
        pil_image = uploaded_image.convert("RGB")

        # بستن فایل تصویر اولیه
        uploaded_image.close()

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    # ----------------------------------------
    # Step 3: Extract image embedding
    # ----------------------------------------

    try:

        # تبدیل تصویر به بردار ویژگی با DINOv2
        embedding = extract_embedding(pil_image)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to extract image features."
        )

    # ----------------------------------------
    # Step 4: Search similar images
    # ----------------------------------------

    try:

        # جستجوی تصاویر مشابه در Qdrant
        similar_matches = find_similar_images(
            embedding=embedding,
            limit=limit
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Failed to search in Qdrant."
        )

    # ----------------------------------------
    # Step 5: Remove duplicate products
    # ----------------------------------------

    # حذف تصاویر تکراری متعلق به یک محصول
    # و نگهداری بهترین تصویر هر محصول
    results = rank_unique_products(
        similar_matches=similar_matches,
        limit=limit
    )

    # ----------------------------------------
    # Step 6: Return search results
    # ----------------------------------------

    # بازگرداندن پاسخ نهایی به درخواست‌کننده
    return {
        "success": True,
        "query_filename": image.filename,
        "results_count": len(results),
        "results": results
    }
