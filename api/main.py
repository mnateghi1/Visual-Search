# مدیریت زمان و تأخیر بین تلاش‌های اتصال
import time
from contextlib import asynccontextmanager

# مدیریت تصاویر و فایل‌های آپلودشده
from io import BytesIO

# ابزارهای اصلی پردازش تصویر
from PIL import Image, UnidentifiedImageError

# PyTorch و کتابخانه‌های DINOv2
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

# FastAPI
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

# ارتباط با Qdrant
from qdrant_client import QdrantClient


# ============================================================
# Configuration
# ============================================================

# نام مدل مورد استفاده برای استخراج ویژگی‌های تصویری
MODEL_NAME = "facebook/dinov2-small"

# آدرس سرور Qdrant
QDRANT_URL = "http://localhost:6333"

# نام Collection در Qdrant
COLLECTION_NAME = "atramart_products"

# ابعاد embedding خروجی DINOv2 Small
VECTOR_SIZE = 384

# اجرای مدل فقط روی CPU
DEVICE = torch.device("cpu")

# حداکثر حجم تصویر قابل آپلود: 10 مگابایت
MAX_IMAGE_SIZE = 10 * 1024 * 1024

# فرمت‌های مجاز تصاویر
ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}

# تنظیمات اتصال به Qdrant
QDRANT_TIMEOUT = 5
QDRANT_MAX_RETRIES = 5
QDRANT_RETRY_DELAY = 3


# ============================================================
# Global Variables
# ============================================================

# پردازشگر تصویر DINOv2
processor = None

# مدل DINOv2
model = None

# کلاینت اتصال به Qdrant
client = None

# زمان شروع اجرای API
application_start_time = None

# شمارنده درخواست‌های جستجو
search_metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
}


# ============================================================
# Qdrant Connection
# ============================================================

def connect_to_qdrant(
    max_retries: int = QDRANT_MAX_RETRIES,
    retry_delay: int = QDRANT_RETRY_DELAY,
):
    """
    ایجاد اتصال به Qdrant با تعداد تلاش محدود.

    در صورت ناموفق بودن اتصال، چند بار تلاش مجدد انجام می‌شود.
    اگر اتصال برقرار نشود، برنامه با خطای مشخص متوقف خواهد شد.
    """

    # ساخت کلاینت با Timeout مشخص
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        timeout=QDRANT_TIMEOUT,
    )

    # تلاش برای برقراری ارتباط با Qdrant
    for attempt in range(1, max_retries + 1):
        try:
            # دریافت فهرست Collectionها برای بررسی اتصال
            qdrant_client.get_collections()

            print("Successfully connected to Qdrant.")

            return qdrant_client

        except Exception as error:

            # نمایش خطای اتصال و شماره تلاش
            print(
                f"Qdrant connection attempt "
                f"{attempt}/{max_retries} failed: {error}"
            )

            # در صورت باقی ماندن تلاش‌ها، کمی صبر کن
            if attempt < max_retries:
                time.sleep(retry_delay)

    # بستن کلاینت در صورت شکست تمام تلاش‌ها
    qdrant_client.close()

    # متوقف کردن برنامه با پیام مشخص
    raise RuntimeError(
        f"Could not connect to Qdrant after {max_retries} attempts."
    )


# ============================================================
# Application Lifespan
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    مدیریت چرخه عمر برنامه.

    هنگام Startup:
        1. بارگذاری مدل DINOv2
        2. انتقال مدل به CPU
        3. اتصال به Qdrant
        4. بررسی وجود Collection

    هنگام Shutdown:
        1. بستن اتصال Qdrant
    """

    global processor, model, client, application_start_time

    try:
        # ----------------------------------------------------
        # Load DINOv2 Processor
        # ----------------------------------------------------

        print("Loading DINOv2 processor...")

        processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME
        )

        # ----------------------------------------------------
        # Load DINOv2 Model
        # ----------------------------------------------------

        print("Loading DINOv2 model...")

        model = AutoModel.from_pretrained(
            MODEL_NAME
        )

        # اطمینان از اجرای مدل روی CPU
        model.to(DEVICE)

        # قرار دادن مدل در حالت inference
        model.eval()

        print("DINOv2 model loaded successfully.")

        # ----------------------------------------------------
        # Connect to Qdrant
        # ----------------------------------------------------

        print("Connecting to Qdrant...")

        client = connect_to_qdrant()

        # ----------------------------------------------------
        # Check Collection
        # ----------------------------------------------------

        # بررسی وجود Collection مورد نیاز
        if not client.collection_exists(COLLECTION_NAME):

            raise RuntimeError(
                f"Qdrant collection '{COLLECTION_NAME}' does not exist."
            )

        print(
            f"Qdrant collection '{COLLECTION_NAME}' is ready."
        )

        # ثبت زمان شروع برنامه برای محاسبه Uptime
        application_start_time = time.time()
        print("Application startup completed successfully.")

        # اجرای برنامه
        yield

    finally:

        # ----------------------------------------------------
        # Shutdown
        # ----------------------------------------------------

        # بستن اتصال Qdrant هنگام خاموش شدن برنامه
        if client is not None:

            client.close()

            client = None

            print("Qdrant connection closed.")

        # آزاد کردن منابع مدل
        model = None
        processor = None


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="Atramart Visual Search API",
    description="Product visual search using DINOv2 and Qdrant.",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# Image Validation
# ============================================================

async def validate_image(file: UploadFile) -> Image.Image:
    """
    اعتبارسنجی فایل آپلودشده و تبدیل آن به تصویر RGB.

    محدودیت‌ها:
        - حداکثر حجم 10MB
        - فرمت JPEG، PNG یا WEBP
    """

    # بررسی Content-Type اولیه فایل
    allowed_content_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if file.content_type not in allowed_content_types:

        raise HTTPException(
            status_code=400,
            detail="Unsupported image content type.",
        )

    # خواندن محتوای فایل
    image_bytes = await file.read()

    # بررسی حجم فایل
    if len(image_bytes) > MAX_IMAGE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image size exceeds the 10MB limit.",
        )

    # جلوگیری از آپلود فایل خالی
    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    try:
        # باز کردن تصویر با Pillow
        image = Image.open(
            BytesIO(image_bytes)
        )

        # بررسی فرمت واقعی تصویر
        if image.format not in ALLOWED_IMAGE_FORMATS:

            raise HTTPException(
                status_code=400,
                detail="Unsupported image format.",
            )

        # تبدیل تصویر به RGB
        image = image.convert("RGB")

        return image

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        )

    except OSError:

        raise HTTPException(
            status_code=400,
            detail="Could not process the uploaded image.",
        )


# ============================================================
# Embedding Extraction
# ============================================================

def extract_embedding(image: Image.Image) -> list:
    """
    استخراج embedding تصویر با استفاده از DINOv2.

    مراحل:
        1. پردازش تصویر
        2. اجرای مدل
        3. استخراج CLS Token
        4. نرمال‌سازی بردار
        5. تبدیل به لیست قابل ذخیره در Qdrant
    """

    # اطمینان از بارگذاری مدل و Processor
    if model is None or processor is None:

        raise RuntimeError(
            "DINOv2 model is not initialized."
        )

    # آماده‌سازی تصویر برای مدل
    inputs = processor(
        images=image,
        return_tensors="pt",
    )

    # انتقال ورودی‌ها به CPU
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # غیرفعال کردن محاسبه Gradient
    with torch.inference_mode():

        # اجرای مدل DINOv2
        outputs = model(**inputs)

        # استخراج CLS Token
        embedding = outputs.last_hidden_state[:, 0, :]

        # نرمال‌سازی L2 برای جستجوی Cosine
        embedding = F.normalize(
            embedding,
            p=2,
            dim=1,
        )

    # تبدیل Tensor به لیست اعداد
    return embedding[0].cpu().tolist()


# ============================================================
# Qdrant Similarity Search
# ============================================================

def find_similar_images(
    embedding: list,
    limit: int,
):
    """
    جستجوی تصاویر مشابه در Qdrant.

    برای بهبود کیفیت رتبه‌بندی محصولات،
    تعداد بیشتری تصویر به عنوان Candidate دریافت می‌شود.
    """

    # بررسی آماده بودن اتصال
    if client is None:

        raise RuntimeError(
            "Qdrant client is not initialized."
        )

    # تعیین تعداد تصاویر کاندید
    candidate_limit = min(
        max(limit * 10, 50),
        500,
    )

    try:
        # جستجوی برداری در Qdrant
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=embedding,
            limit=candidate_limit,
            with_payload=True,
        )

        # استخراج نتایج جستجو
        return response.points

    except Exception as error:

        # ثبت خطای ارتباط با Qdrant
        print(f"Qdrant search error: {error}")

        # تبدیل خطای Qdrant به خطای قابل مدیریت
        raise RuntimeError(
            "Qdrant is currently unavailable."
        ) from error


# ============================================================
# Product Ranking and Deduplication
# ============================================================

def rank_unique_products(
    points: list,
    limit: int,
) -> list:
    """
    حذف محصولات تکراری و رتبه‌بندی محصولات.

    اگر از یک محصول چند تصویر مشابه پیدا شود،
    فقط تصویری که بالاترین امتیاز شباهت را دارد نگه داشته می‌شود.
    """

    # نگهداری بهترین نتیجه هر محصول
    unique_products = {}

    # پیمایش نتایج دریافت‌شده از Qdrant
    for point in points:

        # دریافت اطلاعات ذخیره‌شده در Payload
        payload = point.payload or {}

        # شناسه محصول
        product_id = payload.get("product_id")

        # نادیده گرفتن رکوردهای فاقد شناسه محصول
        if product_id is None:
            continue

        # تبدیل امتیاز شباهت به float
        score = float(point.score)

        # اطلاعات نتیجه فعلی
        result = {
            "product_id": product_id,
            "image_id": payload.get("image_id"),
            "image_path": payload.get("image_path"),
            "image_url": payload.get("image_url"),
            "score": score,
        }

        # بررسی وجود محصول در نتایج قبلی
        current_product = unique_products.get(product_id)

        # نگهداری بهترین تصویر هر محصول
        if (
            current_product is None
            or score > current_product["score"]
        ):

            unique_products[product_id] = result

    # مرتب‌سازی محصولات بر اساس امتیاز شباهت
    ranked_products = sorted(
        unique_products.values(),
        key=lambda item: item["score"],
        reverse=True,
    )

    # بازگرداندن تعداد محصولات درخواستی
    return ranked_products[:limit]


# ============================================================
# Health Check
# ============================================================

@app.get("/health")
def health_check():
    """
    بررسی وضعیت کلی API و سرویس‌های وابسته.

    موارد بررسی‌شده:
        - وضعیت بارگذاری DINOv2
        - وضعیت اتصال Qdrant
        - وجود Collection
        - ابعاد بردارهای Collection
        - زمان پاسخ‌گویی Qdrant
    """

    # بررسی بارگذاری مدل
    model_loaded = (
        model is not None
        and processor is not None
    )

    # در صورت آماده نبودن مدل، سرویس سالم نیست
    if not model_loaded:

        raise HTTPException(
            status_code=503,
            detail="DINOv2 model is not available.",
        )

    # بررسی وجود کلاینت Qdrant
    if client is None:

        raise HTTPException(
            status_code=503,
            detail="Qdrant client is not initialized.",
        )

    try:
        # شروع اندازه‌گیری زمان پاسخ Qdrant
        qdrant_start_time = time.perf_counter()

        # دریافت اطلاعات Collection
        collection_info = client.get_collection(
            collection_name=COLLECTION_NAME
        )

        # محاسبه زمان پاسخ بر حسب میلی‌ثانیه
        qdrant_response_time = (
            time.perf_counter() - qdrant_start_time
        ) * 1000

        # بررسی ابعاد بردار Collection
        vector_size = (
            collection_info.config.params.vectors.size
        )

        # بررسی سازگاری ابعاد بردار
        vector_size_valid = (
            vector_size == VECTOR_SIZE
        )

        # وضعیت تعداد نقاط ذخیره‌شده
        points_count = collection_info.points_count

        # بررسی وضعیت Collection
        collection_status = str(
            collection_info.status
        )

        # آماده‌سازی اطلاعات Health Check
        health_data = {
            "status": "healthy",
            "model": {
                "name": MODEL_NAME,
                "loaded": model_loaded,
                "device": str(DEVICE),
                "vector_size": VECTOR_SIZE,
            },
            "qdrant": {
                "connected": True,
                "collection": COLLECTION_NAME,
                "collection_status": collection_status,
                "points_count": points_count,
                "vector_size": vector_size,
                "vector_size_valid": vector_size_valid,
                "response_time_ms": round(
                    qdrant_response_time,
                    2,
                ),
            },
        }

        # اگر ابعاد بردار صحیح نباشد، سرویس آماده نیست
        if not vector_size_valid:

            health_data["status"] = "unhealthy"

            raise HTTPException(
                status_code=503,
                detail={
                    "message": "Collection vector size mismatch.",
                    "health": health_data,
                },
            )

        return health_data

    except HTTPException:
        raise

    except Exception as error:

        # ثبت خطای Health Check
        print(f"Health check error: {error}")

        raise HTTPException(
            status_code=503,
            detail="Qdrant health check failed.",
        )


# ============================================================
# Application Metrics
# ============================================================

@app.get("/metrics")
def get_metrics():
    """
    نمایش اطلاعات عملکرد API.

    اطلاعات:
        - مدت زمان اجرای برنامه
        - تعداد کل درخواست‌های جستجو
        - تعداد درخواست‌های موفق
        - تعداد درخواست‌های ناموفق
        - درصد موفقیت درخواست‌ها
    """

    # محاسبه مدت زمان اجرای برنامه
    if application_start_time is not None:

        uptime_seconds = (
            time.time() - application_start_time
        )

    else:

        uptime_seconds = 0

    # دریافت آمار درخواست‌ها
    total_requests = search_metrics["total_requests"]
    successful_requests = search_metrics["successful_requests"]
    failed_requests = search_metrics["failed_requests"]

    # محاسبه درصد موفقیت درخواست‌ها
    if total_requests > 0:

        success_rate = (
            successful_requests / total_requests
        ) * 100

    else:

        success_rate = 0

    # بازگرداندن اطلاعات مانیتورینگ
    return {
        "application": {
            "name": "Atramart Visual Search API",
            "uptime_seconds": round(
                uptime_seconds,
                2,
            ),
        },
        "requests": {
            "total": total_requests,
            "successful": successful_requests,
            "failed": failed_requests,
            "success_rate_percent": round(
                success_rate,
                2,
            ),
        },
    }

# ============================================================
# Image Search Endpoint
# ============================================================

@app.post("/search")
async def search_image(
    file: UploadFile = File(...),
    limit: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of unique products to return.",
    ),
):
    """
    دریافت تصویر و پیدا کردن محصولات مشابه.

    مراحل:
        1. اعتبارسنجی تصویر
        2. استخراج embedding
        3. جستجو در Qdrant
        4. حذف محصولات تکراری
        5. رتبه‌بندی و بازگرداندن نتایج
    """

    # بررسی آماده بودن مدل
    if model is None or processor is None:

        raise HTTPException(
            status_code=503,
            detail="DINOv2 model is not available.",
        )

    # بررسی آماده بودن Qdrant
    if client is None:

        raise HTTPException(
            status_code=503,
            detail="Qdrant is not available.",
        )

    # ثبت درخواست جدید جستجو
    search_metrics["total_requests"] += 1
    
    # --------------------------------------------------------
    # Step 1: Validate Image
    # --------------------------------------------------------

    image = await validate_image(file)

    try:

        # ----------------------------------------------------
        # Step 2: Extract Embedding
        # ----------------------------------------------------

        embedding = extract_embedding(image)

        # ----------------------------------------------------
        # Step 3: Search Similar Images
        # ----------------------------------------------------

        points = find_similar_images(
            embedding=embedding,
            limit=limit,
        )

        # ----------------------------------------------------
        # Step 4: Rank Unique Products
        # ----------------------------------------------------

        results = rank_unique_products(
            points=points,
            limit=limit,
        )

        # ----------------------------------------------------
        # Step 5: Return Response
        # ----------------------------------------------------
        # ثبت درخواست موفق
        search_metrics["successful_requests"] += 1
        return {
            "success": True,
            "query_image": file.filename,
            "total_results": len(results),
            "results": results,
        }

    except HTTPException:
        # ثبت درخواست ناموفق در صورت خطای اجرایی
        search_metrics["failed_requests"] += 1
        raise

    except RuntimeError as error:

        # خطاهای مربوط به ارتباط با Qdrant
        if "Qdrant" in str(error):

            raise HTTPException(
                status_code=503,
                detail=str(error),
            )

        # سایر خطاهای اجرایی
        print(f"Search runtime error: {error}")

        # ثبت درخواست ناموفق در صورت خطای اجرایی
        search_metrics["failed_requests"] += 1
        
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the image.",
        )

    except Exception as error:

        # ثبت خطاهای پیش‌بینی‌نشده
        print(f"Unexpected search error: {error}")

        # ثبت درخواست ناموفق در صورت خطای اجرایی
        search_metrics["failed_requests"] += 1
        
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during image search.",
        )
