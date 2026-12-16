from pathlib import Path
import csv

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from qdrant_client import QdrantClient, models


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT / "data" / "sample" / "products.csv"
MODEL_NAME = "facebook/dinov2-small"

COLLECTION_NAME = "atramart_products"
VECTOR_SIZE = 384

QDRANT_URL = "http://localhost:6333"

DEVICE = torch.device("cpu")


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

def load_products():
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)


# --------------------------------------------------
# Load DINOv2
# --------------------------------------------------

print("Loading DINOv2 processor...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

print("Loading DINOv2 model...")

model = AutoModel.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()

print("DINOv2 loaded on CPU.")


# --------------------------------------------------
# Extract image embedding
# --------------------------------------------------

def extract_embedding(image_path: Path):

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

        embedding = outputs.last_hidden_state[:, 0, :]

        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

    return embedding[0].cpu().tolist()


# --------------------------------------------------
# Connect to Qdrant
# --------------------------------------------------

client = QdrantClient(url=QDRANT_URL)

if not client.collection_exists(COLLECTION_NAME):
    raise RuntimeError(
        f"Qdrant collection '{COLLECTION_NAME}' does not exist. "
        "Run create_collection.py first."
    )


# --------------------------------------------------
# Index images
# --------------------------------------------------

products = load_products()

points = []
errors = []

for index, product in enumerate(products, start=1):

    product_id = int(product["product_id"])
    image_id = int(product["image_id"])

    image_path = Path(product["image_path"])

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    if not image_path.exists():
        errors.append(
            f"Image not found: {image_path}"
        )
        continue

    try:
        print(
            f"[{index}/{len(products)}] "
            f"Processing product {product_id}..."
        )

        vector = extract_embedding(image_path)

        points.append(
            models.PointStruct(
                id=image_id,
                vector=vector,
                payload={
                    "product_id": product_id,
                    "image_id": image_id,
                    "image_path": str(image_path),
                    "image_url": product.get("image_url", ""),
                    "category_id": product.get("category_id", ""),
                }
            )
        )

    except Exception as error:
        errors.append(
            f"Product {product_id}: {error}"
        )


# --------------------------------------------------
# Save vectors in Qdrant
# --------------------------------------------------

if points:
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

print("\n========== INDEXING REPORT ==========")
print("Total products:", len(products))
print("Indexed images:", len(points))
print("Errors:", len(errors))

for error in errors:
    print("ERROR:", error)

print("Qdrant points:", client.count(
    collection_name=COLLECTION_NAME,
    exact=True
).count)

print("=====================================")
