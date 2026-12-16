
from pathlib import Path
import argparse
import hashlib

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from qdrant_client import QdrantClient, models


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "facebook/dinov2-small"
COLLECTION_NAME = "atramart_products"

QDRANT_URL = "http://localhost:6333"
DEVICE = torch.device("cpu")

VECTOR_SIZE = 384


# --------------------------------------------------
# Load DINOv2
# --------------------------------------------------

print("Loading DINOv2...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

model.to(DEVICE)
model.eval()

print("DINOv2 ready on CPU.")


# --------------------------------------------------
# Calculate SHA-256 hash
# --------------------------------------------------

def calculate_image_hash(image_path: Path):

    sha256 = hashlib.sha256()

    # Read image file in chunks
    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# Extract DINOv2 embedding
# --------------------------------------------------

def extract_embedding(image_path: Path):

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

    # Move inputs to CPU
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

        # Extract CLS token
        embedding = outputs.last_hidden_state[:, 0, :]

        # Normalize embedding
        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

    vector = embedding[0].cpu().tolist()

    if len(vector) != VECTOR_SIZE:
        raise ValueError("Unexpected embedding dimension.")

    return vector


# --------------------------------------------------
# Connect to Qdrant
# --------------------------------------------------

client = QdrantClient(url=QDRANT_URL)

if not client.collection_exists(COLLECTION_NAME):
    raise RuntimeError("Qdrant collection not found.")


# --------------------------------------------------
# Exact image matching
# --------------------------------------------------

def find_exact_matches(image_hash: str):

    # Find records with exactly the same file hash
    records, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="image_hash",
                    match=models.MatchValue(value=image_hash)
                )
            ]
        ),
        limit=100,
        with_payload=True,
        with_vectors=False
    )

    return records


# --------------------------------------------------
# Semantic image search
# --------------------------------------------------

def find_similar_images(vector, limit):

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=limit,
        with_payload=True
    )

    return response.points


# --------------------------------------------------
# Product-level ranking
# --------------------------------------------------

def rank_products(exact_matches, similar_matches, limit):

    products = {}

    # Add exact matches first
    for point in exact_matches:

        payload = point.payload or {}
        product_id = str(payload.get("product_id"))

        if product_id == "None":
            continue

        products[product_id] = {
            "product_id": product_id,
            "image_id": payload.get("image_id"),
            "image_path": payload.get("image_path"),
            "category_id": payload.get("category_id"),
            "score": 1.0,
            "match_type": "EXACT"
        }

    # Add semantic matches without duplicating products
    for point in similar_matches:

        payload = point.payload or {}
        product_id = str(payload.get("product_id"))

        if product_id == "None":
            continue

        # Exact matches always keep priority
        if product_id in products:
            continue

        score = float(point.score)

        # Keep the highest-scoring image for each product
        if (
            product_id not in products
            or score > products[product_id]["score"]
        ):
            products[product_id] = {
                "product_id": product_id,
                "image_id": payload.get("image_id"),
                "image_path": payload.get("image_path"),
                "category_id": payload.get("category_id"),
                "score": score,
                "match_type": "SIMILAR"
            }

    # Sort exact matches first, then by similarity
    ranked = sorted(
        products.values(),
        key=lambda item: (
            item["match_type"] != "EXACT",
            -item["score"]
        )
    )

    return ranked[:limit]


# --------------------------------------------------
# Main search function
# --------------------------------------------------

def search_image(image_path: Path, limit=5):

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print(f"\nSearching: {image_path}")

    # Calculate query image hash
    image_hash = calculate_image_hash(image_path)

    # Extract query image embedding
    query_vector = extract_embedding(image_path)

    # Search for exact image matches
    exact_matches = find_exact_matches(image_hash)

    # Retrieve extra candidates for product-level ranking
    similar_matches = find_similar_images(
        query_vector,
        limit=max(limit * 5, 20)
    )

    # Merge and deduplicate products
    results = rank_products(
        exact_matches,
        similar_matches,
        limit
    )

    print("\n========== SEARCH RESULTS ==========")

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Product ID: {result['product_id']}")
        print(f"Image ID: {result['image_id']}")
        print(f"Match type: {result['match_type']}")
        print(f"Similarity score: {result['score']:.4f}")
        print(f"Image path: {result['image_path']}")

    print("\n====================================")


# --------------------------------------------------
# CLI
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Path to query image"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")

    query_path = Path(args.image)

    if not query_path.is_absolute():
        query_path = ROOT / query_path

    search_image(query_path, args.limit)
