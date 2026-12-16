from qdrant_client import QdrantClient, models

# Connect to local Qdrant
client = QdrantClient(
    url="http://localhost:6333"
)

COLLECTION_NAME = "atramart_products"
VECTOR_SIZE = 384

# Check whether collection already exists
collections = client.get_collections().collections

existing = any(
    collection.name == COLLECTION_NAME
    for collection in collections
)

if not existing:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )
    print("Collection created successfully!")
else:
    print("Collection already exists.")

# Verify collection
info = client.get_collection(COLLECTION_NAME)

print("Collection:", COLLECTION_NAME)
print("Vector size:", info.config.params.vectors.size)
print("Distance:", info.config.params.vectors.distance)
print("Points count:", info.points_count)
