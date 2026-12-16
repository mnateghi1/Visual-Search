# Atramart Visual Search

An image-based product search system for Atramart. Users submit a
product image, and the system retrieves and ranks visually similar
products from the indexed product image collection.

## Table of Contents

-   [Project Overview](#project-overview)
-   [High-Level Architecture](#high-level-architecture)
-   [Technology Stack](#technology-stack)
-   [Prerequisites](#prerequisites)
-   [Project Structure](#project-structure)
-   [Windows Development Setup](#windows-development-setup)
-   [Running Qdrant](#running-qdrant)
-   [Creating the Collection](#creating-the-collection)
-   [Preparing and Indexing Images](#preparing-and-indexing-images)
-   [Running the API](#running-the-api)
-   [API Usage](#api-usage)
-   [Search and Ranking Logic](#search-and-ranking-logic)
-   [Current Limitations](#current-limitations)
-   [Roadmap](#roadmap)

## Project Overview

The goal of this project is to search for products using image content
rather than text-based product attributes. The input image is converted
into a feature vector (embedding) using DINOv2. Qdrant then retrieves
the closest vectors from the indexed collection.

Main objectives:

-   Find visually similar products from an input image.
-   Rank results by vector similarity score.
-   Return each product at most once, even when multiple images of that
    product are indexed.
-   Run model inference using CPU only, both during development and in
    the final deployment.

> **Note:** Visual similarity does not guarantee that two images
> represent the exact same product or SKU. Search quality must be
> evaluated using real product images.

## High-Level Architecture

``` text
                    Offline Indexing
       Product images + metadata file
                    |
                    v
          DINOv2: extract embeddings
                    |
                    v
          Qdrant: store vectors and payloads


                    Online Search
             User-uploaded image
                    |
                    v
          FastAPI: receive and validate
                    |
                    v
          DINOv2: extract embedding
                    |
                    v
          Qdrant: vector similarity search
                    |
                    v
          Deduplicate products and rank
                    |
                    v
              JSON response
```

MySQL is intended to remain the source of truth for product information
in the final architecture. The company database has not been connected
yet. Currently, basic result metadata is read from the payload stored in
Qdrant.

## Technology Stack

  Technology                  Purpose
  --------------------------- --------------------------------------------------
  Python                      Main development language
  PyTorch                     Running the DINOv2 model
  Hugging Face Transformers   Loading the model and image processor
  DINOv2 Small                Image feature extraction
  Qdrant                      Vector storage and similarity search
  FastAPI                     Image search API
  Uvicorn                     ASGI server for the API
  Pillow                      Opening and converting images
  OpenCV                      Image processing utilities used in the project
  MySQL                       Main product database in the target architecture

Model configuration:

-   Model: `facebook/dinov2-small`
-   Embedding dimension: `384`
-   Inference device: `CPU`
-   Qdrant distance metric: `Cosine`

## Prerequisites

For Windows development:

-   64-bit Windows 10/11
-   Python 3.12 (the Python version selected for this project
    environment)
-   PowerShell
-   Git
-   Internet access to install dependencies and download model files on
    the first run
-   Qdrant Windows executable

The final deployment target is Linux with CPU-based inference. The
initially specified server hardware is 12 CPU cores and 32 GB RAM.
Actual capacity must be validated against the dataset size and expected
request load.

## Project Structure

The main structure used during development:

``` text
Atramart-Visual-Search/
│
├── api/
│   └── main.py
│
├── data/
│   ├── products/
│   ├── queries/
│   └── sample/
│       └── products.csv
│
├── scripts/
│   ├── create_collection.py
│   ├── generate_sample_images.py
│   └── index_images.py
│
├── qdrant/
│   └── qdrant.exe
│
├── qdrant_config.yaml
├── .venv/
└── README.md
```

The actual repository structure may evolve. Virtual environments, real
product data, and Qdrant storage files should not be committed to Git as
source code.

## Windows Development Setup

Run the following commands in PowerShell from the project root
directory.

### 1. Clone the repository and enter the project directory

``` powershell
git clone <REPOSITORY_URL>
cd Atramart-Visual-Search
```

If you already have the repository locally, simply navigate to its
directory.

### 2. Create a virtual environment with Python 3.12

``` powershell
py -3.12 -m venv .venv
```

### 3. Activate the virtual environment

``` powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, you can allow it for the
current PowerShell session only:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

Upgrade pip:

``` powershell
python -m pip install --upgrade pip
```

Install the base libraries:

``` powershell
python -m pip install numpy pillow opencv-python pandas tqdm requests
```

Install the CPU versions of PyTorch and torchvision:

``` powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install the model and API dependencies:

``` powershell
python -m pip install transformers safetensors huggingface-hub
python -m pip install fastapi "uvicorn[standard]" qdrant-client sqlalchemy pymysql pydantic-settings python-multipart
```

> For reproducible environments, generate and maintain a
> `requirements.txt` with pinned dependency versions once the
> environment is stable. The commands above reflect the dependencies
> installed during development; they are not a fully version-pinned lock
> file.

## Running Qdrant

During local development, Qdrant runs directly on Windows without
Docker.

The `qdrant_config.yaml` file in the project root should contain
configuration similar to:

``` yaml
log_level: INFO

storage:
  storage_path: ./qdrant_storage
  snapshots_path: ./qdrant_snapshots

service:
  host: 127.0.0.1
  http_port: 6333
  grpc_port: 6334

telemetry_disabled: true
```

With PowerShell opened in the project root, start Qdrant:

``` powershell
.\qdrant\qdrant.exe --config-path .\qdrant_config.yaml
```

Keep this terminal window open while using the API.

To check whether Qdrant is reachable, open:

-   http://localhost:6333/

This project uses the Qdrant service API. The root endpoint being
available does not necessarily mean that a web dashboard is available.

## Creating the Collection

Make sure Qdrant is running. In a second PowerShell window, with the
project virtual environment activated, run:

``` powershell
python scripts/create_collection.py
```

Expected collection configuration:

-   Collection name: `atramart_products`
-   Vector size: `384`
-   Distance metric: `Cosine`

If the collection already exists, inspect its contents before deleting
or recreating it. Deleting a collection can permanently remove its
indexed vectors.

## Preparing and Indexing Images

### Metadata file

During development, the sample metadata file is located at:

``` text
data/sample/products.csv
```

The sample columns are:

  Column          Purpose
  --------------- -----------------------------------
  `product_id`    Product identifier
  `image_id`      Unique image identifier
  `image_path`    Local image file path
  `image_url`     Image URL
  `category_id`   Category identifier, if available

Each row represents one image. A product may have multiple rows and
multiple images, so `image_id` must be unique for every image.

### Run the indexer

After placing the images in the expected directory and verifying the
file paths in the CSV, run:

``` powershell
python scripts/index_images.py
```

For each image, the indexer should:

1.  Read the image file.
2.  Extract an embedding using DINOv2.
3.  Store the vector and its associated metadata payload in Qdrant.

The current payload includes fields such as `product_id`, `image_id`,
`image_path`, `image_url`, and `category_id`.

**SHA-256 hashing and Exact Match are not used in the current design.**
Image retrieval is based entirely on embeddings and vector similarity.

## Running the API

Make sure Qdrant is running and the required collection exists.

From the project root, with the virtual environment activated, start the
API:

``` powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In local development, binding to `127.0.0.1` makes the API accessible
only from the same machine.

Useful URLs:

-   Swagger documentation: http://127.0.0.1:8000/docs
-   Health check: http://127.0.0.1:8000/health

The command above runs a single worker. Before increasing the worker
count, evaluate model memory usage and CPU capacity.

## API Usage

### `GET /health`

Returns the API readiness status, model name, inference device, and
Qdrant collection.

Example response:

``` json
{
  "status": "ok",
  "model": "facebook/dinov2-small",
  "device": "cpu",
  "collection": "atramart_products"
}
```

### `POST /search`

Accepts an image and returns visually similar products.

Parameters:

  -----------------------------------------------------------------------
  Parameter               Type                    Description
  ----------------------- ----------------------- -----------------------
  `image`                 File                    Required input image

  `limit`                 Integer                 Number of products
                                                  requested; defaults to
                                                  5, allowed range 1--50
  -----------------------------------------------------------------------

Image formats currently supported by the API:

-   JPEG
-   PNG
-   WEBP

The current maximum upload size is 10 MB.

Example using cURL:

``` bash
curl -X POST "http://127.0.0.1:8000/search?limit=5" \
  -F "image=@product-query.jpg"
```

Example response structure:

``` json
{
  "success": true,
  "query_filename": "product-query.jpg",
  "results_count": 2,
  "results": [
    {
      "product_id": 1001,
      "image_id": 5001,
      "image_path": "data/products/1001.jpg",
      "image_url": "https://example.com/1001.jpg",
      "score": 0.91
    },
    {
      "product_id": 1002,
      "image_id": 5002,
      "image_path": "data/products/1002.jpg",
      "image_url": "https://example.com/1002.jpg",
      "score": 0.86
    }
  ]
}
```

The values above illustrate the response format only; they are not
actual search results.

## Search and Ranking Logic

1.  The input image is validated and converted to RGB.
2.  DINOv2 generates a 384-dimensional embedding.
3.  The embedding is normalized for cosine similarity search.
4.  Qdrant retrieves the nearest image vectors.
5.  Results are grouped by `product_id`, retaining the highest-scoring
    image for each product.
6.  Unique products are sorted by similarity score in descending order.
7.  Up to the requested number of products is returned.

The current candidate count is calculated as follows:

``` python
candidate_limit = min(max(limit * 10, 50), 500)
```

This retrieves at least 50 and at most 500 image candidates from Qdrant.
Retrieving more candidates increases the chance of having enough unique
products after deduplication, but it does not guarantee that the
requested number of unique products will always be available.

## Current Limitations

-   The company's MySQL database has not been connected yet.
-   Product information is currently read from payloads stored in
    Qdrant.
-   SHA-256 and Exact Match were intentionally removed.
-   Vector similarity does not guarantee an exact SKU or product match.
-   Search quality still needs to be evaluated using a representative
    set of real product images with relevance labels.
-   No fixed similarity threshold has been established for filtering
    low-scoring results.
-   Candidate retrieval is limited. If many top-ranked images belong to
    the same product, some unique products may not appear in the final
    results.
-   The current health check performs basic readiness checks; full
    monitoring, capacity measurement, and alerting still need to be
    implemented.
-   The API does not yet include authentication or rate limiting and is
    not ready for public or production exposure.
-   Upload size and image format validation are implemented, but
    additional security and operational controls are required for
    deployment.

## Roadmap

The following items are planned work and should not be interpreted as
completed features:

-   [x] Run DINOv2 Small using CPU inference
-   [x] Create a Qdrant collection with 384-dimensional cosine vectors
-   [x] Implement image indexing
-   [x] Implement the initial FastAPI service
-   [x] Remove SHA-256 and Exact Match from the search flow
-   [x] Deduplicate products in search results
-   [x] Increase the number of search candidates
-   [ ] Quantitatively evaluate search quality using real product images
-   [ ] Improve and validate product ranking
-   [ ] Implement robust Qdrant error handling and connection recovery
-   [ ] Improve health checks and add monitoring
-   [ ] Add authentication and rate limiting
-   [ ] Connect MySQL and retrieve complete product information
-   [ ] Benchmark inference speed and CPU/RAM usage
-   [ ] Prepare Linux deployment configuration and procedures

## Development and Maintenance Notes

-   Do not commit virtual environments, downloaded model files, real
    product images, or Qdrant storage files to Git without reviewing
    repository and data policies.
-   Keep a unique `image_id` and a valid `product_id` for every indexed
    image.
-   When changing the model or embedding dimension, verify compatibility
    with the Qdrant collection. Changing vector dimensions generally
    requires a new collection and re-indexing.
-   Back up important data before deleting or rebuilding a collection.
-   Never store passwords, API keys, or database credentials in source
    code or this README. Use environment variables or secure
    configuration management.

------------------------------------------------------------------------

**Atramart Visual Search**\
Documentation version: 1.0\
Status: Development / Experimental
