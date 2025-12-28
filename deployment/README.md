# olmOCR Modal Deployment

Deploy the full olmOCR service (vLLM + FastAPI) on Modal.

## Setup

1. Install Modal:
```bash
pip install modal
```

2. Authenticate with Modal:
```bash
modal setup
```

3. Create API Key Secret:

Visit https://modal.com/secrets and create a new secret named `olmocr-api-key` with:
```json
{
  "OLMOCR_API_KEY": "your-secret-token"
}
```

This key protects both the vLLM server and the FastAPI endpoints.

## Deploy

Deploy the service to Modal:
```bash
modal deploy deployment/modal_app.py
```

This will:
- Build container images with all dependencies
- Download and cache the olmOCR-2-7B model
- Deploy two endpoints:
  - vLLM server (internal, protected with API key)
  - FastAPI wrapper with `/convert` endpoint (public, protected with Bearer token)

After deployment, you'll see URLs like:
```
✓ Created web function convert => https://your-workspace--olmocr-api-convert.modal.run
```

### API Endpoints

The service exposes the following endpoints:

- `POST /convert` - Non-streaming PDF conversion (returns complete JSON)
- `POST /convert/stream` - Streaming PDF conversion (returns SSE events)
- `GET /health` - Health check (no auth required)
- `GET /config` - View server configuration (requires auth)

See interactive docs at: `https://your-workspace--olmocr-api-convert.modal.run/docs`

## Usage

### Standard API (Non-Streaming)

The easiest way to use the API is with the included Python client:

```bash
# Install httpx if needed
pip install httpx

# Convert a local PDF
python deployment/modal_client.py \
    --url https://your-workspace--olmocr-api-convert.modal.run \
    --file document.pdf \
    --api-key your-secret-token \
    --output result.json

# Convert from URL (using env var for API key)
export OLMOCR_API_KEY=your-secret-token
python deployment/modal_client.py \
    --url https://your-workspace--olmocr-api-convert.modal.run \
    --pdf-url https://example.com/document.pdf \
    --output result.json

# Check health (no auth required)
python deployment/modal_client.py \
    --url https://your-workspace--olmocr-api-convert.modal.run \
    --health

# Get configuration (requires auth)
python deployment/modal_client.py \
    --url https://your-workspace--olmocr-api-convert.modal.run \
    --config \
    --api-key your-secret-token
```

### Streaming API (Real-time Progress)

The streaming endpoint (`/convert/stream`) provides real-time feedback during PDF processing:

#### Streaming Behavior

1. **First Page**: Token-by-token streaming as the model generates output (instant feedback)
2. **Remaining Pages**: Batch-based streaming with parallel processing

While the first page is streaming, subsequent pages are already being processed in the background for maximum efficiency.

#### Using with Python

```python
import json
import requests

# Stream PDF conversion
response = requests.post(
    'https://your-workspace--olmocr-api-convert.modal.run/convert/stream',
    headers={'Authorization': 'Bearer your-secret-token'},
    files={'file': open('document.pdf', 'rb')},
    params={'parallel_batch_size': 4},  # Pages per batch
    stream=True
)

for line in response.iter_lines():
    if not line:
        continue
    
    line = line.decode('utf-8')
    
    if line.startswith('event: '):
        event_type = line[7:]
    elif line.startswith('data: '):
        data = json.loads(line[6:])
        
        if event_type == 'start':
            print(f"Processing {data['total_pages']} pages...")
        
        elif event_type == 'page_content':
            # First page streaming token-by-token
            print(data['content'], end='', flush=True)
        
        elif event_type == 'page_complete':
            # Batch page completed
            print(f"\nPage {data['page']} done")
        
        elif event_type == 'dolma_document':
            # Final structured document
            dolma_doc = data
            print(f"\nExtracted {len(dolma_doc['text'])} characters")
        
        elif event_type == 'complete':
            print("\n✓ Processing complete!")
```

#### Using with JavaScript/Fetch

```javascript
async function streamPDFConversion(file, apiKey) {
    const formData = new FormData();
    formData.append('file', file);
    
    const response = await fetch(
        'https://your-workspace--olmocr-api-convert.modal.run/convert/stream?parallel_batch_size=4',
        {
            method: 'POST',
            headers: {
                'Authorization': `Bearer ${apiKey}`
            },
            body: formData
        }
    );
    
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    
    let buffer = '';
    let eventType = '';
    let dolmaDocument = null;
    
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        
        buffer += decoder.decode(value, { stream: true });
        
        const lines = buffer.split('\n');
        buffer = lines.pop(); // Keep incomplete line
        
        for (const line of lines) {
            if (line.startsWith('event: ')) {
                eventType = line.substring(7);
            } else if (line.startsWith('data: ')) {
                const data = JSON.parse(line.substring(6));
                
                switch(eventType) {
                    case 'start':
                        console.log(`Processing ${data.total_pages} pages...`);
                        break;
                    case 'page_content':
                        // Display streaming first page
                        process.stdout.write(data.content);
                        break;
                    case 'page_complete':
                        console.log(`Page ${data.page} complete`);
                        break;
                    case 'dolma_document':
                        dolmaDocument = data;
                        break;
                    case 'complete':
                        console.log('Processing complete!');
                        break;
                    case 'error':
                        console.error('Error:', data.error);
                        break;
                }
            }
        }
    }
    
    return dolmaDocument;
}

// Usage
const fileInput = document.querySelector('input[type="file"]');
const file = fileInput.files[0];
const dolmaDoc = await streamPDFConversion(file, 'your-secret-token');
console.log('Final document:', dolmaDoc);
```

#### Using with cURL

```bash
curl -X POST "https://your-workspace--olmocr-api-convert.modal.run/convert/stream" \
    -H "Authorization: Bearer your-secret-token" \
    -F "file=@document.pdf" \
    -F "parallel_batch_size=4" \
    --no-buffer
```

#### Event Types

The streaming API sends Server-Sent Events (SSE) with these event types:

| Event | Description | Data Fields |
|-------|-------------|-------------|
| `start` | Processing started | `total_pages`, `source` |
| `page_start` | First page processing started | `page` |
| `page_content` | First page content chunk (streaming) | `page`, `content` |
| `page_end` | First page completed | `page` |
| `batch_start` | Batch processing started | `pages` (array) |
| `page_complete` | Batch page completed | `page`, `content` (full text) |
| `batch_complete` | Batch completed | `pages` (array) |
| `dolma_document` | Complete Dolma-format document | Full document JSON |
| `complete` | All processing complete | `message`, `total_pages` |
| `error` | Error occurred | `error` message |

#### Parameters

- `file`: PDF file (multipart/form-data) or
- `url`: URL to PDF (query parameter)
- `parallel_batch_size`: Number of pages per batch (default: 4, recommended: 2-8)
- `server`: Override VLLM server URL (optional)
- `model`: Override model name (optional)

#### Performance Tips

- **Small PDFs (1-5 pages)**: Use `parallel_batch_size=2` for more frequent updates
- **Medium PDFs (6-20 pages)**: Use `parallel_batch_size=4` (default, balanced)
- **Large PDFs (20+ pages)**: Use `parallel_batch_size=8` for faster throughput

#### When to Use Streaming

**Use `/convert/stream` when:**
- Building interactive applications with progress UI
- Processing large PDFs where users need feedback
- You want to display results as they arrive
- Building real-time dashboards

**Use `/convert` (non-streaming) when:**
- Batch processing many documents
- Simple scripts without UI
- You only need the final result
- Simpler integration is preferred

## Response Formats

### Non-Streaming Response (`/convert`)

The standard API returns a Dolma-format JSON document:

```json
{
    "id": "sha1_hash_of_content",
    "text": "# Extracted markdown content...",
    "source": "olmocr",
    "added": "2025-12-27",
    "created": "2025-12-27",
    "metadata": {
        "Source-File": "document.pdf",
        "olmocr-version": "0.4.0",
        "pdf-total-pages": 10,
        "total-input-tokens": 50000,
        "total-output-tokens": 8000,
        "total-fallback-pages": 0
    },
    "attributes": {
        "pdf_page_numbers": [[0, 500, 1], [500, 1200, 2]],
        "primary_language": ["en", "en"],
        "is_rotation_valid": [true, true],
        "rotation_correction": [0, 0],
        "is_table": [false, false],
        "is_diagram": [false, true]
    }
}
```

### Streaming Response (`/convert/stream`)

The streaming API returns Server-Sent Events (SSE) with progressive updates, culminating in a `dolma_document` event containing the same Dolma-format JSON as above.

**Example SSE stream:**
```
event: start
data: {"total_pages": 3, "source": "document.pdf"}

event: page_start
data: {"page": 1}

event: page_content
data: {"page": 1, "content": "# "}

event: page_content
data: {"page": 1, "content": "Document"}

event: page_end
data: {"page": 1}

event: batch_start
data: {"pages": [2, 3]}

event: page_complete
data: {"page": 2, "content": "Page 2 full text..."}

event: page_complete
data: {"page": 3, "content": "Page 3 full text..."}

event: batch_complete
data: {"pages": [2, 3]}

event: dolma_document
data: {"id": "...", "text": "...", "metadata": {...}, ...}

event: complete
data: {"message": "Processing complete", "total_pages": 3}
```

