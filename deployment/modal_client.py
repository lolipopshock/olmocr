"""
Example client for the Modal-deployed olmOCR API.

Usage:
    # Convert a local PDF (with API key)
    python deployment/modal_client.py --file document.pdf --url https://your-workspace--olmocr-api-convert.modal.run --api-key your-secret-token

    # Convert from URL (with API key from env)
    export OLMOCR_API_KEY=your-secret-token
    python deployment/modal_client.py --pdf-url https://example.com/doc.pdf --url https://your-workspace--olmocr-api-convert.modal.run

    # Stream conversion with progress
    python deployment/modal_client.py --file document.pdf --url https://your-workspace--olmocr-api-convert.modal.run --stream --api-key your-secret-token
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx


async def convert_local_file(api_url: str, pdf_path: str, output_path: str = None, api_key: str = None):
    """Convert a local PDF file."""
    print(f"Converting local file: {pdf_path}")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async with httpx.AsyncClient(timeout=300) as client:
        with open(pdf_path, "rb") as f:
            files = {"file": (Path(pdf_path).name, f, "application/pdf")}
            resp = await client.post(f"{api_url}/convert", files=files, headers=headers)

        resp.raise_for_status()
        result = resp.json()

    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"✅ Saved to: {output_path}")
    else:
        print("✅ Result:")
        print(json.dumps(result, indent=2))

    return result


async def convert_from_url(api_url: str, pdf_url: str, output_path: str = None, api_key: str = None):
    """Convert a PDF from URL."""
    print(f"Converting from URL: {pdf_url}")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(f"{api_url}/convert", params={"url": pdf_url}, headers=headers)

        resp.raise_for_status()
        result = resp.json()

    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"✅ Saved to: {output_path}")
    else:
        print("✅ Result:")
        print(json.dumps(result, indent=2))

    return result


async def check_health(api_url: str):
    """Check API health."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(f"{api_url}/health")
        resp.raise_for_status()
        return resp.json()


async def get_config(api_url: str, api_key: str = None):
    """Get API configuration."""
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(f"{api_url}/config", headers=headers)
        resp.raise_for_status()
        return resp.json()


async def convert_local_file_stream(api_url: str, pdf_path: str, output_path: str = None, api_key: str = None, parallel_batch_size: int = 4):
    """Convert a local PDF file with streaming progress."""
    print(f"Converting local file with streaming: {pdf_path}")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    params = {}
    if parallel_batch_size:
        params["parallel_batch_size"] = parallel_batch_size

    dolma_document = None

    async with httpx.AsyncClient(timeout=600) as client:
        with open(pdf_path, "rb") as f:
            files = {"file": (Path(pdf_path).name, f, "application/pdf")}

            async with client.stream("POST", f"{api_url}/convert/stream", files=files, headers=headers, params=params) as resp:
                resp.raise_for_status()

                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue

                    if line.startswith("event: "):
                        event_type = line[7:].strip()
                        continue

                    if line.startswith("data: "):
                        data_str = line[6:].strip()

                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if event_type == "start":
                            print(f"📄 Starting conversion: {data.get('source')} ({data.get('total_pages')} pages)")
                        elif event_type == "page_start":
                            print(f"📖 Page {data.get('page')}: ", end="", flush=True)
                        elif event_type == "page_content":
                            # Show streaming content as dots
                            sys.stdout.write(".")
                            sys.stdout.flush()
                        elif event_type == "page_end":
                            print(" ✓")
                        elif event_type == "batch_start":
                            pages = data.get("pages", [])
                            print(f"⚡ Processing batch: pages {pages[0]}-{pages[-1]}")
                        elif event_type == "page_complete":
                            print(f"  ✓ Page {data.get('page')} complete")
                        elif event_type == "batch_complete":
                            pages = data.get("pages", [])
                            print(f"  ✓ Batch complete: pages {pages[0]}-{pages[-1]}")
                        elif event_type == "dolma_document":
                            dolma_document = data
                            print("📦 Dolma document generated")
                        elif event_type == "complete":
                            print(f"✅ Complete: {data.get('message')}")
                        elif event_type == "error":
                            print(f"❌ Error: {data.get('error')}")
                            return None

    if output_path and dolma_document:
        with open(output_path, "w") as f:
            json.dump(dolma_document, f, indent=2)
        print(f"💾 Saved to: {output_path}")
    elif dolma_document:
        print("\n📄 Result preview:")
        print(f"  ID: {dolma_document.get('id', 'N/A')}")
        print(f"  Text length: {len(dolma_document.get('text', ''))} chars")
        print(f"  Pages: {len(dolma_document.get('attributes', []))} pages")

    return dolma_document


async def convert_from_url_stream(api_url: str, pdf_url: str, output_path: str = None, api_key: str = None, parallel_batch_size: int = 4):
    """Convert a PDF from URL with streaming progress."""
    print(f"Converting from URL with streaming: {pdf_url}")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    params = {"url": pdf_url}
    if parallel_batch_size:
        params["parallel_batch_size"] = parallel_batch_size

    dolma_document = None

    async with httpx.AsyncClient(timeout=600) as client:
        async with client.stream("POST", f"{api_url}/convert/stream", params=params, headers=headers) as resp:
            resp.raise_for_status()

            async for line in resp.aiter_lines():
                if not line.strip():
                    continue

                if line.startswith("event: "):
                    event_type = line[7:].strip()
                    continue

                if line.startswith("data: "):
                    data_str = line[6:].strip()

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if event_type == "start":
                        print(f"📄 Starting conversion: {data.get('source')} ({data.get('total_pages')} pages)")
                    elif event_type == "page_start":
                        print(f"📖 Page {data.get('page')}: ", end="", flush=True)
                    elif event_type == "page_content":
                        # Show streaming content as dots
                        sys.stdout.write(".")
                        sys.stdout.flush()
                    elif event_type == "page_end":
                        print(" ✓")
                    elif event_type == "batch_start":
                        pages = data.get("pages", [])
                        print(f"⚡ Processing batch: pages {pages[0]}-{pages[-1]}")
                    elif event_type == "page_complete":
                        print(f"  ✓ Page {data.get('page')} complete")
                    elif event_type == "batch_complete":
                        pages = data.get("pages", [])
                        print(f"  ✓ Batch complete: pages {pages[0]}-{pages[-1]}")
                    elif event_type == "dolma_document":
                        dolma_document = data
                        print("📦 Dolma document generated")
                    elif event_type == "complete":
                        print(f"✅ Complete: {data.get('message')}")
                    elif event_type == "error":
                        print(f"❌ Error: {data.get('error')}")
                        return None

    if output_path and dolma_document:
        with open(output_path, "w") as f:
            json.dump(dolma_document, f, indent=2)
        print(f"💾 Saved to: {output_path}")
    elif dolma_document:
        print("\n📄 Result preview:")
        print(f"  ID: {dolma_document.get('id', 'N/A')}")
        print(f"  Text length: {len(dolma_document.get('text', ''))} chars")
        print(f"  Pages: {len(dolma_document.get('attributes', []))} pages")

    return dolma_document


async def main():
    parser = argparse.ArgumentParser(description="Client for Modal-deployed olmOCR API")
    parser.add_argument("--url", required=True, help="Modal API URL")
    parser.add_argument("--file", help="Local PDF file to convert")
    parser.add_argument("--pdf-url", help="URL of PDF to convert")
    parser.add_argument("--output", "-o", help="Output JSON file path")
    parser.add_argument("--api-key", help="API key (or set OLMOCR_API_KEY env var)")
    parser.add_argument("--stream", action="store_true", help="Use streaming API for real-time progress")
    parser.add_argument("--parallel-batch-size", type=int, default=4, help="Number of pages per batch for streaming (default: 4)")
    parser.add_argument("--health", action="store_true", help="Check API health")
    parser.add_argument("--config", action="store_true", help="Get API configuration")

    args = parser.parse_args()

    # Normalize API URL
    api_url = args.url.rstrip("/")

    # Get API key from args or environment
    api_key = args.api_key or os.environ.get("OLMOCR_API_KEY")

    if args.health:
        print("Checking health...")
        health = await check_health(api_url)
        print(json.dumps(health, indent=2))
        return

    if args.config:
        print("Getting configuration...")
        config = await get_config(api_url, api_key)
        print(json.dumps(config, indent=2))
        return

    if args.file:
        if args.stream:
            await convert_local_file_stream(api_url, args.file, args.output, api_key, args.parallel_batch_size)
        else:
            await convert_local_file(api_url, args.file, args.output, api_key)
    elif args.pdf_url:
        if args.stream:
            await convert_from_url_stream(api_url, args.pdf_url, args.output, api_key, args.parallel_batch_size)
        else:
            await convert_from_url(api_url, args.pdf_url, args.output, api_key)
    else:
        parser.error("Must provide either --file or --pdf-url")


if __name__ == "__main__":
    asyncio.run(main())
