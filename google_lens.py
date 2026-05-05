"""
google_lens.py
──────────────
Automates Google Lens using Playwright to find exact image matches,
extract top 5 results, and summarize them using OpenAI GPT-4.1.

Supports
--------
  - Local image file path   → "face_crop.jpg"
  - Remote image URL        → "https://example.com/photo.jpg"

Usage
-----
  python google_lens.py face_crop.jpg
  python google_lens.py "https://example.com/photo.jpg"
  python google_lens.py face_crop.jpg --debug    # keeps browser visible
"""

import re
import sys
import time
import asyncio
import argparse
import tempfile
import requests
from pathlib import Path
from dotenv import load_dotenv
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout

load_dotenv()


# ── Config ────────────────────────────────────────────────────────────────────

GOOGLE_LENS_URL  = "https://lens.google.com/"
TOP_N            = 5
OPENAI_MODEL     = "gpt-4.1"

# Realistic browser fingerprint — reduces bot detection
VIEWPORT   = {"width": 1280, "height": 800}
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def run(image_input: str, debug: bool = False) -> dict:
    """
    Full pipeline:
      image/url → Google Lens → top 5 exact matches → Claude summary
    """

    # Resolve to a local file path
    image_path = await _resolve_image(image_input)
    print(f"[1] Image ready: {image_path}")

    # Use a modern user agent and common resolution to avoid mobile redirects or bot detection
    # Run Playwright
    print(f"[2] Opening Google Lens...")
    results = await _google_lens_search(image_path, headless=not debug)

    if not results:
        print("    No results found.")
        return {}

    print(f"\n[3] Top {len(results)} matches:")
    for i, r in enumerate(results, 1):
        print(f"    {i}. {r['title']}")
        print(f"       {r['url']}")
        if r.get("snippet"):
            print(f"       {r['snippet'][:80]}...")

    # Summarize with GPT-4.1
    print(f"\n[4] Summarizing with GPT-4.1...")
    summary = await _summarize(results, image_input)
    print(f"\n{'='*55}")
    print(summary)
    print(f"{'='*55}\n")

    return {"results": results, "summary": summary}


# ── Google Lens Playwright automation ─────────────────────────────────────────

async def _google_lens_search(image_path: str, headless: bool = True) -> list[dict]:
    """
    Automate Google Lens:
      1. Navigate to lens.google.com
      2. Click the camera icon → upload image
      3. Wait for results to load
      4. Extract top 5 exact match cards
    """
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=headless,
            args=[
                "--no-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
            ]
        )

        context = await browser.new_context(
            viewport=VIEWPORT,
            user_agent=USER_AGENT,
            locale="en-US",
            timezone_id="America/New_York",
        )

        # Hide webdriver flag to avoid bot detection
        await context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        )

        page = await context.new_page()

        try:
            results = await _do_lens_search(page, image_path)
        finally:
            await browser.close()

        return results


async def _do_lens_search(page, image_path: str) -> list[dict]:
    """Core Lens automation steps."""

    # ── Step 1: Navigate to Google Lens ───────────────────────────────────
    await page.goto(GOOGLE_LENS_URL, wait_until="domcontentloaded", timeout=30000)
    await _random_delay(1.5, 2.5)

    # ── Step 2 & 3: Upload the image ──────────────────────────────────────
    upload_done = False

    # Attempt 1: Button-click + File Chooser (Most "Human-like")
    print("    Attempt 1: Button-click + File Chooser...")
    upload_btn_selectors = [
        'span.DV7the.RiECff', 
        '[role="button"]:has-text("upload a file")',
        '[aria-label*="upload" i]',
        '[jsname="IG87nd"]',
    ]
    for sel in upload_btn_selectors:
        try:
            async with page.expect_file_chooser(timeout=3000) as fc_info:
                await page.click(sel, timeout=2000)
            file_chooser = await fc_info.value
            await file_chooser.set_files(image_path)
            print(f"    Selected file via chooser ({sel})")
            upload_done = True
            break
        except Exception:
            continue

    # Attempt 2: Drag and Drop (User requested)
    if not upload_done:
        print("    Attempt 2: Drag-and-Drop...")
        try:
            await _drag_drop_upload(page, image_path)
            # Check if navigation starts
            try:
                await page.wait_for_url(re.compile(r".*search\?p=.*"), timeout=3000)
                print("    Drag-drop triggered navigation")
                upload_done = True
            except:
                print("    Drag-drop didn't trigger navigation immediately")
        except Exception as e:
            print(f"    Drag-drop error: {e}")

    # Attempt 3: Direct set_input_files + Event Dispatch
    if not upload_done:
        print("    Attempt 3: Direct input + event dispatch...")
        upload_input_selector = 'input[type="file"][jsname="reY8e"], input[type="file"]'
        try:
            await page.evaluate("""
                (selector) => {
                    const el = document.querySelector(selector);
                    if (el) {
                        el.style.display = 'block';
                        el.style.opacity = '1';
                    }
                }
            """, upload_input_selector)
            await page.set_input_files(upload_input_selector, image_path, timeout=5000)
            await page.evaluate("""
                (selector) => {
                    const el = document.querySelector(selector);
                    if (el) {
                        el.dispatchEvent(new Event('change', { bubbles: true }));
                        el.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                }
            """, upload_input_selector)
            print("    Set files directly and dispatched events")
            upload_done = True
        except Exception:
            pass

    if not upload_done:
        raise RuntimeError(f"All upload methods failed for: {image_path}")

    # ── Step 4: Wait for results ────────────────────────────────────────────
    print("    Waiting for results...")
    await _wait_for_results(page)

    # ── Step 5: Click "Find image source" / "Exact matches" if present ─────
    await _click_exact_matches_tab(page)

    # ── Step 6: Extract result cards ────────────────────────────────────────
    results = await _extract_results(page)
    return results[:TOP_N]


async def _wait_for_results(page):
    """Wait for Lens results to appear — looks for unique results-page indicators."""
    result_detectors = [
        # Reliable headers/chips that only appear AFTER upload
        '[aria-label*="visual match" i]',
        '[jsname="V9m6ed"]',      # Visual match results container
        '.G19S9d',                # Modern result card
        '.vS779c',                # Modern card variant
        '.ngTNl',                 # Latest result class (mid-2025)
        '.ggLgoc',                # Latest result class (mid-2025)
        'text="Visual matches"',
        '[role="tab"][aria-selected="true"]:has-text("source")',
    ]

    # First, wait for a URL change OR one of the detectors
    print("    Monitoring for results page transition...")
    for _ in range(30): # 15s max
        if "/search?" in page.url and "p=" in page.url:
            break
        for sel in result_detectors:
            try:
                if await page.locator(sel).first.is_visible(timeout=500):
                    print(f"    Results detected via selector: {sel}")
                    return
            except:
                continue
        await asyncio.sleep(0.5)

    print("    Wait complete. Final check for result elements...")
    for sel in result_detectors:
        try:
            await page.wait_for_selector(sel, timeout=2000)
            print(f"    Results loaded (selector: {sel})")
            await _random_delay(1.5, 2.5)
            return
        except PlaywrightTimeout:
            continue

    print("    Timeout waiting for specific results indicator — extracting fallback view")


async def _click_exact_matches_tab(page):
    """
    Attempt to click 'Exact matches' or 'Find image source' chips.
    Falls back to 'Visual matches' if 'Exact matches' is empty or not found.
    """
    exact_selectors = [
        ':text-is("Exact matches")',
        ':text-is("Find image source")',
        ':text("Exact match")',
        ':text("Web")',
        '[role="tab"]:has-text("source")',
    ]

    found_exact = False
    for sel in exact_selectors:
        try:
            tab = page.locator(sel).first
            if await tab.is_visible(timeout=2000):
                await tab.click()
                print(f"    Selected tab: {sel}")
                found_exact = True
                break
        except:
            continue
    
    # If we found and clicked 'Exact matches', check if it's empty
    if found_exact:
        await _random_delay(2.5, 4.0) # Wait for cards
        
        # Check for 'No results' message
        is_empty = False
        for msg in ["No exact matches found", "The image is unique"]:
            if await page.get_by_text(msg).count() > 0:
                is_empty = True
                break
        
        if is_empty:
            print("    'Exact matches' returned no results — falling back to 'Visual matches'")
        else:
            # We have results or we are unsure, stay here
            return

    # Fallback to Visual matches if we got here (either no exact tab or exact tab was empty)
    fallback_selectors = [
        ':text-is("Visual matches")',
        ':text-is("Visual search")',
        '[role="tab"]:has-text("Visual")',
    ]
    for fsel in fallback_selectors:
        try:
            ftab = page.locator(fsel).first
            if await ftab.is_visible(timeout=2000):
                await ftab.click()
                print(f"    Switched back to: {fsel}")
                await _random_delay(3.0, 5.0) # Wait for fallback results
                return
        except:
            continue

    print("    Could not find specific tab — extracting from current view")


async def _extract_results(page) -> list[dict]:
    """
    Extract result cards from the Lens results page.
    Tries multiple selector strategies since Google's DOM changes frequently.
    """
    results = []
    seen_urls = set()

    # Strategy A: Lens-specific + standard web result cards
    # Classes are ordered from most-specific (Lens 2024-25) to generic.
    card_selectors = [
        ".ngTNl",               # Latest result class (mid-2025)
        ".ggLgoc",              # Latest result class
        ".G19S9d",              # 2025 variant
        ".vS779c",              # 2025 variant
        ".R0aByb",              # Lens web-result card (2024+)
        ".cHaqb",               # Lens result item
        ".GNlvCc",              # Lens result container
        ".srKDX",               # Lens result title row
        ".egMi0c",              # Lens card variant
        ".g",                   # standard Google Search result
        ".Vd9M6",               # older Lens card
        ".yuRUbf",              # title-link wrapper
        "[data-sokoban-container]",
    ]

    for card_sel in card_selectors:
        cards = await page.locator(card_sel).all()
        if cards:
            print(f"    Extracting from {len(cards)} elements ({card_sel})")
            for card in cards:
                result = await _parse_card(card)
                if result and result["url"] not in seen_urls:
                    seen_urls.add(result["url"])
                    results.append(result)
                if len(results) >= TOP_N:
                    break
            if results:
                break

    # Strategy B: anchors that contain a heading or modern card class
    if not results:
        print("    Following Strategy B: anchor+heading extraction...")
        # Only anchors that wrap a heading-like element are likely result links
        anchors = await page.locator("a[href]:has(h3), a[href]:has(.srKDX), a[href]:has(.ngTNl)").all()
        for a in anchors:
            href = await a.get_attribute("href")
            if not href or not href.startswith("http") or _is_google_url(href):
                continue
            try:
                # Use first line of text as title
                title = (await a.inner_text()).strip().split('\n')[0]
            except Exception:
                title = _extract_domain(href)
            
            if title and href not in seen_urls:
                seen_urls.add(href)
                results.append({
                    "title":   title[:120],
                    "url":     href,
                    "snippet": "",
                    "source":  _extract_domain(href),
                })
            if len(results) >= TOP_N:
                break

    # Strategy C: all external anchors (last resort)
    if not results:
        print("    Last-resort: all external anchors...")
        anchors = await page.locator("a[href]").all()
        for a in anchors:
            href = await a.get_attribute("href")
            if not href: continue
            
            # Resolve relative URLs
            if href.startswith("/"):
                from urllib.parse import urljoin
                href = urljoin(page.url, href)

            if not href.startswith("http") or _is_google_url(href):
                continue
            
            try:
                title = (await a.inner_text()).strip() or _extract_domain(href)
            except:
                title = _extract_domain(href)
            
            if href not in seen_urls:
                seen_urls.add(href)
                results.append({
                    "title":   title[:120],
                    "url":     href,
                    "snippet": "",
                    "source":  _extract_domain(href),
                })
            if len(results) >= TOP_N:
                break

    return results


async def _parse_card(card) -> dict | None:
    """Parse a single result card into a structured dict."""
    try:
        # 1. Detect URL (check if card itself is an <a>, otherwise find a child <a>)
        href = await card.get_attribute("href")
        if not href:
            try:
                href = await card.locator("a[href]").first.get_attribute("href", timeout=500)
            except:
                href = ""

        if not href or not href.startswith("http") or _is_google_url(href):
            return None

        # 2. Detect Title
        title = ""
        try:
            # Try specific heading tags or known modern classes identified by subagent
            title_el = card.locator("h3, .srKDX, .ngTNl, .ggLgoc, div[role='heading']").first
            title = await title_el.inner_text(timeout=500)
        except:
            pass

        if not title:
            # Fallback: get first non-empty line of text from the whole card
            card_text = (await card.inner_text()).strip()
            if card_text:
                lines = [l.strip() for l in card_text.split('\n') if l.strip()]
                title = lines[0] if lines else _extract_domain(href)
            else:
                title = _extract_domain(href)

        # 3. Snippet detection
        snippet = ""
        for snippet_sel in [".VwiC3b", ".s3v9rd", ".st", "[data-snf]"]:
            try:
                snippet = await card.locator(snippet_sel).first.inner_text(timeout=500)
                if snippet: break
            except:
                continue

        return {
            "title":   title.strip()[:120] or href,
            "url":     href,
            "snippet": snippet.strip()[:300],
            "source":  _extract_domain(href),
        }
    except Exception:
        return None


async def _drag_drop_upload(page, image_path: str):
    """Fallback: simulate drag and drop of image file onto the page."""
    image_bytes = Path(image_path).read_bytes()
    import base64
    b64 = base64.b64encode(image_bytes).decode()

    # The drop zone is usually [jsname="G6S98"] or document.body as absolute fallback
    await page.evaluate(f"""
        (fileB64) => {{
            const byteChars = atob(fileB64);
            const byteArr = new Uint8Array(byteChars.length);
            for (let i = 0; i < byteChars.length; i++) byteArr[i] = byteChars.charCodeAt(i);
            const file = new File([byteArr], "image.jpg", {{type: "image/jpeg"}});
            
            const dt = new DataTransfer();
            dt.items.add(file);
            
            // Target the specific Lens drop zone or body
            const dropZone = document.querySelector('[jsname="G6S98"]') || 
                           document.querySelector('.nDcEnd') || 
                           document.body;
            
            const dragOverEvent = new DragEvent('dragover', {{dataTransfer: dt, bubbles: true, cancelable: true}});
            dropZone.dispatchEvent(dragOverEvent);
            
            const dropEvent = new DragEvent('drop', {{dataTransfer: dt, bubbles: true, cancelable: true}});
            dropZone.dispatchEvent(dropEvent);
        }}
    """, b64)
    await _random_delay(3.0, 4.0) # Wait for processing to start


# ── Summarizer ────────────────────────────────────────────────────────────────

async def _summarize(results: list[dict], original_query: str) -> str:
    """
    Send the top 5 results to GPT-4.1 to identify the subject,
    then fetch Wikipedia details and format as a structured Wikipedia-like article.
    """
    try:
        import openai
        client = openai.OpenAI()
    except ImportError:
        return _fallback_summary(results)

    results_text = "\n\n".join([
        f"{i}. {r['title']}\n   URL: {r['url']}\n   {r['snippet']}"
        for i, r in enumerate(results, 1)
    ])

    # Step 1: Identify the exact subject
    identify_prompt = f"""Based on these exact Google Lens matches:
{results_text}

Who or what is exactly the primary subject? If it is a specific person, place, or notable entity, output ONLY their exact name (the closest Wikipedia article title) in plain text.
If you cannot identify a specific notable subject, output exactly the word NONE."""

    try:
        response_id = client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=100,
            messages=[{"role": "user", "content": identify_prompt}]
        )
        subject_name = response_id.choices[0].message.content.strip()
    except Exception as e:
        print(f"    OpenAI API error during identification: {e}")
        return _fallback_summary(results)

    # Step 2: Fetch Wikipedia extract if subject found
    wikipedia_text = ""
    wikipedia_url = ""
    
    if subject_name.upper() not in ("NONE", "UNKNOWN"):
        search_url = "https://en.wikipedia.org/w/api.php"
        headers = {"User-Agent": "GoogleLensAutomationBot/1.0 (contact: user@example.com)"}
        try:
            # Search for the exact Wikipedia title
            search_params = {"action": "query", "list": "search", "srsearch": subject_name, "format": "json", "utf8": 1}
            r_search = requests.get(search_url, params=search_params, headers=headers, timeout=5)
            r_search.raise_for_status()
            search_data = r_search.json()
            
            if search_data.get("query", {}).get("search"):
                top_title = search_data["query"]["search"][0]["title"]
                
                # Fetch extract
                extract_params = {"action": "query", "prop": "extracts", "titles": top_title, "format": "json", "explaintext": 1}
                r_extract = requests.get(search_url, params=extract_params, headers=headers, timeout=5)
                r_extract.raise_for_status()
                extract_data = r_extract.json()
                pages = extract_data.get("query", {}).get("pages", {})
                
                for page_id, page_info in pages.items():
                    if "extract" in page_info:
                        # Limit text
                        wikipedia_text = page_info["extract"][:4000]
                        wiki_path = top_title.replace(' ', '_')
                        wikipedia_url = f"https://en.wikipedia.org/wiki/{wiki_path}"
                        break
        except Exception as e:
            print(f"    Wikipedia API error: {e}")

    # Step 3: Generate the final structured Wikipedia-like summary
    if wikipedia_text:
        final_prompt = f"""I searched Google Lens with an image and got these top exact matches:
{results_text}

The subject was identified as {subject_name}. Here is their Wikipedia extract:
{wikipedia_text}

Synthesize this into a structured summary that looks EXACTLY like a Wikipedia article.
Include:
# {subject_name}
- A concise introductory summary paragraph.
- Relevant subheadings (e.g. ## Early Life, ## Career, ## Legacy, etc.) based on the Wikipedia text.
- Be factual and well-structured.
"""
    else:
        final_prompt = f"""I searched Google Lens and got these matches:
{results_text}

Based on these results:
1. Who or what is most likely shown?
2. Give a 2-3 sentence summary.
3. List top references.

Format your response exactly with Markdown headings (e.g., # Subject Name, ## Summary, ## Sources)."""

    try:
        response_final = client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=1500,
            messages=[{"role": "user", "content": final_prompt}]
        )
        final_summary = response_final.choices[0].message.content.strip()
        
        if wikipedia_url and wikipedia_text:
            final_summary += f"\n\n*Read more on Wikipedia: [{wikipedia_url}]({wikipedia_url})*"
            
        return final_summary
    except Exception as e:
        print(f"    OpenAI API error during summarization: {e}")
        return _fallback_summary(results)


def _fallback_summary(results: list[dict]) -> str:
    """Simple fallback summary if Claude API is unavailable."""
    if not results:
        return "No results found."

    titles = [r["title"] for r in results if r.get("title")]
    sources = [r["source"] for r in results if r.get("source")]

    return (
        f"Top {len(results)} matches found.\n"
        f"Titles: {' | '.join(titles[:3])}\n"
        f"Sources: {', '.join(set(sources[:5]))}"
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _resolve_image(image_input: str) -> str:
    """Resolve image input to a local file path."""
    if image_input.startswith(("http://", "https://")):
        print(f"    Downloading image from URL...")
        resp = requests.get(image_input, timeout=15)
        resp.raise_for_status()
        tmp = tempfile.mktemp(suffix=".jpg")
        Path(tmp).write_bytes(resp.content)
        return tmp

    path = Path(image_input)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_input}")

    return str(path.resolve())


def _extract_domain(url: str) -> str:
    match = re.search(r"https?://(?:www\.)?([^/]+)", url)
    return match.group(1) if match else url


_GOOGLE_DOMAINS = (
    "google.", "gstatic.", "googleapis.", "ggpht.",
    "googleusercontent.", "ytimg.", "youtube.",
)

def _is_google_url(url: str) -> bool:
    """Return True if the URL belongs to Google's own infrastructure, but allow redirects."""
    lower = url.lower()
    # Allow result redirects, but skip internal /search chips
    if "/url?" in lower:
        return False
    return any(d in lower for d in _GOOGLE_DOMAINS)


async def _random_delay(min_s: float, max_s: float):
    """Add a human-like random delay to avoid bot detection."""
    import random
    await asyncio.sleep(random.uniform(min_s, max_s))


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Search Google Lens and summarize top 5 exact matches"
    )
    parser.add_argument("image", help="Local image path or image URL")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show browser window (non-headless mode)"
    )
    args = parser.parse_args()

    asyncio.run(run(args.image, debug=args.debug))