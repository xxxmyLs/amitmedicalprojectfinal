# SCRAPER — run this first on port 5000
# PS ENV: python -m venv medenv && .\medenv\Scripts\activate
# pip install flask pymongo requests beautifulsoup4
# Then: python _scrape_amitmedicalassistantproject26.py
# Trigger: POST http://localhost:5000/scrape

import time
import requests
from bs4 import BeautifulSoup
from pymongo import MongoClient
from flask import Flask, jsonify

app = Flask(__name__)
client = MongoClient('mongodb://localhost:27017/')
db = client['MedAI']
conditions_col = db['Conditions']


def scrape_nhs_inform():
    base_url = "https://www.nhsinform.scot/illnesses-and-conditions/a-to-z/"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    response = requests.get(base_url, headers=headers, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, 'html.parser')

    links = [a['href'] for a in soup.select('.module__title a')]
    if not links:
        links = [a['href'] for a in soup.select('a[href*="/illnesses-and-conditions/"]')
                 if a['href'] != "/illnesses-and-conditions/a-to-z/"]
    if not links:
        print("No condition links found — page structure may have changed again.")
        return

    seen = set()
    unique_links = []
    for link in links:
        if link not in seen:
            seen.add(link)
            unique_links.append(link)

    print(f"Found {len(unique_links)} conditions. Starting scrape...")
    saved = 0
    failed = 0

    for link in unique_links:
        full_url = link if link.startswith("http") else f"https://www.nhsinform.scot{link}"

        try:
            page = requests.get(full_url, headers=headers, timeout=10)
            page.raise_for_status()
        except requests.RequestException as e:
            print(f"  [SKIP] Failed to fetch {full_url}: {e}")
            failed += 1
            continue

        c_soup = BeautifulSoup(page.content, 'html.parser')
        time.sleep(0.5)  # ethical scraping delay

        h1 = c_soup.find('h1')
        if not h1:
            print(f"  [SKIP] No <h1> at {full_url}")
            failed += 1
            continue

        condition_name = h1.text.strip()
        symptoms_text = extract_section(c_soup, "Symptoms")

        if symptoms_text == "Not specified":
            print(f"  [SKIP] No symptoms section: {condition_name}")
            continue

        condition_data = {
            "condition": condition_name,
            "symptoms": symptoms_text,
            "causes": extract_section(c_soup, "Causes"),
            "warnings": extract_section(c_soup, "When to seek urgent medical advice"),
            "recommendations": extract_section(c_soup, "Treatment"),
            "url": full_url
        }

        conditions_col.update_one(
            {"condition": condition_data["condition"]},
            {"$set": condition_data},
            upsert=True
        )
        print(f"  [OK] Saved: {condition_name}")
        saved += 1

    print(f"\nScraping complete. Saved: {saved} | Failed/Skipped: {failed}")


def extract_section(soup, heading_text):
    """Extract all paragraph text under a given h2 heading."""
    section = soup.find(
        lambda tag: tag.name in ("h2", "h3") and heading_text.lower() in tag.text.lower()
    )
    if section:
        paragraphs = []
        for sib in section.find_next_siblings():
            if sib.name in ("h2", "h3"):
                break
            text = sib.get_text(separator=" ", strip=True)
            if text:
                paragraphs.append(text)
        result = " ".join(paragraphs).strip()
        return result if result else "Not specified"
    return "Not specified"


@app.route('/scrape', methods=['POST'])
def trigger_scrape():
    try:
        scrape_nhs_inform()
        count = conditions_col.count_documents({})
        return jsonify({
            "status": "Scraping completed successfully.",
            "total_conditions_in_db": count
        })
    except Exception as e:
        return jsonify({"status": "Scraping failed.", "error": str(e)}), 500


@app.route('/status', methods=['GET'])
def status():
    count = conditions_col.count_documents({})
    with_symptoms = conditions_col.count_documents({"symptoms": {"$ne": "Not specified"}})
    return jsonify({
        "db": "MedAI",
        "collection": "Conditions",
        "total_conditions": count,
        "conditions_with_symptoms": with_symptoms
    })


if __name__ == '__main__':
    print("Scraper running on http://localhost:5000")
    print("POST /scrape  — trigger scrape")
    print("GET  /status  — check DB counts")
    app.run(port=5000, debug=False)
