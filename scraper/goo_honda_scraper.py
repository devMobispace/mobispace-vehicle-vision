#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, time, csv, pathlib, requests
from urllib.parse import urlparse, urlsplit, urlunsplit
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import NoSuchElementException

BASE_URL = "https://www.goo-net.com/usedcar/brand-HONDA/"
WAIT_SEC = 20
SMALL_DELAY = 0.2
BIG_DELAY = 0.6

OUT_ROOT = pathlib.Path("goo_honda_dataset")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# webdriver
def new_driver(headless=False):
    opts = webdriver.ChromeOptions()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--start-maximized")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--lang=ja-JP")
    d = webdriver.Chrome(options=opts)
    d.set_page_load_timeout(120)
    return d

def wait(drv):  # shorthand
    return WebDriverWait(drv, WAIT_SEC)

def open_new_tab_and_switch(drv, url):
    drv.execute_script("window.open(arguments[0]);", url)
    wait(drv).until(lambda d: len(d.window_handles) >= 2)
    drv.switch_to.window(drv.window_handles[-1])

def close_current_and_switch_back(drv):
    cur = drv.current_window_handle
    drv.close()
    remaining = [h for h in drv.window_handles if h != cur]
    drv.switch_to.window(remaining[-1])

# helpers
def _safe_text(el):
    try:
        return (el.get_attribute("title") or el.text or "").strip()
    except Exception:
        return ""

def _try_click_any_banners(driver):
    # cookie / consent banners etc.
    candidates = [
        "//button[contains(.,'同意') or contains(.,'OK') or contains(.,'閉じる')]",
        "//*[@id='js-gdpr-accept' or @id='gdpr-accept']",
        "//div[contains(@class,'cookie') or contains(@class,'consent')]//button",
    ]
    for xp in candidates:
        for el in driver.find_elements(By.XPATH, xp):
            try:
                if el.is_displayed():
                    el.click()
                    time.sleep(0.2)
            except Exception:
                pass

def text_clean(s):
    return re.sub(r"\s+", " ", (s or "").strip())

# 人気車 models
def get_popular_model_links(driver):
    """
    Robustly collect 人気車 model links: /usedcar/brand-HONDA/car-...
    """
    _try_click_any_banners(driver)
    driver.execute_script("window.scrollTo(0, 200);")
    time.sleep(0.2)

    section_links = []
    heading_xps = [
        "//*[self::h1 or self::h2 or self::h3][contains(normalize-space(.),'人気車')]",
        "//p[contains(normalize-space(.),'人気車')]",
        "//section[.//*[contains(normalize-space(.),'人気車')]]",
    ]
    for hx in heading_xps:
        try:
            hdr = driver.find_element(By.XPATH, hx)
            containers = [
                hdr.find_element(By.XPATH, "./.."),
                hdr.find_element(By.XPATH, "./following::*[1]"),
            ]
            for cont in containers:
                for a in cont.find_elements(By.XPATH, ".//a[contains(@href,'/usedcar/brand-HONDA/car-')]"):
                    if a.is_displayed():
                        name = _safe_text(a)
                        href = a.get_attribute("href") or ""
                        if name and href:
                            section_links.append((name, href))
        except NoSuchElementException:
            continue
        except Exception:
            pass

    if not section_links:
        anchors = driver.find_elements(By.XPATH, "//a[contains(@href,'/usedcar/brand-HONDA/car-')]")
        for a in anchors:
            if not a.is_displayed():
                continue
            name = _safe_text(a)
            href = a.get_attribute("href") or ""
            if name and href and "一覧" not in name and "view" not in name.lower():
                section_links.append((name, href))

    seen, out = set(), []
    for name, href in section_links:
        if href not in seen:
            out.append((name, href)); seen.add(href)

    if not out:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(0.4)
        return get_popular_model_links(driver)
    return out

# listings on page 1
def _normalize_listing_url(u: str) -> str:
    """
    Strip URL fragment (#...) and drop meaningless anchors like '#rd'.
    Keep only the canonical listing URL.
    """
    sp = urlsplit(u)
    # remove fragment
    sp = sp._replace(fragment="")
    # some pages add query-less duplicates; keep as-is otherwise
    return urlunsplit(sp)

def get_first_page_listing_urls(driver):
    """
    Collect unique listing URLs on model page 1.
    """
    wait(driver).until(EC.presence_of_element_located((By.XPATH, "//a[contains(@href,'/usedcar/spread/')]")))
    anchors = driver.find_elements(By.XPATH, "//a[contains(@href,'/usedcar/spread/')]")
    urls = []
    for a in anchors:
        href = a.get_attribute("href") or ""
        if "/usedcar/spread/" in href:
            urls.append(_normalize_listing_url(href))
    # dedupe preserving order
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            out.append(u); seen.add(u)
    return out

# listing page scrape
YEAR_PAT = re.compile(r"(19|20)\d{2}")

def extract_year(driver):
    try:
        node = driver.find_element(By.XPATH, "//*[contains(.,'年式')]")
        m = YEAR_PAT.search(node.text)
        if m: return m.group(0)
    except Exception:
        pass
    # fallback
    try:
        t = driver.find_element(By.XPATH, "//*").text
        m = YEAR_PAT.search(t)
        if m: return m.group(0)
    except Exception:
        pass
    return "YYYY"

def is_video_slide(img_el):
    try:
        par = img_el.find_element(By.XPATH, "./ancestor::div[contains(@class,'item')][1]")
        if "video" in (par.get_attribute("class") or "").lower():
            return True
    except Exception:
        pass
    src = (img_el.get_attribute("src") or "") + " " + (img_el.get_attribute("data-lazy") or "")
    return (".mp4" in src) or ("motion/" in src)

def to_fullsize(url):
    if not url: return ""
    if "nophoto" in url: return ""
    if url.endswith(".png"): return ""  # warranty/infographic PNGs
    # upgrade /P/ -> /J/ when present
    parts = url.split("/")
    try:
        i = parts.index("P")
        parts[i] = "J"
        return "/".join(parts)
    except ValueError:
        return url

def collect_gallery_image_urls(driver):
    urls = []
    img_nodes = driver.find_elements(By.XPATH, "//div[contains(@class,'wrap-slick')]//img")
    if not img_nodes:
        img_nodes = driver.find_elements(By.TAG_NAME, "img")
    for img in img_nodes:
        if is_video_slide(img):
            continue
        src = img.get_attribute("data-lazy") or img.get_attribute("src") or ""
        if not src: 
            continue
        if ".jpg" in src and ("goo-net.com" in urlparse(src).netloc):
            u = to_fullsize(src)
            if u:
                urls.append(u)
    seen, final = set(), []
    for u in urls:
        if u not in seen:
            final.append(u); seen.add(u)
    return final

# download
def download_image(url, out_path):
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        out_path.write_bytes(r.content)
        return True
    except Exception:
        return False

def save_gallery(model_name, year, listing_idx, urls):
    safe_model = re.sub(r"[\\/:*?\"<>|]", "_", model_name)
    base = OUT_ROOT / f"{safe_model}_{year}"
    sub = base / f"{listing_idx:03d}"       # <-- per-listing subfolder
    sub.mkdir(parents=True, exist_ok=True)
    ok = 0
    for i, u in enumerate(urls, 1):
        if download_image(u, sub / f"{i:03d}.jpg"):
            ok += 1
        time.sleep(0.03)  # be polite
    return sub, ok

# main
def run(headless=False):
    driver = new_driver(headless=headless)
    csv_path = OUT_ROOT / "honda_popular_listings.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["model", "year", "listing_idx", "listing_url", "num_images", "folder"])

        driver.get(BASE_URL)
        wait(driver).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        time.sleep(0.8)
        driver.save_screenshot(str(OUT_ROOT / "brand_page_loaded.png"))

        models = get_popular_model_links(driver)
        print(f"人気車 models found: {len(models)}")

        brand_tab = driver.current_window_handle

        for model_name, model_url in models:
            print(f"\n=== Model: {model_name} ===")
            open_new_tab_and_switch(driver, model_url)
            time.sleep(SMALL_DELAY)

            try:
                listing_urls = get_first_page_listing_urls(driver)
            except Exception as e:
                print(f"  Could not read listings for {model_name}: {e}")
                close_current_and_switch_back(driver)
                continue

            print(f"  Listings on page 1: {len(listing_urls)}")

            for idx, listing_url in enumerate(listing_urls, 1):
                print(f"   [{idx}/{len(listing_urls)}] {listing_url}")
                open_new_tab_and_switch(driver, listing_url)
                try:
                    wait(driver).until(
                        EC.presence_of_element_located(
                            (By.XPATH, "//div[contains(@class,'wrap-slick')] | //img")
                        )
                    )
                    time.sleep(SMALL_DELAY)
                    year = extract_year(driver)
                    urls = collect_gallery_image_urls(driver)
                    folder, n_ok = save_gallery(model_name, year, idx, urls)
                    writer.writerow([model_name, year, idx, listing_url, n_ok, str(folder)])
                    fcsv.flush()
                    print(f"      -> {n_ok} images saved → {folder}")
                except Exception as e:
                    print(f"      !! scrape failed: {e}")
                finally:
                    close_current_and_switch_back(driver)  # back to model tab
                    time.sleep(SMALL_DELAY)

            close_current_and_switch_back(driver)  # back to brand page
            time.sleep(SMALL_DELAY)

    print(f"\nAll done. CSV → {csv_path}")
    driver.quit()

if __name__ == "__main__":
    run(headless=False)  # set True to run headless
