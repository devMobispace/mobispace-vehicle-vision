#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re, time, csv, pathlib, requests
from urllib.parse import urlsplit, urlunsplit, urlparse

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# -----------------------------------------
# Config
# -----------------------------------------
BASE_URL   = "https://www.goo-net.com/usedcar/brand-HONDA/"
WAIT_SEC   = 20
SMALL_DELAY= 0.25
OUT_ROOT   = pathlib.Path("goo_honda_dataset")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# WebDriver helpers
# -----------------------------------------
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

def wait(drv): return WebDriverWait(drv, WAIT_SEC)

def open_tab(drv, url):
    drv.execute_script("window.open(arguments[0]);", url)
    wait(drv).until(lambda d: len(d.window_handles) >= 2)
    drv.switch_to.window(drv.window_handles[-1])

def close_tab_and_back(drv):
    cur = drv.current_window_handle
    drv.close()
    rest = [h for h in drv.window_handles if h != cur]
    drv.switch_to.window(rest[-1])

# -----------------------------------------
# Page/utils
# -----------------------------------------
def _safe_text(el):
    try:
        return (el.get_attribute("title") or el.text or "").strip()
    except Exception:
        return ""

def _try_dismiss_banners(driver):
    xps = [
        "//button[contains(.,'同意') or contains(.,'OK') or contains(.,'閉じる')]",
        "//*[@id='js-gdpr-accept' or @id='gdpr-accept']",
        "//div[contains(@class,'cookie') or contains(@class,'consent')]//button",
    ]
    for xp in xps:
        for el in driver.find_elements(By.XPATH, xp):
            try:
                if el.is_displayed():
                    el.click(); time.sleep(0.2)
            except Exception:
                pass

def _normalize_listing_url(u: str) -> str:
    sp = urlsplit(u)
    sp = sp._replace(fragment="")
    return urlunsplit(sp)

def get_popular_model_links(driver):
    _try_dismiss_banners(driver)
    driver.execute_script("window.scrollTo(0, 200);")
    time.sleep(0.2)

    links = []
    # “人気車” area first
    candidates = [
        "//*[self::h1 or self::h2 or self::h3][contains(normalize-space(.),'人気車')]",
        "//p[contains(normalize-space(.),'人気車')]",
        "//section[.//*[contains(normalize-space(.),'人気車')]]",
    ]
    for hx in candidates:
        try:
            hdr = driver.find_element(By.XPATH, hx)
            containers = [hdr.find_element(By.XPATH, "./.."),
                          hdr.find_element(By.XPATH, "./following::*[1]")]
            for cont in containers:
                for a in cont.find_elements(By.XPATH, ".//a[contains(@href,'/usedcar/brand-HONDA/car-')]"):
                    if a.is_displayed():
                        name = _safe_text(a)
                        href = a.get_attribute("href") or ""
                        if name and href:
                            links.append((name, href))
        except Exception:
            pass

    if not links:
        for a in driver.find_elements(By.XPATH, "//a[contains(@href,'/usedcar/brand-HONDA/car-')]"):
            if not a.is_displayed(): continue
            name = _safe_text(a)
            href = a.get_attribute("href") or ""
            if name and href and "一覧" not in name:
                links.append((name, href))

    seen, out = set(), []
    for name, href in links:
        if href not in seen:
            out.append((name, href)); seen.add(href)
    return out

def get_first_page_listing_urls(driver):
    wait(driver).until(EC.presence_of_element_located((By.XPATH, "//a[contains(@href,'/usedcar/spread/')]")))
    urls = []
    for a in driver.find_elements(By.XPATH, "//a[contains(@href,'/usedcar/spread/')]"):
        href = a.get_attribute("href") or ""
        if "/usedcar/spread/" in href:
            urls.append(_normalize_listing_url(href))
    seen, out = set(), []
    for u in urls:
        if u and u not in seen:
            out.append(u); seen.add(u)
    return out

YEAR_PAT = re.compile(r"(19|20)\d{2}")

def extract_year(driver) -> str:
    xpaths = [
        "//th[contains(.,'年式')]/following-sibling::td[1]",
        "//tr[./th[contains(.,'年式')]]/td[1]",
        "//*[contains(.,'年式')]",
    ]
    for xp in xpaths:
        try:
            el = driver.find_element(By.XPATH, xp)
            m = YEAR_PAT.search(el.text)
            if m: return m.group(0)
        except Exception:
            pass
    try:
        m = YEAR_PAT.search(driver.find_element(By.TAG_NAME, "body").text)
        if m: return m.group(0)
    except Exception:
        pass
    return "YYYY"

def is_video_slide(img_el) -> bool:
    try:
        par = img_el.find_element(By.XPATH, "./ancestor::div[contains(@class,'item')][1]")
        if "video" in (par.get_attribute("class") or "").lower():
            return True
    except Exception:
        pass
    src = (img_el.get_attribute("src") or "") + " " + (img_el.get_attribute("data-lazy") or "")
    return (".mp4" in src) or ("motion/" in src)

def to_fullsize_jpg(url: str) -> str:
    if not url: return ""
    if "nophoto" in url: return ""
    if url.endswith(".png"): return ""  # skip ads/infographics
    parts = url.split("/")
    try:
        i = parts.index("P")  # small → large
        parts[i] = "J"
        return "/".join(parts)
    except ValueError:
        return url

def collect_gallery_image_urls(driver):
    nodes = driver.find_elements(By.XPATH, "//div[contains(@class,'wrap-slick')]//img")
    if not nodes:
        nodes = driver.find_elements(By.TAG_NAME, "img")
    urls = []
    for img in nodes:
        if is_video_slide(img): 
            continue
        src = img.get_attribute("data-lazy") or img.get_attribute("src") or ""
        if not src: 
            continue
        if ".jpg" in src and ("goo-net.com" in urlparse(src).netloc):
            u = to_fullsize_jpg(src)
            if u:
                urls.append(u)
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            out.append(u); seen.add(u)
    return out

def download_image(url, out_path: pathlib.Path) -> bool:
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        out_path.write_bytes(r.content)
        return True
    except Exception:
        return False

def save_gallery(model_name: str, year: str, listing_idx: int, urls):
    """
    Save images for a single listing into:
      <OUT_ROOT>/<MODEL>/<NNN>_<YEAR>/

    Returns: (listing_dir_path, saved_count)
    """
    # Clean pieces for filesystem
    safe_model = re.sub(r'[\\/:*?"<>|]', "_", model_name).strip()
    safe_year  = re.sub(r'[^0-9]', "", str(year)) or "YYYY"

    # 1) top-level model folder
    model_dir = OUT_ROOT / safe_model
    model_dir.mkdir(parents=True, exist_ok=True)

    # 2) per-listing folder under model
    folder_name = f"{listing_idx:03d}_{safe_year}"
    listing_dir = model_dir / folder_name
    listing_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for i, u in enumerate(urls, 1):
        if not u:
            continue
        out_path = listing_dir / f"{i:03d}.jpg"
        if download_image(u, out_path):
            saved += 1
        time.sleep(0.03)  # be gentle to the site

    return listing_dir, saved
# -----------------------------------------
# Main
# -----------------------------------------
def run(headless=False):
    driver   = new_driver(headless=headless)
    csv_path = OUT_ROOT / "honda_popular_listings.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        # folder now points to MODEL/YEAR directory
        w.writerow(["model", "year", "listing_idx", "listing_url", "num_images", "folder"])

        driver.get(BASE_URL)
        wait(driver).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        _try_dismiss_banners(driver)
        time.sleep(0.8)

        models = get_popular_model_links(driver)
        print(f"人気車 models found: {len(models)}")

        for model_name, model_url in models:
            print(f"\n=== Model: {model_name} ===")
            open_tab(driver, model_url)
            time.sleep(SMALL_DELAY)

            try:
                listing_urls = get_first_page_listing_urls(driver)
            except Exception as e:
                print(f"  Could not read listings for {model_name}: {e}")
                close_tab_and_back(driver)
                continue

            print(f"  Listings on page 1: {len(listing_urls)}")
            for idx, listing_url in enumerate(listing_urls, 1):
                print(f"   [{idx}/{len(listing_urls)}] {listing_url}")
                open_tab(driver, listing_url)
                try:
                    wait(driver).until(
                        EC.presence_of_element_located(
                            (By.XPATH, "//div[contains(@class,'wrap-slick')] | //img")
                        )
                    )
                    time.sleep(SMALL_DELAY)
                    year = extract_year(driver)
                    urls = collect_gallery_image_urls(driver)
                    year_folder, n_ok = save_gallery(model_name, year, idx, urls)
                    # write MODEL/YEAR as folder path
                    w.writerow([model_name, year, idx, listing_url, n_ok, str(year_folder)])
                    fcsv.flush()
                    print(f"      -> {n_ok} images saved → {year_folder}")
                except Exception as e:
                    print(f"      !! scrape failed: {e}")
                finally:
                    close_tab_and_back(driver)
                    time.sleep(SMALL_DELAY)

            close_tab_and_back(driver)
            time.sleep(SMALL_DELAY)

    print(f"\nAll done. CSV → {csv_path.resolve()}")
    driver.quit()

if __name__ == "__main__":
    run(headless=False)
