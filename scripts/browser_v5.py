"""Contrôles Chromium et captures réelles des 15 pages."""
import argparse
from urllib.parse import urlsplit

import pandas as pd
from playwright.sync_api import expect, sync_playwright
from src.preprocessing import FIELDS, ROOT, load_panel
from src.ui.design import TITLES

SUFFIXES=["executive_dashboard","credit_prediction","batch_prediction","dataset_explorer",
          "data_quality","eda","statistical_analysis","feature_engineering","model_benchmark",
          "hyperparameter_optimization","model_comparison","performance_analysis","robustness","explainability","documentation"]
EXPECTED={"dashboard":"Répartition des scores","prediction":"Résultats de l’analyse","batch":"Résultats du lot",
          "explorer":"Exporter les lignes filtrées","quality":"Registre des contrôles","eda":"Histogramme par classe",
          "statistics":"Tests transversaux de janvier","features":"Études d’ablation","benchmark":"Exporter le benchmark",
          "optimization":"Score et coût de recherche","comparison":"Temps mesurés","performance":"Résultats par classe",
          "robustness":"Variation du F1 macro","explainability":"Importance interne · Random Forest",
          "documentation":"Rapport_MiniProject.pdf"}


def wait_page(page, route):
    page.locator("h1").get_by_text("CreditScore Intelligence" if route=="dashboard" else TITLES[route],
                                    exact=True).wait_for(timeout=60000)
    page.get_by_text(EXPECTED[route],exact=True).first.wait_for(timeout=60000)
    assert page.get_by_test_id("stException").count()==0,route


def settled(page, route):
    page.locator(".cs-ready").wait_for(state="attached",timeout=60000)
    if route not in {"documentation","explorer"}:
        page.locator(".js-plotly-plot").filter(visible=True).first.wait_for(timeout=60000)
    elif route=="explorer":
        page.get_by_test_id("stDataFrame").first.wait_for(timeout=60000)
    page.wait_for_function("""() => !Array.from(document.querySelectorAll(
        '[data-stale="true"],[data-testid="stSkeleton"],[data-testid="stSkeletonContainer"]'
        )).some(el => el.getBoundingClientRect().height > 0 && el.checkVisibility())""",timeout=30000)
    page.wait_for_timeout(800)
    assert not page.get_by_text("WebGL is not supported",exact=False).count(), route


def assessment(page, compare=True):
    page.get_by_role("button",name="Load Example Profile").click()
    expect(page.get_by_role("textbox",name="Age",exact=True)).not_to_have_value("",timeout=20000)
    page.get_by_role("button",name="Analyze Credit Profile").click()
    try:
        page.locator(".cs-result").wait_for(timeout=20000)
    except Exception:
        print(page.locator("main").inner_text()[-5000:],flush=True)
        raise
    assert page.get_by_test_id("stException").count()==0
    if compare:
        page.get_by_role("tab",name="Comparer",exact=True).click()
        page.get_by_role("button",name="Compare Predictions").click()
        page.get_by_test_id("stDataFrame").filter(visible=True).first.wait_for()
        page.get_by_role("tab",name="Exporter",exact=True).click()
        with page.expect_download() as report:
            page.get_by_role("button",name="Generate Assessment Report").click()
        assert report.value.path().read_bytes().startswith(b"%PDF-")
        with page.expect_download() as csv:
            page.get_by_role("button",name="Export Results").click()
        assert len(pd.read_csv(csv.value.path()))==1
        page.get_by_role("tab",name="Synthèse",exact=True).click()


def batch(page):
    upload=page.locator('input[type="file"]')
    upload.set_input_files({"name":"invalide.csv","mimeType":"text/csv","buffer":b"Age\n30\n"})
    page.get_by_role("button",name="Traiter le lot").click()
    page.get_by_text("Colonnes requises absentes",exact=False).first.wait_for()
    sample=load_panel()[FIELDS].head(4)
    upload.set_input_files({"name":"exemple.csv","mimeType":"text/csv","buffer":sample.to_csv(index=False).encode()})
    page.get_by_text("exemple.csv",exact=True).wait_for()
    page.get_by_role("button",name="Traiter le lot").click()
    with page.expect_download() as csv:
        page.get_by_role("button",name="Exporter les prédictions").click(timeout=60000)
    result=pd.read_csv(csv.value.path())
    assert len(result)==4 and (result.filter(like="P_").sum(axis=1).sub(1).abs()<1e-5).all()


def main(url, executable=None):
    target=ROOT/"docs/screenshots"
    target.mkdir(parents=True,exist_ok=True)
    local=urlsplit(url).netloc
    with sync_playwright() as playwright:
        chromium=playwright.chromium.launch(executable_path=executable,args=["--no-sandbox","--disable-dev-shm-usage"])
        page=chromium.new_page(viewport={"width":1600,"height":1000},device_scale_factor=1)
        page.route("**/*",lambda route: route.continue_() if urlsplit(route.request.url).netloc==local else route.abort())
        page.goto(url,wait_until="domcontentloaded")
        for i,(route,title) in enumerate(TITLES.items(),1):
            if i>1:
                page.locator("nav.cs-nav").get_by_role("link",name=title,exact=True).click()
            wait_page(page,route)
            assert page.locator("nav.cs-nav a").count()==15
            assert page.locator('nav.cs-nav a[aria-current="page"]').inner_text().strip()==title
            if route=="prediction":
                assessment(page)
            if route=="batch":
                batch(page)
            if route=="eda":
                page.get_by_role("tab",name="Corrélations").click()
                page.get_by_role("tab",name="Distributions").click()
            if route=="documentation":
                with page.expect_download() as report:
                    page.get_by_role("button",name="Rapport_MiniProject.pdf").click()
                assert report.value.path().read_bytes().startswith(b"%PDF-")
            settled(page,route)
            page.evaluate("document.querySelector('[data-testid=stMain]').scrollTo(0,0)")
            page.screenshot(path=target/f"{i:02}_{SUFFIXES[i-1]}.png",animations="disabled",full_page=True)
            print(i,route,"capture et contrôle réussis",flush=True)
        for w,h in [(1920,1080),(1366,768),(1280,720),(1024,768),(768,1024)]:
            page.set_viewport_size({"width":w,"height":h})
            page.goto(url+"?page=dashboard",wait_until="domcontentloaded")
            wait_page(page,"dashboard")
            settled(page,"dashboard")
            bounds=page.locator("section.cs-hero").bounding_box()
            assert bounds and bounds["width"]>200 and bounds["x"]+bounds["width"]<=w+2
            page.screenshot(path=target/f"responsive_{w}x{h}.png",animations="disabled")
            page.goto(url+"?page=prediction",wait_until="domcontentloaded")
            wait_page(page,"prediction")
            assert page.get_by_role("button",name="Analyze Credit Profile").is_visible()
            print(f"{w} × {h} : accueil et formulaire vérifiés",flush=True)
        chromium.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--executable")
    args=parser.parse_args()
    main(args.url,args.executable)
