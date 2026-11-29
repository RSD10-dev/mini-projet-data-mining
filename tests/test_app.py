import pytest
from streamlit.testing.v1 import AppTest

from src.models import model_path
from src.preprocessing import GROUP, ROOT, load_panel
from src.ui.design import TITLES


def app_at(route):
    app=AppTest.from_file(str(ROOT/"src/app.py"),default_timeout=60)
    app.query_params["page"]=route
    return app.run()


@pytest.mark.parametrize("route",TITLES)
def test_direct_page(route):
    app=app_at(route)
    assert not app.exception, route
    html="".join(element.proto.body for element in app.get("html"))
    assert 'aria-current="page"' in html
    assert f'href="?page={route}" target="_self" aria-current="page"' in html
    assert len(TITLES)==15


def test_individual_results_and_exports():
    if not model_path("Zero-R").exists():
        pytest.skip("Pipelines livrés séparément pour cette exécution CI")
    app=app_at("prediction")
    next(b for b in app.button if b.label=="Load Example Profile").click().run()
    assert not app.exception
    next(b for b in app.button if b.label=="Analyze Credit Profile").click().run()
    assert not app.exception
    assert len(app.get("plotly_chart"))>=3
    assert {b.proto.label for b in app.get("download_button")} >= {"Export Results","Generate Assessment Report"}
    next(b for b in app.button if b.label=="Reset Form").click().run()
    assert not app.exception and not app.get("plotly_chart")


def test_explorer_filters_client_trajectory():
    data=load_panel()
    customer=str(data[GROUP].iloc[0])
    app=app_at("explorer")
    app.text_input[0].set_value(customer).run()
    assert not app.exception
    assert len(app.dataframe[0].value)==data[GROUP].eq(customer).sum()
    assert app.dataframe[0].value[GROUP].eq(customer).all()


def test_eda_filtered_and_empty_states():
    app=app_at("eda")
    app.multiselect[0].set_value(["Poor"]).run()
    assert not app.exception and len(app.get("plotly_chart"))>=7
    app.multiselect[0].set_value([]).run()
    assert not app.exception and not app.get("plotly_chart")
    assert any("Aucune ligne" in message.value for message in app.info)
