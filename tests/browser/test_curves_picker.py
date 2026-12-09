"""Browser checks for the Curves picker: key names are shown in full
(wrapping to at most two lines), dims are small chips, constant keys sit in
their own fold, and groups start collapsed unless they hold a picked key."""

import pytest

pytestmark = pytest.mark.browser


def _open(dash):
    dash.open("v=curves&r=hx_ts_mixaug,hx_v1_3p")
    dash.settle("curves")
    return dash.view("curves").locator(".picker")


def test_picker_names_not_truncated(dash):
    pk = _open(dash)
    pk.locator("details.kgroup > summary", has_text="Learner").click()
    names = pk.locator("details.kgroup[open] .kname")
    assert names.count() > 10
    res = names.evaluate_all("""els => els.filter(e => e.offsetParent).map(e => {
        const lh = parseFloat(getComputedStyle(e).lineHeight);
        return [e.textContent, e.scrollWidth <= e.clientWidth + 1,
                Math.round(e.getBoundingClientRect().height / lh)]; })""")
    assert res
    for text, fits, lines in res:
        assert fits, text                      # no horizontal cut-off
        assert lines <= 2, (text, lines)       # at most two lines
        assert "…" not in text or len(text) >= 60
    # at least one long name actually wraps instead of being cut
    assert any(lines == 2 for _t, _f, lines in res)
    # dims are chips
    assert pk.locator(".kdim").first.inner_text().startswith("split: ")


def test_picker_constant_fold_and_collapsed_groups(dash):
    pk = _open(dash)
    groups = pk.locator("details.kgroup")
    opened = [g.locator("summary").first.inner_text() for g in groups.all()
              if g.get_attribute("open") is not None]
    # Unusual now + the groups of the default picked keys; not every group
    assert opened[0].startswith("Unusual now") and len(opened) < groups.count()
    const = pk.locator("details.kconst")
    # (text_content: the fold may sit in a collapsed group)
    assert const.count() >= 1 and const.first.locator("summary").text_content().startswith("Constant (")
    assert pk.locator("details.kconst .krow.constant").count() >= 1
