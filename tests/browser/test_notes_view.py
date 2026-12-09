"""Notes in a browser: a note on the Run page (add, edit, delete), the
Replays card, and Save view -> #view=<name> reopening the saved hash."""

import pytest

pytestmark = pytest.mark.browser

RUN = "hx_v1_3p"


def test_run_page_notes(dash):
    dash.open(f"v=run&run={RUN}")
    dash.settle("run")
    sec = dash.view("run")
    card = sec.locator(".notes-card")
    assert card.count() == 1 and "No notes on this run yet" in card.inner_text()
    # no decision / tag / ack controls anywhere: notes are plain text
    assert sec.locator("text=Acknowledge").count() == 0
    assert card.locator("select[aria-label='Kind']").count() == 0
    # with no note the card is one line; "Add a note" opens the form
    assert card.locator("textarea").count() == 0
    card.locator("button.add-note").click()
    card.locator("textarea").first.fill("rollback at c40 looks right")
    card.locator("button", has_text="Add").click()
    dash.settle("run")
    item = sec.locator(".notes-card .note-item")
    assert item.count() == 1 and "rollback at c40 looks right" in item.inner_text()
    assert item.locator("a", has_text="Open the view").get_attribute("href").startswith("#v=run")
    item.locator("button", has_text="Edit").click()
    form = sec.locator(".notes-card .note-item .note-form")
    form.locator("textarea").fill("rollback at c40: confirmed")
    form.locator("button", has_text="Save edit").click()
    dash.settle("run")
    item = sec.locator(".notes-card .note-item")
    assert "confirmed" in item.inner_text() and "edited" in item.inner_text()
    item.locator("button", has_text="Delete").click()
    dash.settle("run")
    assert sec.locator(".notes-card .note-item").count() == 0
    # the replays card (the fixture runs have no crash dumps or shards)
    assert "No crashed, abandoned or truncated game" in sec.locator(".replays-card").inner_text()


def test_save_view_and_reopen(dash):
    dash.open(f"v=curves&r={RUN}")
    dash.settle("curves")
    saved = dash.page.evaluate("location.hash")
    dash.page.click("#saveview")
    pop = dash.page.locator("#saveview-pop")
    pop.locator("input").fill("my curves")
    pop.locator("button", has_text="Save").click()
    dash.page.wait_for_selector("#saveview-pop .saved-list li")
    assert "my curves" in pop.inner_text()
    dash.open("v=runs")
    dash.settle("runs")
    dash.open("view=my curves")
    dash.settle("curves")
    assert dash.page.evaluate("location.hash") == saved
    # delete it again (the app fixture is shared by the module)
    dash.page.click("#saveview")
    dash.page.locator("#saveview-pop .saved-list li button", has_text="Delete").click()
    dash.page.wait_for_selector("#saveview-pop >> text=No saved views yet.")
