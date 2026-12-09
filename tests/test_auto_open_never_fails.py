"""Opening the summary figure must never fail a run.

run_pipeline opens the combined traces figure after every output is written.
That is a convenience: where no viewer can open (a server with no browser, or
the browser build, whose background worker has no window) it raised, and a run
whose results were all on disk was reported as failed and never marked
complete.
"""
import inspect

from mep_cmap import pipeline


def test_the_auto_open_is_guarded():
    src = inspect.getsource(pipeline.run_pipeline)
    i = src.index("webbrowser.open(")
    before = src[max(0, i - 120):i]
    after = src[i:i + 200]
    assert "try:" in before, "webbrowser.open is not inside a try block"
    assert "except Exception" in after, "a failure to open would still fail the run"


def test_it_comes_after_the_outputs():
    src = inspect.getsource(pipeline.run_pipeline)
    assert src.index("webbrowser.open(") > src.index('"settings_origin": settings_provenance'), (
        "the figure is opened before the analysis record is written")
