"""The Study Metadata dialogue's rules, shared with the browser edition.

Moved out of app.py so the browser, which cannot import the Tk application,
fills and cleans the fields exactly as the desktop does: output paths and
file names are built from them.
"""
import os

import pytest

from mep_cmap import bids

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_a_bids_file_name_fills_the_fields():
    got = bids.parse_bids_filename(
        "/x/sub-015_ses-2_task-limb_tp-pre_limb-left_measure-SICI_acq-c30_run-1_emg.mat")
    assert got == {"participant_id": "sub-015", "session": "ses-2",
                   "task": "limb", "timepoint": "pre", "limb": "left",
                   "measure": "SICI", "acq": "c30"}


def test_a_plain_file_name_fills_nothing():
    assert bids.parse_bids_filename("Example Data 2.mat") == {
        k: "" for k in bids.METADATA_FIELDS}


def test_the_fields_are_cleaned_as_the_dialogue_cleaned_them():
    m = bids.metadata_from_fields(participant_id=" JD 001 ", session="",
                                  task="fat igue", timepoint="", limb="Left",
                                  measure="", acq="")
    assert m.participant_id == "sub-JD001"
    assert m.session == "ses-01"
    assert m.task == "fatigue" and m.limb == "left"
    assert m.timepoint == "" and m.measure == "" and m.acq == ""
    assert bids.metadata_from_fields(participant_id="sub-02",
                                     session="ses-03").session == "ses-03"


def test_a_participant_id_is_required():
    with pytest.raises(ValueError, match="Participant ID is required"):
        bids.metadata_from_fields(participant_id="  ")


def test_the_desktop_dialogue_uses_the_shared_rules():
    with open(os.path.join(ROOT, "mep_cmap", "app.py"), encoding="utf-8") as fh:
        app = fh.read()
    assert "return parse_bids_filename(fpath)" in app
    body = app[app.index("def prompt_study_metadata"):]
    body = body[:body.index("\n    def ")]
    assert "metadata_from_fields(" in body
    assert "_sanitise_bids_label(" not in body
