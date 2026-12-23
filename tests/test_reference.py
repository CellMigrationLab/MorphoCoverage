"""The reference check of data/reference: its job list, its normaliser and a run twice."""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "reference"
sys.path.insert(0, str(REFERENCE))
import reference
import reference_compare
import reference_job

OWNER_JOBS = """
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "data" / "scenarios"))
import make_scenarios
from morphocoverage.workflows import Setup


def unnormalised():
    loaded = make_scenarios.load("m05_normalize_without_control")
    setup = Setup(**loaded.setup)
    return {"objects": loaded.objects, "fovs": loaded.fovs, "setup": setup, "title": "m05"}


JOBS = {"unnormalised": unnormalised}
"""
PDF = b"%PDF-1.4\n<< /Producer (Matplotlib) /CreationDate (D:20261013112751Z) >>\n"


def _page(stamp: str, pdf: bytes) -> bytes:
    """A page as html_report writes one: the generated line and a PDF carried in base64."""
    carried = base64.b64encode(pdf).decode()
    return (
        f'<p>Generated {stamp} UTC</p><script>["fig.pdf","application/pdf","{carried}"]</script>'
    ).encode()


def _write(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    return root


def _tree(root: Path, stamp: str, pdf_date: str, seconds: int) -> Path:
    pdf = PDF.replace(b"20261013112751", pdf_date.encode())
    return _write(
        root,
        {
            "job/report.html": _page(stamp, pdf),
            "job/figures/fig.pdf": pdf,
            "job/report_short.txt": b"the report\n",
            "idr/benchmark_summary.txt": f"== mean (replay {seconds} s) ==\nscore 3 s\n".encode(),
            "lab/run.txt": f"settings: x\nrun time: {seconds} s\nmorphocoverage: 0.1\n".encode(),
            "job.log": f"took {seconds} s\n".encode(),
            "job/traceback.txt": f'File "/tmp/{seconds}/x.py", line {seconds}\n'.encode(),
        },
    )


def test_the_job_list_holds_the_whole_committed_tier():
    jobs = reference.read_jobs(REFERENCE / "jobs.txt")
    scenarios = {path.parent.name for path in (ROOT / "data" / "scenarios").glob("*/scenario.json")}
    lab = {path.parent.name for path in (ROOT / "data" / "lab").glob("*/card.toml")}
    assert len(scenarios) == 50 and len(lab) == 3
    expected = {f"scenario {name}" for name in scenarios} | {f"lab {name}" for name in lab}
    expected |= {"idr all", "synthetic synthetic", "morphobricks fiberfeatures"}
    assert sorted(jobs) == sorted(expected)


def test_selectors_name_a_kind_or_a_pattern_of_jobs():
    assert reference.selected("idr all", ["idr"])
    assert reference.selected("scenario e01_two_repeats", ["scenario/e0*"])
    assert not reference.selected("scenario a01_x", ["scenario/e0*", "lab"])


def test_the_normaliser_removes_the_stamps_and_nothing_else(tmp_path):
    before = _tree(tmp_path / "before", "2026-10-13 11:27", "20261013112751", 870)
    after = _tree(tmp_path / "after", "2027-01-02 03:04", "20270102030405", 12)
    assert reference_compare.differences(before, after) == []
    # the stamps are really there, and only they differ
    for name in ("job/report.html", "job/figures/fig.pdf", "lab/run.txt"):
        assert (before / name).read_bytes() != (after / name).read_bytes()
    normalised = reference_compare.normalised(before / "idr" / "benchmark_summary.txt")
    assert normalised == b"== mean (replay <time>) ==\nscore 3 s\n"
    assert reference_compare.normalised(before / "lab" / "run.txt") == b"settings: x\n"
    assert reference_compare.normalised(before / "job/figures/fig.pdf") == PDF.replace(
        b"/CreationDate (D:20261013112751Z)", b""
    )
    assert b"Generated" not in reference_compare.normalised(before / "job/report.html")


@pytest.mark.parametrize("zone", ["Z", "+03'00'", "-05'30'", ""])
def test_a_pdf_date_with_a_local_offset_is_a_stamp_too(tmp_path, zone):
    # A machine off UTC writes /CreationDate (D:20261128205345+03'00'): every PDF, and every
    # page carrying one, read as changed before (382 false differences, issue 646's check).
    def pdf(date: str) -> bytes:
        return PDF.replace(b"D:20261013112751Z", f"D:{date}{zone}".encode())

    before = _write(tmp_path / "before", {"fig.pdf": pdf("20261128205345")})
    after = _write(tmp_path / "after", {"fig.pdf": pdf("20261128210407")})
    before_page = _write(
        tmp_path / "pb", {"r.html": _page("2026-11-28 18:53", pdf("20261128205345"))}
    )
    after_page = _write(
        tmp_path / "pa", {"r.html": _page("2026-11-28 19:04", pdf("20261128210407"))}
    )
    assert reference_compare.differences(before, after) == []
    assert reference_compare.differences(before_page, after_page) == []


def test_a_changed_byte_is_reported_with_the_count(tmp_path, capsys):
    before = _tree(tmp_path / "before", "2026-10-13 11:27", "20261013112751", 870)
    after = _tree(tmp_path / "after", "2026-10-13 11:27", "20261013112751", 870)
    pdf = after / "job" / "figures" / "fig.pdf"
    pdf.write_bytes(pdf.read_bytes().replace(b"Matplotlib", b"Matplotlic"))
    (after / "job" / "report_short.txt").write_bytes(b"the report.\n")
    (after / "job" / "new.csv").write_bytes(b"a\n")
    # a stamp-like line that is not one of the stamps is compared
    run = after / "lab" / "run.txt"
    run.write_bytes(run.read_bytes().replace(b"settings: x", b"settings: y"))
    assert reference_compare.compare(before, after) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed == [
        f"only in {after}: job/new.csv",
        "differs: job/figures/fig.pdf",
        "differs: job/report_short.txt",
        "differs: lab/run.txt",
        "4 differences",
    ]
    assert reference.main(["compare", str(before), str(before)]) == 0


def test_two_runs_of_the_same_code_give_the_same_files(tmp_path, capsys):
    """A scenario with a page and an owner's job that fails, run twice: no difference after the
    stamps."""
    owner_jobs = tmp_path / "owner_jobs.py"
    owner_jobs.write_text(OWNER_JOBS)
    # the jobs only read the tree, so the repository itself serves as the tree here
    jobs = ["scenario a14_embed1_one_norm_image_none_rare"]
    jobs += reference.owner_job_lines(owner_jobs, ROOT)
    assert jobs[1:] == ["owner unnormalised"]
    for run in ("first", "second"):
        assert reference.run_jobs(ROOT, tmp_path / run, jobs, 2, owner_jobs) == 0
    first = tmp_path / "first"
    assert (first / "scenario__a14_embed1_one_norm_image_none_rare" / "report.html").is_file()
    record = (first / "owner__unnormalised" / "record.json").read_text()
    assert "failed at setup: ValueError: normalize needs control" in record
    assert reference_compare.compare(first, tmp_path / "second") == 0
    assert capsys.readouterr().out.endswith("0 differences\n")


@pytest.mark.parametrize(
    ("kind", "name", "status", "problem"),
    [
        ("lab", "any", "ok", None),
        ("lab", "any", "failed at report: ValueError: x", "it failed, but should run"),
        ("owner", "any", "failed at setup: ValueError: x", None),
        ("scenario", "a01_tagged_several_image_none_rare", "failed at report: x", "should run"),
        ("scenario", "REFUSED", "failed at report: x", None),
        ("scenario", "REFUSED", "ok", "it ran, but should be refused"),
    ],
)
def test_a_job_that_does_not_end_as_declared_is_reported(kind, name, status, problem, monkeypatch):
    # Every failure was a normal end, so "0 exited non-zero" said nothing (#582).
    monkeypatch.chdir(ROOT)
    if name == "REFUSED":
        found = (p for p in sorted((ROOT / "data" / "scenarios").glob("*/scenario.json")))
        name = next(
            p.parent.name
            for p in found
            if json.loads(p.read_text())["truth"].get("outcome") == "refused"
        )
    said = reference_job.unexpected({"kind": kind, "name": name, "status": status})
    assert said is None if problem is None else problem in said


def test_the_log_says_which_job_definitions_ran(tmp_path):
    # Both commits run this checkout's reference_job.py, which the outputs did not say (#584).
    same = reference._job_definitions(ROOT)
    assert len(same) == 1 and re.fullmatch(r".*sha256 [0-9a-f]{64}", same[0])
    other = tmp_path / "data" / "reference" / "reference_job.py"
    other.parent.mkdir(parents=True)
    other.write_text("x = 1\n")
    assert reference._job_definitions(tmp_path) == [
        *same,
        "note: the tree's own reference_job.py differs, and was not used",
    ]


def test_the_idr_job_never_writes_into_a_checkout(tmp_path):
    with pytest.raises(ValueError, match="export only"):
        reference.run_idr(ROOT, tmp_path / "idr", tmp_path / "idr.log")


@pytest.mark.parametrize(
    "line",
    [
        "../.. victim",
        "scenario ../../victim",
        "scenario /tmp/victim",
        "scenario a/b",
        "scenario a\\b",
        "scenario ..",
        "nosuchkind e01",
        "owner ..",
    ],
)
def test_a_job_that_could_name_a_folder_outside_the_output_is_refused_583(tmp_path, line):
    # read_jobs took any two words and run_job removed OUT/<kind>__<name> first: "../.."
    # reached a folder outside OUT.
    jobs = tmp_path / "jobs.txt"
    jobs.write_text(line + "\n")
    with pytest.raises(ValueError, match="kind|name"):
        reference.read_jobs(jobs)


def test_run_job_never_removes_a_folder_outside_the_output_583(tmp_path):
    out, victim = tmp_path / "out", tmp_path / "victim__x"
    (victim / "keep").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside"):
        reference.run_job("../victim x", tmp_path, out, None)  # OUT/../victim__x
    assert (victim / "keep").is_dir()


def test_a_job_listed_twice_is_refused_583(tmp_path):
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("scenario e01\nscenario e01\n")
    with pytest.raises(ValueError, match="twice"):
        reference.read_jobs(jobs)


def test_the_version_a_report_names_is_a_stamp(tmp_path):
    """Two versions with the same answers compare equal, in the text and inside the page; a
    changed answer is still found."""

    def tree(name, version, answer="the report"):
        text = f"{answer}\n\nMade with MorphoCoverage {version}.\n".encode()
        carried = base64.b64encode(text).decode()
        page = (
            f"<p>Generated 2026-12-23 10:00 UTC by MorphoCoverage {version}. The same answers</p>"
            f'["report.txt","text/plain","{carried}",{len(text)}]'
        ).encode()
        return _write(tmp_path / name, {"job/report_short.txt": text, "job/report.html": page})

    old = tree("old", "0.4.0")
    assert reference_compare.differences(old, tree("new", "0.10.0 (commit abc)")) == []
    assert len(reference_compare.differences(old, tree("other", "0.4.0", "another"))) == 2
