"""Build the English report and the individual report-and-presentation submission."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import typst


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    destination = root.parent
    video = destination / "video.mp4"
    media = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
        "-of", "json", video,
    ]))
    seconds = float(media["format"]["duration"])
    assert 0 < seconds <= 15 * 60, seconds
    assert {"audio", "video"} <= {s["codec_type"] for s in media["streams"]}
    with TemporaryDirectory(dir=destination) as temp:
        pdf = Path(temp) / "report.pdf"
        typst.compile(root / "experiments/final_report.typ", root=str(root), output=pdf)
        info = subprocess.check_output(["pdfinfo", pdf], text=True)
        pages = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
        assert 1 <= pages <= 15, pages
        content = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True)
        titles = ["Task Description", "Data Collection", "Policy Training", "Experimental Results",
                  "Discussion", "Work Distribution", "Resources"]
        headings = [re.search(rf"^\s*{i}\.\s+{title}\s*$", content, re.MULTILINE).start()
                    for i, title in enumerate(titles, start=1)]
        assert headings == sorted(headings) and "m1461023" in content
        resources = json.loads((root / "experiments/public_resources.json").read_text())
        revisions = json.loads((root / "outputs/evidence/revisions.json").read_text())
        links = subprocess.check_output(["pdfinfo", "-url", pdf], text=True)
        assert resources["source"] + "/tree/" + revisions["experiment-source"]["revision"] in links
        assert all(a["url"] + "/tree/" + a["revision"] in links for a in resources["artifacts"])
        archive = Path(temp) / "m1461023_cp.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
            out.write(pdf, "report.pdf")
            out.write(video, "video.mp4", compress_type=ZIP_STORED)
        with ZipFile(archive) as result:
            assert result.namelist() == ["report.pdf", "video.mp4"] and result.testzip() is None
            for artifact in (pdf, video):
                with result.open(artifact.name) as member, artifact.open("rb") as original:
                    expected = hashlib.file_digest(original, "sha256").digest()
                    assert hashlib.file_digest(member, "sha256").digest() == expected
        pdf.replace(destination / pdf.name)
        archive.replace(destination / archive.name)
        print(f"{archive.name}: {pages} report pages, four pinned resources and {seconds:.1f} seconds of presentation.")
