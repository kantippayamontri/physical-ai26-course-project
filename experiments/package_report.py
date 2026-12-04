"""Build the English project PDF and check the layout of the local submission ZIP."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import typst


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    destination = root.parent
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
        archive = Path(temp) / "m1461023_cp.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
            out.write(pdf, "report.pdf")
        with ZipFile(archive) as result:
            assert result.namelist() == ["report.pdf"] and result.testzip() is None
            assert result.read("report.pdf") == pdf.read_bytes()
        pdf.replace(destination / pdf.name)
        archive.replace(destination / archive.name)
        print(f"{pages} pages, seven ordered sections, and one PDF at the archive root.")
