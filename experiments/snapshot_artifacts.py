"""Version the recorded datasets and evaluated models in local, clonable Git repositories."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = ROOT / "outputs/revisions"


def snapshot(name, source, paths):
    repository = REVISIONS / f"{name}.git"
    if not repository.exists():
        subprocess.run(["git", "init", "--quiet", "--bare", "--initial-branch=main", repository], check=True)
    git = ["git", "-C", source, "--git-dir", repository, "--work-tree", source]
    subprocess.run([*git, "add", "--force", "--", *paths], check=True)
    changed = subprocess.run([*git, "diff", "--cached", "--quiet"]).returncode
    if changed == 1:
        subprocess.run([*git, "-c", "user.name=Codex", "-c", "user.email=codex@localhost",
                        "commit", "--quiet", "-m", f"Record {name} from the local cup-stacking experiment"], check=True)
    elif changed:
        raise RuntimeError(f"git diff failed for {name} with status {changed}")
    revision = subprocess.check_output([*git, "rev-parse", "--verify", "HEAD"], text=True).strip()
    return {"path": str(source.relative_to(ROOT)), "git": str(repository.relative_to(ROOT)), "revision": revision}


if __name__ == "__main__":
    REVISIONS.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for run in ("baseline", "broader"):
        evidence = ROOT / "outputs/evidence" / run
        comparison = json.loads((evidence / "compare.json").read_text())["comparisons"][0]
        if comparison["errors"] or comparison["aborted"] or comparison["runs"] != 24:
            raise ValueError(f"Incomplete public evaluation for {run}")
        dataset = ROOT / "datasets/m1461023" / f"cup-{run}"
        header = json.loads((evidence / "rollout.jsonl").read_text().splitlines()[0])
        checkpoint = (ROOT / header["checkpoint"]).resolve()
        artifacts[f"{run}-dataset"] = snapshot(f"{run}-dataset", dataset, ["data", "meta", "videos"])
        artifacts[f"{run}-act"] = snapshot(f"{run}-act", checkpoint, ["."])
    target = ROOT / "outputs/evidence/revisions.json"
    target.write_text(json.dumps(artifacts, indent=2) + "\n")
    print(target.relative_to(ROOT))
