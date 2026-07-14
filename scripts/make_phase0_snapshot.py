import os
import sys
import json
import csv
import hashlib
import time
import subprocess
from pathlib import Path

# Paths
REPO_ROOT = Path("/home/bosho/lab/codebases/fp").resolve()
FEDPROP_HOME = Path("/home/bosho/lab/experiment_store/fedprop").resolve()
INVENTORY_DIR = FEDPROP_HOME / "legacy" / "inventory"

def get_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(filepath, 'rb') as f:
            while chunk := f.read(8192):
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        return f"ERROR: {str(e)}"

def detect_schema(filepath: Path) -> str:
    if filepath.suffix != '.json':
        return 'unknown'
    try:
        with open(filepath, 'r') as f:
            # Only read the beginning to parse JSON structure safely and quickly
            head = f.read(1024)
            if '"schema_version"' in head:
                return 'reconstruction_v2'
            if '"experiment_config"' in head:
                return 'downstream_result'
            if '"provenance"' in head:
                return 'provenance'
            # Try full load if ambiguous and small
            if filepath.stat().st_size < 100_000:
                f.seek(0)
                data = json.load(f)
                if isinstance(data, dict):
                    if 'schema_version' in data:
                        return 'reconstruction_v2'
                    if 'experiment_config' in data:
                        return 'downstream_result'
    except Exception:
        pass
    return 'unknown'

def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, check=True)
        return res.stdout
    except Exception as e:
        return f"ERROR running command {cmd}: {str(e)}"

def main():
    print(f"Creating snapshot inventory in {INVENTORY_DIR}...")
    INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Record disk usage and file counts by first-level subtree
    print("Gathering disk usage summary...")
    disk_usage = {}
    scan_paths = {
        "experiments/results": REPO_ROOT / "experiments" / "results",
        "results": REPO_ROOT / "results"
    }
    
    for key, path in scan_paths.items():
        if not path.exists():
            continue
        disk_usage[key] = {
            "total_size_bytes": 0,
            "total_files": 0,
            "subtrees": {}
        }
        for item in path.iterdir():
            if item.is_dir():
                sub_size = 0
                sub_count = 0
                for root, dirs, files in os.walk(item):
                    for file in files:
                        filepath = Path(root) / file
                        if not filepath.is_symlink():
                            try:
                                sub_size += filepath.stat().st_size
                                sub_count += 1
                            except Exception:
                                pass
                disk_usage[key]["subtrees"][item.name] = {
                    "size_bytes": sub_size,
                    "file_count": sub_count
                }
                disk_usage[key]["total_size_bytes"] += sub_size
                disk_usage[key]["total_files"] += sub_count
            elif item.is_file() and not item.is_symlink():
                try:
                    f_size = item.stat().st_size
                    disk_usage[key]["total_size_bytes"] += f_size
                    disk_usage[key]["total_files"] += 1
                except Exception:
                    pass
                    
    with open(INVENTORY_DIR / "disk_usage_summary.json", "w") as f:
        json.dump(disk_usage, f, indent=2)
        
    # 2. Generate checksum manifest
    print("Generating checksum manifest (walking files)...")
    manifest_path = INVENTORY_DIR / "checksum_manifest.csv"
    with open(manifest_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["absolute_path", "relative_path", "size_bytes", "mtime", "sha256", "file_type", "detected_schema"])
        
        for key, path in scan_paths.items():
            if not path.exists():
                continue
            for root, dirs, files in os.walk(path):
                for file in files:
                    filepath = Path(root) / file
                    if filepath.is_symlink():
                        continue
                    try:
                        stat = filepath.stat()
                        size = stat.st_size
                        mtime = stat.st_mtime
                        sha = get_sha256(filepath)
                        rel_path = filepath.relative_to(REPO_ROOT).as_posix()
                        ext = filepath.suffix.lower()
                        schema = detect_schema(filepath)
                        writer.writerow([filepath.as_posix(), rel_path, size, mtime, sha, ext, schema])
                    except Exception as e:
                        print(f"Error processing {filepath}: {e}")
                        
    # 3. Save git status, commit, diff patch
    print("Saving Git state...")
    git_branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT).strip()
    git_commit = run_cmd(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).strip()
    git_status = run_cmd(["git", "status"], cwd=REPO_ROOT)
    git_diff = run_cmd(["git", "diff"], cwd=REPO_ROOT)
    
    with open(INVENTORY_DIR / "git_info.json", "w") as f:
        json.dump({
            "branch": git_branch,
            "commit": git_commit,
            "timestamp": time.time()
        }, f, indent=2)
        
    with open(INVENTORY_DIR / "git_status.txt", "w") as f:
        f.write(git_status)
        
    if git_diff.strip():
        with open(INVENTORY_DIR / "git_diff.patch", "w") as f:
            f.write(git_diff)
            
    # 4. Environment exports
    print("Exporting environment info...")
    # Run under conda python env specifically or system conda
    conda_env = run_cmd(["conda", "env", "export", "--no-builds"])
    pip_freeze = run_cmd(["pip", "freeze"])
    
    with open(INVENTORY_DIR / "environment.yml", "w") as f:
        f.write(conda_env)
    with open(INVENTORY_DIR / "requirements_frozen.txt", "w") as f:
        f.write(pip_freeze)
        
    # 5. Symlinks report
    print("Scanning for symlinks and broken links in workspace...")
    symlinks = []
    for root, dirs, files in os.walk(REPO_ROOT):
        # Skip .git directory
        if ".git" in dirs:
            dirs.remove(".git")
        for name in dirs + files:
            path = Path(root) / name
            if path.is_symlink():
                target = os.readlink(path)
                try:
                    resolved = path.resolve()
                    exists = resolved.exists()
                except Exception:
                    resolved = None
                    exists = False
                symlinks.append({
                    "path": path.relative_to(REPO_ROOT).as_posix(),
                    "target": str(target),
                    "resolved": resolved.as_posix() if exists else None,
                    "is_broken": not exists
                })
                
    with open(INVENTORY_DIR / "symlinks_report.json", "w") as f:
        json.dump(symlinks, f, indent=2)
        
    print("Snapshot creation complete!")

if __name__ == "__main__":
    main()
