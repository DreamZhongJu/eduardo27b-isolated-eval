# T-072 Pro 5000 `/data` Cleanup (Stage 1: Read-Only Inventory)

Pure Python stdlib read-only disk inventory tool for Pro 5000:
- Reports `quota -s`, `df -h` (`/data`, `/dev/shm`, `$HOME`), and `du -sh /data/users/zhujie`.
- Scans only entries owned by current user (`id -un` / `os.getuid()`).
- Never follows symlinks when calculating sizes (records symlink targets).
- Never opens or reads any scanned file contents and contains zero deletion code.
- Protects active tasks (`T-065`, `T-070`, `T-071`, `T-072`), all run directories modified within 7 days, and the T-072 hardlist.
- Produces a dedicated kit code-copy table (`kit 专表`) aggregated by task, checking commit rebuildability against `cu04_git_index.json` (generated via `git cat-file -e` on cu04).

## Run unit tests (cu04)
```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest training/pro5000_cleanup_t072/test_disk_inventory.py -v
```
