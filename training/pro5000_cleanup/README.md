# T-043 Pro 5000 Cleanup (Stage 1: Read-Only Inventory)

Pure Python stdlib disk inventory tool for Pro 5000:
- Reports `df -h` for `/data`, `/dev/shm`, and `$HOME`.
- Scans only entries owned by current user (`id -un`).
- Never follows symlinks when calculating sizes (records symlink targets).
- Never reads any file contents and contains zero deletion code.
- Classifies every disjoint entry into `留` (hardlist), `建议删`, or `要用户定`.

## Run unit tests (cu04 / local)
```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest training/pro5000_cleanup/test_disk_inventory.py -v
```
