"""Read-only metadata warming for NFS-backed Python scientific packages."""
import sys

if __name__ == "__main__" and sys.path:
    sys.path.pop(0)  # This helper imports no project modules; avoid NFS lookups.

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Queue
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site",required=True)
    args=parser.parse_args()
    site=Path(args.site)
    pending=Queue()
    for name in ("torch","numpy","pandas","scipy","sklearn","sympy","rdkit","matplotlib",
                 "fsspec","networkx","jinja2","mpmath","yaml","nvidia"):
        pending.put(site/name)
    completed=[]
    # C/C++ headers do not help Python imports; ATen/ops alone contains
    # thousands of headers and can monopolize NFS directory requests.
    excluded={"include","headers","__pycache__","tests","test","docs","cmake"}
    def scan():
        while True:
            directory=pending.get()
            try:
                if directory is None:return
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.name not in excluded and entry.is_dir(follow_symlinks=False):
                            pending.put(Path(entry.path))
                completed.append(directory)
                if len(completed)%250==0:print(f"metadata directories={len(completed)}",flush=True)
            except OSError:
                pass
            finally:
                pending.task_done()
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(scan) for _ in range(4)]
        pending.join()
        for _ in futures:pending.put(None)
        for future in futures:future.result()
    print(f"Metadata warm complete: {len(completed)} directories, {time.monotonic()-started:.1f}s",flush=True)


if __name__=="__main__":main()
