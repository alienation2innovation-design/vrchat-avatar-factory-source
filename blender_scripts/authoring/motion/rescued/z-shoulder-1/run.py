"""Run the pinned Blender headless and report the TRUE exit code.

Never pipes the producer and never appends a trailing echo -- protocol S4.
Writes the full stdout/stderr to a record file and prints only a tail here.

    python run.py <script.py> <record.log> [-- args...]
"""
import subprocess
import sys
from pathlib import Path

BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"
TAIL = 40


def main():
    if not Path(BLENDER).is_file():
        raise SystemExit("PINNED BLENDER MISSING: " + BLENDER)
    script = sys.argv[1]
    record = sys.argv[2]
    extra = sys.argv[3:]
    cmd = [BLENDER, "--background", "--factory-startup",
           "--python-exit-code", "9", "--python", script]
    if extra:
        cmd += ["--"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    Path(record).write_text(
        "CMD " + " ".join(cmd) + "\n=== STDOUT ===\n" + r.stdout
        + "\n=== STDERR ===\n" + r.stderr + "\n", encoding="utf-8", newline="\n")
    lines = (r.stdout or "").splitlines()
    for ln in lines[-TAIL:]:
        print(ln)
    err = (r.stderr or "").splitlines()
    if r.returncode != 0:
        for ln in err[-TAIL:]:
            print("STDERR", ln)
    print("RECORD", record)
    print("RC", r.returncode)


if __name__ == "__main__":
    main()
