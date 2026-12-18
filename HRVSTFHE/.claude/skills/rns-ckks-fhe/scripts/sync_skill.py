#!/usr/bin/env python3
"""Guarded sync between the HRVSTFHE root project and this skill copy.

Mapping (root -> skill):
  ckks.py          -> scripts/ckks.py
  nn.py            -> scripts/nn.py
  nn_weights.json  -> scripts/nn_weights.json
  MATH.md          -> references/MATH.md
  architecture.md  -> references/architecture.md
  digits10.json    -> assets/digits10.json

Safety rules:
  * Default direction is root -> skill; --from-skill reverses it.
  * Before copying, the SOURCE tree must pass `ckks.py selftest`
    (fast path) unless --skip-test is given explicitly.
  * A destination file NEWER than its source is treated as an
    unverified edit: that file is refused unless --force.
  * --dry-run prints the plan and copies nothing (no selftest).
  * --verify reports drift and runs the selftest in scripts/;
    copies nothing.

Exit codes: 0 ok, 1 test/refusal failure, 2 usage/layout error.
"""

import hashlib
import os
import shutil
import subprocess
import sys

MAP = [
    ("ckks.py", "scripts/ckks.py"),
    ("nn.py", "scripts/nn.py"),
    ("nn_weights.json", "scripts/nn_weights.json"),
    ("MATH.md", "references/MATH.md"),
    ("architecture.md", "references/architecture.md"),
    ("digits10.json", "assets/digits10.json"),
]


def find_root(skill_dir):
    """Walk up from the skill dir to the project root (holds ckks.py)."""
    cur = os.path.abspath(skill_dir)
    for _ in range(6):
        if os.path.exists(os.path.join(cur, "ckks.py")) and \
                os.path.exists(os.path.join(cur, ".claude", "skills")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(root, skill_dir, reverse):
    rows = []
    for root_rel, skill_rel in MAP:
        src_rel, dst_rel = (skill_rel, root_rel) if reverse else \
            (root_rel, skill_rel)
        src_base = skill_dir if reverse else root
        dst_base = root if reverse else skill_dir
        src = os.path.join(src_base, src_rel)
        dst = os.path.join(dst_base, dst_rel)
        if not os.path.exists(src):
            rows.append((src_rel, dst_rel, "MISSING-SRC", src, dst))
        elif not os.path.exists(dst):
            rows.append((src_rel, dst_rel, "COPY (new)", src, dst))
        elif digest(src) == digest(dst):
            rows.append((src_rel, dst_rel, "same", src, dst))
        elif os.path.getmtime(dst) > os.path.getmtime(src):
            rows.append((src_rel, dst_rel, "REFUSE (dst newer)", src, dst))
        else:
            rows.append((src_rel, dst_rel, "COPY (update)", src, dst))
    return rows


def run_selftest(workdir, label):
    print("sync_skill: running selftest in %s (%s) ..." % (label, workdir),
          flush=True)
    proc = subprocess.run(
        [sys.executable, os.path.join(workdir, "ckks.py"), "selftest"],
        cwd=workdir)
    if proc.returncode != 0:
        print("sync_skill: selftest FAILED (%s); aborting" % label,
              flush=True)
        return False
    print("sync_skill: selftest PASS (%s)" % label, flush=True)
    return True


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))       # .../scripts
    skill_dir = os.path.dirname(here)                        # rns-ckks-fhe
    root = find_root(skill_dir)
    dry = "--dry-run" in argv
    verify = "--verify" in argv
    reverse = "--from-skill" in argv
    force = "--force" in argv
    skip_test = "--skip-test" in argv
    unknown = [a for a in argv[1:] if a not in
               ("--dry-run", "--verify", "--from-skill", "--force",
                "--skip-test")]
    if unknown or root is None:
        print("usage: sync_skill.py [--dry-run|--verify] [--from-skill] "
              "[--force] [--skip-test]", flush=True)
        if root is None:
            print("sync_skill: could not locate project root "
                  "(no ckks.py + .claude/skills above %s)" % skill_dir,
                  flush=True)
        return 2

    rows = plan(root, skill_dir, reverse)
    for src_rel, dst_rel, status, _s, _d in rows:
        print("sync_skill: %-24s -> %-32s %s" % (src_rel, dst_rel, status),
              flush=True)
    refused = [r for r in rows if r[2].startswith("REFUSE")]
    missing = [r for r in rows if r[2] == "MISSING-SRC"]
    if missing:
        print("sync_skill: missing source(s); aborting", flush=True)
        return 1
    if refused and not force:
        print("sync_skill: %d destination(s) newer than source; "
              "refusing (use --force to overwrite unverified edits)"
              % len(refused), flush=True)
        if not (dry or verify):
            return 1
    if dry:
        print("sync_skill: dry-run, nothing copied", flush=True)
        return 1 if refused and not force else 0
    if verify:
        ok = run_selftest(os.path.join(skill_dir, "scripts"), "skill")
        return 0 if ok else 1

    src_tree = skill_dir if reverse else root
    src_scripts = os.path.join(src_tree,
                               "scripts" if reverse else ".")
    if not skip_test and not run_selftest(src_scripts, "source"):
        return 1
    for _sr, _dr, status, src, dst in rows:
        if status == "same":
            continue
        if status.startswith("REFUSE") and not force:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        print("sync_skill: copied %s" % dst, flush=True)
    print("sync_skill: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
