#!/usr/bin/env python3
"""Tests for scripts/task_docs.py: unstub, and the two layouts of the task docs (docs/ in the goinfer checkout, and tasks/ in the
private notes checkout). Run: python3 -B scripts/test_task_docs.py"""
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task_docs  # noqa: E402


class UnstubTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._td.name)
        self._orig_root = task_docs.ROOT
        task_docs.ROOT = self.root
        task_docs._read_cache.clear()
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=self.root, check=True)

        self._write(
            "docs/completed/task-alpha.md",
            "# Alpha\n\n> **ARCHIVED — a record, not instructions.**\n",
        )
        self._write(
            "docs/tasks/task-alpha.md",
            "# Alpha\n\n**Moved.** Archived 2026-10-01; the doc now lives at\n"
            "[`completed/task-alpha.md`](../completed/task-alpha.md).\n",
        )

    def tearDown(self):
        task_docs.ROOT = self._orig_root
        task_docs._read_cache.clear()
        self._td.cleanup()

    def _write(self, rel: str, content: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def _commit_all(self) -> None:
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=self.root, check=True)

    def _run_unstub(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        saved = sys.argv
        try:
            sys.argv = ["task_docs.py", "unstub", *argv]
            with redirect_stdout(buf), redirect_stderr(io.StringIO()):
                rc = task_docs.main()
        finally:
            sys.argv = saved
        return rc, buf.getvalue()

    def test_repo_root_path_in_go_comment(self):
        self._write("pkg/foo.go", "package pkg\n// See docs/tasks/task-alpha.md for details.\n")
        self._commit_all()
        rc, _ = self._run_unstub("--apply")
        self.assertEqual(rc, 0)
        self.assertEqual(
            (self.root / "pkg/foo.go").read_text(encoding="utf-8"),
            "package pkg\n// See docs/completed/task-alpha.md for details.\n",
        )

    def test_relative_link_from_docs_md(self):
        self._write("docs/guide.md", "Read [alpha](tasks/task-alpha.md).\n")
        self._commit_all()
        self._run_unstub("--apply")
        self.assertEqual(
            (self.root / "docs/guide.md").read_text(encoding="utf-8"),
            "Read [alpha](completed/task-alpha.md).\n",
        )

    def test_same_directory_link_from_docs_tasks_md(self):
        self._write("docs/tasks/task-beta.md", "Follow-up to [alpha](task-alpha.md).\n")
        self._commit_all()
        self._run_unstub("--apply")
        self.assertEqual(
            (self.root / "docs/tasks/task-beta.md").read_text(encoding="utf-8"),
            "Follow-up to [alpha](../completed/task-alpha.md).\n",
        )

    def test_parent_relative_path_read_by_go_test(self):
        self._write("pkg/doc_test.go", 'package pkg\nvar p = "../docs/tasks/task-alpha.md"\n')
        self._commit_all()
        self._run_unstub("--apply")
        self.assertEqual(
            (self.root / "pkg/doc_test.go").read_text(encoding="utf-8"),
            'package pkg\nvar p = "../docs/completed/task-alpha.md"\n',
        )

    def test_link_with_fragment(self):
        self._write("docs/guide.md", "See [sec](tasks/task-alpha.md#phase-2) and docs/tasks/task-alpha.md#s1.\n")
        self._commit_all()
        self._run_unstub("--apply")
        self.assertEqual(
            (self.root / "docs/guide.md").read_text(encoding="utf-8"),
            "See [sec](completed/task-alpha.md#phase-2) and docs/completed/task-alpha.md#s1.\n",
        )

    def test_github_blob_url(self):
        self._write("README.md", "https://github.com/townsendmerino/goinfer/blob/main/docs/tasks/task-alpha.md\n")
        self._commit_all()
        self._run_unstub("--apply")
        self.assertEqual(
            (self.root / "README.md").read_text(encoding="utf-8"),
            "https://github.com/townsendmerino/goinfer/blob/main/docs/completed/task-alpha.md\n",
        )

    def test_longer_filename_and_bare_filename_must_not_change(self):
        orig = (
            "See docs/tasks/task-alpha-extra.md and [x](tasks/task-alpha-extra.md)\n"
            "and bare task-alpha.md in prose.\n"
        )
        self._write("docs/guide.md", orig)
        self._commit_all()
        self._run_unstub("--apply")
        self.assertEqual((self.root / "docs/guide.md").read_text(encoding="utf-8"), orig)

    def test_frozen_file_must_not_change(self):
        orig = "Historical note: docs/tasks/task-alpha.md.\n"
        self._write("docs/completed/old.md", orig)
        self._write("docs/measurements/m1.md", orig)
        self._commit_all()
        _, out = self._run_unstub("--apply")
        self.assertEqual((self.root / "docs/completed/old.md").read_text(encoding="utf-8"), orig)
        self.assertEqual((self.root / "docs/measurements/m1.md").read_text(encoding="utf-8"), orig)
        self.assertIn("FROZEN (never edit):        2 file(s)", out)

    def test_generated_page_must_not_change(self):
        orig = "<!-- Generated by `go test ./decoder -run Foo -update`; do not edit. -->\n[a](tasks/task-alpha.md)\n"
        self._write("docs/gen.md", orig)
        self._commit_all()
        _, out = self._run_unstub("--apply")
        self.assertEqual((self.root / "docs/gen.md").read_text(encoding="utf-8"), orig)
        self.assertIn("go test ./decoder -run Foo -update", out)

    def test_only_and_delete_stubs_and_stage(self):
        self._write("docs/guide.md", "See docs/tasks/task-alpha.md.\n")
        self._write("pkg/foo.go", "package pkg\n// docs/tasks/task-alpha.md\n")
        self._commit_all()

        self._run_unstub("--only", "docs/*", "--delete-stubs", "--apply", "--stage")
        self.assertTrue((self.root / "docs/tasks/task-alpha.md").exists())
        self.assertEqual((self.root / "docs/guide.md").read_text(encoding="utf-8"), "See docs/completed/task-alpha.md.\n")
        self.assertEqual((self.root / "pkg/foo.go").read_text(encoding="utf-8"), "package pkg\n// docs/tasks/task-alpha.md\n")

        self._run_unstub("--delete-stubs", "--apply", "--stage")
        self.assertFalse((self.root / "docs/tasks/task-alpha.md").exists())
        staged = subprocess.run(
            ["git", "diff", "--cached", "--name-only"], cwd=self.root, capture_output=True, text=True, check=True
        ).stdout.splitlines()
        self.assertEqual(sorted(staged), ["docs/guide.md", "docs/tasks/task-alpha.md", "pkg/foo.go"])

    def test_generated_by_requires_do_not_edit(self):
        self._write(
            "docs/prose.md",
            "# Prose\n\nTables generated from the registry are the truth.\n",
        )
        self._write(
            "docs/gen_with_cmd.md",
            "# Matrix\n\nGenerated by `go test ./decoder -run Foo -update`; do not edit.\n",
        )
        self.assertIsNone(task_docs.generated_by("docs/prose.md"))
        self.assertEqual(
            task_docs.generated_by("docs/gen_with_cmd.md"),
            "go test ./decoder -run Foo -update",
        )

    def test_hashed_inputs_skipped_unless_flag(self):
        self._write("testdata/parity/tiny.json", '{"own": ["scripts/pin_tiny.py"]}\n')
        orig = "# docs/tasks/task-alpha.md\n"
        self._write("scripts/pin_tiny.py", orig)
        self._commit_all()

        _, out = self._run_unstub("--delete-stubs", "--apply")
        self.assertEqual((self.root / "scripts/pin_tiny.py").read_text(encoding="utf-8"), orig)
        self.assertTrue((self.root / "docs/tasks/task-alpha.md").exists())
        self.assertIn("HASHED (parity inputs):", out)
        self.assertIn("scripts/pin_tiny.py", out)

        self._run_unstub("--hashed", "--delete-stubs", "--apply")
        self.assertEqual(
            (self.root / "scripts/pin_tiny.py").read_text(encoding="utf-8"),
            "# docs/completed/task-alpha.md\n",
        )
        self.assertFalse((self.root / "docs/tasks/task-alpha.md").exists())


HEADER = "> **ARCHIVED — a record, not instructions.**"
LEDGER_DOC = "# {n}\n\n<!-- ledger -->\n| id | state | next | evidence |\n|---|---|---|---|\n| A1 | done | | |\n| A2 | open | | |\n"


class LayoutTests(unittest.TestCase):
    """Task docs are read from the notes checkout (a sibling goinfer-notes, or --notes PATH) when it carries tasks/, and from
    docs/ of the goinfer checkout when it does not."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        base = pathlib.Path(self._td.name).resolve()  # macOS temp dirs are under /var, a symlink to /private/var
        self.repo, self.notes = base / "goinfer", base / "goinfer-notes"
        self._orig_root = task_docs.ROOT
        task_docs.ROOT = self.repo
        task_docs._read_cache.clear()
        for d in (self.repo, self.notes):
            d.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=d, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=d, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=d, check=True)

    def tearDown(self):
        task_docs.ROOT = self._orig_root
        task_docs.configure(None)
        task_docs._read_cache.clear()
        self._td.cleanup()

    def write(self, base, rel, content):
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def commit(self, base, msg="init"):
        subprocess.run(["git", "add", "."], cwd=base, check=True)
        subprocess.run(["git", "commit", "-q", "-m", msg], cwd=base, check=True)

    def run_cmd(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        saved = sys.argv
        try:
            sys.argv = ["task_docs.py", *argv]
            with redirect_stdout(out), redirect_stderr(err):
                rc = task_docs.main()
        finally:
            sys.argv = saved
        return rc, out.getvalue(), err.getvalue()

    def notes_with_tasks(self):
        self.write(self.notes, "tasks/task-alpha.md", LEDGER_DOC.format(n="Alpha"))
        self.write(self.notes, "completed/task-cuda-cgofree-spike.md", f"# Spike\n\n{HEADER}\n> second line\n")
        self.commit(self.notes)

    def test_docs_layout_without_a_notes_checkout(self):
        self.write(self.repo, "docs/tasks/task-alpha.md", LEDGER_DOC.format(n="Alpha"))
        self.commit(self.repo)
        rc, out, err = self.run_cmd("--main", "HEAD", "rank")
        self.assertEqual(rc, 0)
        self.assertIn("tasks/task-alpha.md", out)
        self.assertIn("1/2 closed", out)
        self.assertIn("no notes checkout", err)

    def test_notes_without_tasks_dir_keeps_reading_docs(self):
        """The private repo before the docs move into it: plans/ only. The tool must not switch layouts yet."""
        self.write(self.notes, "plans/scoping.md", "# Scoping\n")
        self.commit(self.notes)
        self.write(self.repo, "docs/tasks/task-alpha.md", LEDGER_DOC.format(n="Alpha"))
        self.commit(self.repo)
        rc, out, _ = self.run_cmd("--main", "HEAD", "rank")
        self.assertEqual(rc, 0)
        self.assertIn("tasks/task-alpha.md", out)

    def test_rank_reads_the_sibling_notes_checkout(self):
        self.notes_with_tasks()
        self.write(self.repo, "README.md", "x\n")
        self.commit(self.repo)
        rc, out, err = self.run_cmd("--main", "HEAD", "rank")
        self.assertEqual(rc, 0)
        self.assertIn("tasks/task-alpha.md", out)
        self.assertIn("1/2 closed", out)
        self.assertIn("the notes checkout", err)

    def test_rank_reads_an_explicit_notes_path(self):
        self.notes_with_tasks()
        elsewhere = self.notes.parent / "private-copy"
        self.notes.rename(elsewhere)
        self.write(self.repo, "README.md", "x\n")
        self.commit(self.repo)
        _, out, _ = self.run_cmd("--main", "HEAD", "--notes", str(elsewhere), "rank")
        self.assertIn("tasks/task-alpha.md", out)

    def test_check_counts_and_dangling_citations(self):
        self.notes_with_tasks()
        self.write(self.notes, "tasks/task-beta.md", "# Beta\n\nsee docs/tasks/task-alpha.md and docs/tasks/task-gone.md\n")
        self.commit(self.notes)
        self.write(self.repo, "pkg/a.go", "package pkg\n// docs/tasks/task-alpha.md, docs/tasks/task-missing.md\n")
        self.commit(self.repo)
        _, out, _ = self.run_cmd("--main", "HEAD", "check")
        self.assertIn("design records: 2 (2 in tasks/, 0 in tasks/parked/)", out)
        self.assertIn("1/2 closed", out)
        self.assertIn("docs/tasks/task-gone.md", out)      # a notes doc citing a doc that is not there
        self.assertIn("docs/tasks/task-missing.md", out)   # the public tree citing one that is not there
        self.assertNotIn("task-alpha.md  ", out.split("no longer exists:")[1])

    def test_evidence_reads_commits_from_the_goinfer_checkout(self):
        self.write(self.notes, "tasks/task-alpha.md", "# Alpha\n\n## KV4 one\n\n## KV5 two\n")
        self.commit(self.notes, "notes only: KV4 is mentioned here and must not be found")
        self.write(self.repo, "a.txt", "x\n")
        self.commit(self.repo, "KV4: the work commit")
        _, out, _ = self.run_cmd("--main", "HEAD", "evidence", "task-alpha")
        self.assertIn("KV4: the work commit", out)
        self.assertNotIn("notes only", out)

    def test_archive_moves_inside_the_notes_checkout(self):
        self.notes_with_tasks()
        self.write(self.notes, "tasks/task-beta.md", "# Beta\n\nafter [alpha](task-alpha.md), see docs/tasks/task-alpha.md\n")
        self.write(self.notes, "queues/QUEUE.md", "- `docs/tasks/task-alpha.md` A1\n")
        self.commit(self.notes)
        self.write(self.repo, "pkg/a.go", "package pkg\n// docs/tasks/task-alpha.md\n")
        self.write(self.repo, "scripts/queue_citation_lint.py",
                   "import pathlib, sys\npathlib.Path(__file__).with_name('argv.txt').write_text(' '.join(sys.argv[1:]))\n")
        self.commit(self.repo)
        status = self.repo.parent / "status.txt"
        status.write_text("Closed 2026-11-17: both items shipped.\n")

        _, dry, _ = self.run_cmd("--main", "HEAD", "archive", "task-alpha", "--status", str(status))
        self.assertIn("archive tasks/task-alpha.md -> completed/task-alpha.md", dry)
        self.assertIn("public-tree files still citing docs/tasks/task-alpha.md (left as they are; the citation repoint does them): 1", dry)
        self.assertTrue((self.notes / "tasks/task-alpha.md").exists())  # a dry run writes nothing

        rc, out, _ = self.run_cmd("--main", "HEAD", "archive", "task-alpha", "--status", str(status), "--apply", "--stage")
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.notes / "tasks/task-alpha.md").exists())  # and no pointer stub: nothing public could resolve one
        archived = (self.notes / "completed/task-alpha.md").read_text(encoding="utf-8")
        self.assertIn(HEADER, archived)
        self.assertIn("Closed 2026-11-17", archived)
        self.assertEqual((self.notes / "tasks/task-beta.md").read_text(encoding="utf-8"),
                         "# Beta\n\nafter [alpha](../completed/task-alpha.md), see docs/completed/task-alpha.md\n")
        self.assertEqual((self.notes / "queues/QUEUE.md").read_text(encoding="utf-8"), "- `docs/completed/task-alpha.md` A1\n")
        self.assertEqual((self.repo / "pkg/a.go").read_text(encoding="utf-8"), "package pkg\n// docs/tasks/task-alpha.md\n")
        self.assertEqual((self.repo / "scripts/argv.txt").read_text(), f"--notes {self.notes.resolve()}")  # the lint reads the notes too
        staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=self.notes, capture_output=True, text=True).stdout.split()
        self.assertIn("completed/task-alpha.md", staged)

    def test_archive_and_check_work_before_the_notes_have_a_completed_dir(self):
        """The notes checkout carries tasks/ but no completed/ until the archive moves in; the ARCHIVED header is then read from
        goinfer's docs/completed/, and the first archive creates completed/."""
        self.write(self.notes, "tasks/task-alpha.md", LEDGER_DOC.format(n="Alpha"))
        self.commit(self.notes)
        self.write(self.repo, "docs/completed/task-cuda-cgofree-spike.md", f"# Spike\n\n{HEADER}\n> second line\n")
        self.write(self.repo, "scripts/queue_citation_lint.py", "")
        self.commit(self.repo)
        self.assertFalse((self.notes / "completed").exists())
        rc, out, _ = self.run_cmd("--main", "HEAD", "check")
        self.assertEqual(rc, 0)
        self.assertIn("archive: 0 in completed/", out)
        status = self.repo.parent / "status.txt"
        status.write_text("Closed 2026-11-17.\n")
        rc, out, _ = self.run_cmd("--main", "HEAD", "archive", "task-alpha", "--status", str(status), "--apply")
        self.assertEqual(rc, 0, out)
        archived = (self.notes / "completed/task-alpha.md").read_text(encoding="utf-8")
        self.assertIn(HEADER, archived)
        self.assertIn("> second line", archived)
        self.assertFalse((self.notes / "tasks/task-alpha.md").exists())

    def test_archive_without_any_reference_archive_says_so(self):
        self.write(self.notes, "tasks/task-alpha.md", LEDGER_DOC.format(n="Alpha"))
        self.commit(self.notes)
        self.write(self.repo, "README.md", "x\n")
        self.commit(self.repo)
        status = self.repo.parent / "status.txt"
        status.write_text("Closed.\n")
        with self.assertRaises(SystemExit) as cm:
            self.run_cmd("--main", "HEAD", "archive", "task-alpha", "--status", str(status))
        self.assertIn("reference archive", str(cm.exception))

    def test_unstub_inside_the_notes_checkout(self):
        self.write(self.notes, "completed/task-alpha.md", f"# Alpha\n\n{HEADER}\n")
        self.write(self.notes, "tasks/task-alpha.md",
                   "# Alpha\n\n**Moved.** Archived 2026-10-01; the doc now lives at\n[`completed/task-alpha.md`](../completed/task-alpha.md).\n")
        self.write(self.notes, "queues/QUEUE.md", "see tasks/task-alpha.md\n")
        self.commit(self.notes)
        self.write(self.repo, "pkg/a.go", "package pkg\n// docs/tasks/task-alpha.md\n")
        self.commit(self.repo)
        rc, _, _ = self.run_cmd("unstub", "--delete-stubs", "--apply")
        self.assertEqual(rc, 0)
        self.assertEqual((self.notes / "queues/QUEUE.md").read_text(encoding="utf-8"), "see completed/task-alpha.md\n")
        self.assertFalse((self.notes / "tasks/task-alpha.md").exists())
        self.assertEqual((self.repo / "pkg/a.go").read_text(encoding="utf-8"), "package pkg\n// docs/tasks/task-alpha.md\n")


if __name__ == "__main__":
    unittest.main()
