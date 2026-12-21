"""Verify that the public task index matches the CLI, including unusual task IDs."""

import io
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from reasoning_bench.cli import main

ROOT = Path(__file__).parents[1]


class DirectoryTests(unittest.TestCase):
    def test_core_task_links_and_ids(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["list"]), 0)
        inventory = re.findall(
            r"^(?:Lab )?(\d{2})\s+([\w-]+)   (.+?)(?:   /.*)?$", output.getvalue(), re.MULTILINE
        )
        rows = re.findall(
            r"^\| (\d{2}) · \[([^\]]+)\]\(([^)]+)\) \| `([\w-]+)` \|",
            (ROOT / "README.md").read_text(),
            re.MULTILINE,
        )
        self.assertEqual(len(rows), 20)
        self.assertEqual([(i, slug, name) for i, name, _, slug in rows], inventory)
        gallery = (ROOT / "tasks/lab/README.md").read_text()
        for number, name, link, slug in rows:
            with self.subTest(task=name):
                if int(number) <= 4:
                    self.assertEqual(link, f"tasks/{slug.replace('-', '_')}/")
                    self.assertTrue((ROOT / link / "README.md").is_file())
                else:
                    self.assertEqual(link, f"tasks/lab/#{slug}")
                    self.assertEqual(gallery.count(f'<a name="{slug}"></a>'), 1)
