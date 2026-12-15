"""Offline release tests. Every publication command is intercepted."""

import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.run = self.enterContext(patch("release.subprocess.run"))
        self.github = self.enterContext(patch("release.github_releases"))
        self.registry = self.enterContext(patch("release.registry_versions"))
        self.enterContext(patch("release.time.sleep"))

    def invoke(self, action, event, ref):
        with patch.dict("os.environ", GITHUB_EVENT_NAME=event, GITHUB_REF=ref), \
                patch("sys.argv", ["release.py", action]), \
                patch("release.manifest_version", return_value="0.7.4"):
            release.main()

    def test_manual_and_branch_runs_cannot_publish(self):
        for action in ("github", "crates"):
            for event, ref in [
                ("workflow_dispatch", "refs/tags/v0.7.4"),
                ("push", "refs/heads/main"),
                ("push", "refs/tags/v0.7.3"),
            ]:
                with self.assertRaises(ValueError):
                    self.invoke(action, event, ref)
        self.run.assert_not_called()
        self.registry.assert_not_called()
        self.github.assert_not_called()

    def test_excel_version_must_match(self):
        with patch.object(Path, "read_text", side_effect=[
                '[package]\nversion="0.7.4"', '[package]\nversion="0.7.3"']):
            with self.assertRaises(ValueError):
                release.manifest_version()

    def test_only_strictly_older_versions_are_selected(self):
        versions = ["0.7.9", "0.7.10-rc.1", "0.7.10", "0.7.10+linux",
                    "0.8.0-rc.1", "nightly", "0.07.0", "0.1.0-01", "0.1.0\n"]
        self.assertEqual(release.older_versions("0.7.10", versions), versions[:2])
        for target in ("0.7.2", "0.7.11-rc.1", "not-a-version"):
            with self.assertRaises(ValueError):
                release.older_versions(target, versions)

    def test_stale_tag_cannot_publish_or_prune(self):
        self.github.return_value = {"v0.7.10": {"draft": False}}
        self.registry.return_value = {"0.7.10": False}
        for action in ("github", "crates"):
            with self.assertRaises(ValueError):
                self.invoke(action, "push", "refs/tags/v0.7.4")
        self.run.assert_not_called()

    def test_prerelease_leaves_existing_versions_alone(self):
        self.github.return_value = {"v0.7.3": {"draft": False}}
        release.publish_github("0.7.4-rc.1")
        self.run.assert_called_once()
        self.assertIn("--prerelease", self.run.call_args.args[0])
        with self.assertRaises(ValueError):
            release.older_versions("0.7.4-rc.1", ["0.7.3"])

    def test_missing_or_corrupt_asset_prevents_deletion(self):
        prior = {"v0.7.3": {"id": 1, "draft": False}}
        live = dict(prior, **{"v0.7.4": {"draft": False, "prerelease": False, "assets": []}})
        self.github.side_effect = [prior, live]
        with patch.object(Path, "read_bytes", return_value=b"asset"), self.assertRaises(ValueError):
            release.publish_github("0.7.4")
        self.run.assert_called_once()
        self.assertEqual(self.run.call_args.args[0][:3], ["gh", "release", "create"])

    @staticmethod
    def uploaded_release():
        names = ["reserving-kernels-0.7.4-" + suffix for suffix in
                 ("windows-x64.xll", "wasm32.wasm", "wasm32.wasm.gz")] + ["SHA256SUMS.txt"]
        digest = "sha256:" + hashlib.sha256(b"asset").hexdigest()
        assets = [{"name": n, "digest": digest, "state": "uploaded"} for n in names]
        return {"draft": False, "prerelease": False, "assets": assets}

    def test_newer_release_appearing_during_upload_stops_cleanup(self):
        prior = {"v0.7.3": {"id": 1, "draft": False}}
        after = {**prior, "v0.7.4": self.uploaded_release(), "v0.7.5": {"draft": False}}
        self.github.side_effect = [prior, after]
        with patch.object(Path, "read_bytes", return_value=b"asset"), \
                self.assertRaisesRegex(ValueError, "Newer stable release 0.7.5"):
            release.publish_github("0.7.4")
        self.run.assert_called_once()

    def test_confirmed_upload_only_removes_older_published_tags(self):
        before = {"v0.7.3": {"id": 1, "draft": False}, "v0.7.0": {"id": 2, "draft": True},
                  "v0.8.0-beta": {"id": 3, "draft": False}, "nightly": {"draft": False}}
        after = {**before, "v0.7.4": self.uploaded_release()}
        self.github.side_effect = [before, after]
        with patch.object(Path, "read_bytes", return_value=b"asset"):
            self.invoke("github", "push", "refs/tags/v0.7.4")
        self.assertEqual(self.run.call_count, 2)
        self.run.assert_called_with(["gh", "release", "delete", "v0.7.3", "--yes"], check=True)

    def test_yanked_target_and_registry_errors_stop_cleanup(self):
        self.registry.return_value = {"0.7.3": False, "0.7.4": True}
        with self.assertRaises(ValueError):
            release.publish_crate("0.7.4")
        self.registry.side_effect = OSError("unavailable")
        with self.assertRaises(OSError):
            release.publish_crate("0.7.4")
        self.run.assert_not_called()

    def test_publish_waits_for_active_version_before_yanking(self):
        old = {"0.7.2": True, "0.7.3": False}
        self.registry.side_effect = [old, old, {**old, "0.7.4": False, "0.8.0-beta": False}]
        self.invoke("crates", "push", "refs/tags/v0.7.4")
        self.assertEqual(self.run.call_count, 2)
        self.assertEqual(self.run.call_args_list[0].args[0][:2], ["cargo", "publish"])
        self.run.assert_called_with(
            ["cargo", "yank", "--registry", "crates-io", "--version", "0.7.3"], check=True)

    def test_stale_or_never_visible_after_publish_cannot_yank(self):
        for update in [{}, {"0.7.4": False, "0.7.5": False}]:
            self.run.reset_mock()
            self.registry.side_effect = [{"0.7.3": False}] + [update] * 6
            with self.assertRaises(ValueError):
                release.publish_crate("0.7.4")
            self.run.assert_called_once()
            self.assertEqual(self.run.call_args.args[0][:2], ["cargo", "publish"])


if __name__ == "__main__":
    unittest.main()
