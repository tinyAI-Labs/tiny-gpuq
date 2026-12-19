# Open-source release checklist

Copy this list into a release issue or pull request. Record the commit and evidence for each check. Opening a PR, changing visibility and uploading a package are separate decisions.

Based on the [Open Source Guides pre-launch checklist](https://opensource.guide/starting-a-project/#your-pre-launch-checklist) and [GitHub's visibility guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility).

## Before pushing a branch

- [ ] Inspect each outgoing commit, including removed files, messages, author and committer addresses, signing identities, tags, submodules and large files. Push only the reviewed branch.
- [ ] Scan history with Gitleaks and manually review matches. Check fixtures and generated files for credentials, private paths, hostnames, data and model outputs.
- [ ] If sensitive material appears, stop. Revoke exposed credentials and coordinate cleanup of all affected history. A deletion commit leaves earlier copies accessible.
- [ ] Verify rights to contribute. Review dependencies, copied code, bundled assets and any attribution or notice requirements. Check the Apache-2.0 text and metadata.
- [ ] Read the PR title, body and proposed CI output as public material.

## Before changing visibility

- [ ] Confirm authorization to publish all previously internal code. Confirm the public name and maintainers.
- [ ] From a fresh clone, list remote heads and tags. Review every reachable revision again, including changes since the PR review.
- [ ] Review issues, closed PRs, comments, attachments, release assets, wiki pages, Actions history, logs and artifacts. Check for links to internal resources.
- [ ] Review collaborators, branch rules, deploy keys, workflow permissions, secrets, environments and runners. Keep untrusted contributions away from credentials and private runners.
- [ ] Verify installation, CLI examples, contribution guide, conduct policy, license and support channels. Arrange a monitored private contact for reports.
- [ ] Run the Python matrix and installed-wheel test on a clean checkout. Verify SSH submission, monitoring and fetching on a disposable queue.
- [ ] Obtain explicit approval for public visibility. After the change, verify anonymous access, enable private vulnerability reporting and check secret scanning and push protection where available.

Use a fresh audit clone and keep the following output private.

```sh
git fetch origin --tags
git ls-remote origin
git log --all --format=fuller --stat
git rev-list --objects --all
gitleaks git --log-opts="--all" --redact .
```

## Before a package release

- [ ] Confirm the distribution name, registry, version, changelog and support policy. Check for collisions with the `gpuq` executable.
- [ ] Keep `Private :: Do Not Upload` until registry publication is approved. Remove it in the reviewed release commit.
- [ ] Build the source archive and wheel from the release commit. Inspect their file lists, metadata, license and entry point. Install the wheel without dependencies and run the smoke test.
- [ ] Tag only the tested commit. Publish through the approved registry workflow and verify installation from the registry in a clean environment.

## Existing installations

Start with a fresh queue root and keep the previous runner available until its work has drained. The standalone client pins full Git IDs. It provides no migration for a live queue or older job definitions. Keep project-specific recipes in the project that owns them.
