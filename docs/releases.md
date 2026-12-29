# Releases

Publication is disabled in gha.config.yaml. The outer bootstrap initializer creates
local commits only. It never creates remotes, pushes, tags or publishes.

Work goes to `develop` and needs green CI there. Releases are made from `master`.

During development, the distribution version is 6.0.0.dev0. Check the existing
age-ml package ownership and release line before establishing the first stable
release; 6.0.0 is the planned breaking replacement of the inspected 5.8.2 baseline.

At the S10 release gate:

1. Pass the API/schema, evaluation, recovery, installed-wheel and benchmark-consumer gates.
2. Establish package publication credentials.
3. Prepare, validate and publish the chosen first stable version.
4. Tag the actual released commit with the configured v-prefixed version tag.
5. Enable the generated semantic-release configuration against that real baseline.

Fresh Git history has no semantic-release baseline. The pyproject version alone
does not establish one. Do not create a historical tag on unrelated new code.

Subsequent versions come from Conventional Commits and release tooling. Keep
pyproject.toml as the version source; __version__ reads installed metadata.
