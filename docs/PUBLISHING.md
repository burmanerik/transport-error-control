# Publishing this repository

The supplied AAMS author guidelines specify EMSS submission of chapter files
and supplementary video. They do not specify where source code should be
hosted or a code-upload category. The editor can confirm whether an additional
code ZIP should accompany the chapter through EMSS.

Suggested repository name: `transport-error-control`.
Suggested description: "Reproducibility code and numerical data for adaptive
error control of transport equations: saturation, stabilization and residual
certification."

## Author choices before public release

Select the GitHub owner and repository visibility. Choose the code/data
licence and add its text as LICENSE; this prepared package does not grant a
new licence on the author's behalf. Confirm that the released version is the
one to cite in the chapter. Add the actual repository URL to CITATION.cff as
`repository-code` after creation. Add publication identifiers when assigned.

## Upload with GitHub CLI

The prepared directory is an initialized local Git repository. Review the files,
then run from its root (replace OWNER with the intended account):

```sh
git add .
git commit -m "Prepare transport review reproducibility package"
gh auth login
gh repo create OWNER/transport-error-control --private --source=. --push   --description "Code and data for adaptive error control of transport equations"
```

The command creates a private repository for review. Choose public visibility
when ready to release, and create a versioned release corresponding to the
chapter. Record the version/tag or commit in the chapter's code-availability
statement. An archival DOI can be added when an archived software release
has been deposited; no DOI or public URL has yet been assigned here.

## Code-availability wording after publication

"The source code, saved numerical results and meshes, and instructions for
reproducing the figures and verification experiments are available at
[repository URL], version [release tag/commit]."

Replace the bracketed fields with verified identifiers before inserting this
statement in the manuscript. The current chapter has not been changed to
claim that a public repository already exists.
