# Maintaining PDFidelity Translator

## Provenance and license

- Repository: <https://github.com/andygeek/pdfidelity-translator>
- Upstream: <https://github.com/PDFMathTranslate-next/PDFMathTranslate-next>
- Starting commit: `f8dffcf4c3a33b254391d43514439b975ce8d966` (pdf2zh-next 2.9.0).
- Derivative established: **2026-10-10**.
- Original authors, history, copyright notices, and `LICENSE` are retained. This derivative and its modifications use **AGPL-3.0**.

This is an independent public repository with the upstream Git history. The account already has `andygeek/PDFMathTranslate` in the same GitHub fork network, so a second GitHub fork in that network could not be created under the requested name without repurposing the existing repository. That original fork is preserved. The `upstream` remote provides the usual Git fetch/merge workflow for this copy.

The repository is named `pdfidelity-translator`; the distribution remains `pdf2zh-next`, the import remains `pdf2zh_next`, and the commands remain `pdf2zh`, `pdf2zh2`, and `pdf2zh_next`. Existing upstream PyPI packages and hosted Docker images do not contain our modifications.

## Developing with our engine

Clone both repositories as siblings:

```bash
git clone https://github.com/andygeek/pdfidelity-engine.git
git clone https://github.com/andygeek/pdfidelity-translator.git
cd pdfidelity-translator
uv sync --python 3.12
```

`tool.uv.sources` selects `../pdfidelity-engine` as an editable BabelDOC dependency. Changes to either checkout are available in this development environment. Python 3.10 through 3.13 remain supported by the project metadata; Python 3.12 is used in this setup example.

The sibling engine must be present for `uv sync`. `pip install` and installation without uv's source configuration can select the upstream BabelDOC package instead. For our combined development, use the sibling layout and the command above.

Keep provider/model integration, translation configuration, and the CLI/API adapter here. Parsing, formulas, fonts, and PDF reconstruction changes belong in [pdfidelity-engine](https://github.com/andygeek/pdfidelity-engine).

## Container build configuration

The Dockerfile installs this checkout and the PDFidelity engine at commit `e6c3adc8c1d54d8ce53b252e8b3b3402c568fc25` (engine `main`: BabelDOC 0.6.4 with the PDFidelity engine changes). `PDFIDELITY_ENGINE_REV` is the build argument that selects the engine revision. To adopt a later engine change, update the argument default to its full commit SHA. Release builds should use reviewed, immutable commits rather than a moving branch.

The legacy `pymupdf<1.25.3` cap was incompatible with BabelDOC 0.6.4, which requires `pymupdf>=1.26.7`. Both package constraints now agree, and the BabelDOC lower bound is 0.6.4. The Dockerfile no longer replaces our engine with an unpinned PyPI upgrade or uses a random cache-breaking request.

This Dockerfile has not been built or deployed. The dependency and Docker changes still require runtime validation before deployment.

## Production revision

Since 2026-11-07, PDFidelity's translation workers run commit [`7a69299e4db7182caa95986514eebdb358dfc10c`](https://github.com/andygeek/pdfidelity-translator/commit/7a69299e4db7182caa95986514eebdb358dfc10c) (pdf2zh-next 2.9.0 with the 2026-11-07 changes recorded below) together with engine commit [`2c14c28d561a20b2bd26d31e2d367209ae5681ec`](https://github.com/andygeek/pdfidelity-engine/commit/2c14c28d561a20b2bd26d31e2d367209ae5681ec) (BabelDOC 0.6.2). The worker image copies both source trees over the pdf2zh-next 2.9.0 and BabelDOC 0.6.2 packages of its pinned base image; it does not use this repository's Dockerfile.

Since 2026-11-09, both translation workers also run `pdf2zh_next/figure_text.py` (enabled with `TRANSLATE_FIGURES=true`) and `pdf2zh_next/rotated_text.py` (enabled with `TRANSLATE_ROTATED=true`) from the `feat/rotated-text` branch: commit [`a843b0a5e04ae1160383a3b7e8121bdbeb2b90bd`](https://github.com/andygeek/pdfidelity-translator/commit/a843b0a5e04ae1160383a3b7e8121bdbeb2b90bd) since 2026-11-15, and commit [`f567baef9ebc91d1211392b58fbaf6ba58bf1446`](https://github.com/andygeek/pdfidelity-translator/commit/f567baef9ebc91d1211392b58fbaf6ba58bf1446) before that. That branch is the production commit above plus these two modules; the worker image copies them over the same base. Since 2026-11-20 the engine in the image is commit [`fe2d204872459534469094856eb488fe46dfa83a`](https://github.com/andygeek/pdfidelity-engine/commit/fe2d204872459534469094856eb488fe46dfa83a) (commit [`1041a9713a532033ba0ae8da09b986365ecdea8d`](https://github.com/andygeek/pdfidelity-engine/commit/1041a9713a532033ba0ae8da09b986365ecdea8d) from 2026-11-15); the translator modules did not change. Update this section with every production change. GitHub Actions are disabled initially; inherited release/package workflows remain available for later adaptation.

## Incorporating upstream changes

The local project checkout already has `origin` pointing here and `upstream` pointing to PDFMathTranslate-next/PDFMathTranslate-next. For a fresh clone, configure:

```bash
git remote add upstream https://github.com/PDFMathTranslate-next/PDFMathTranslate-next.git
git remote set-url --push upstream https://example.invalid/upstream-read-only
git config remote.pushDefault origin
```

Bring upstream changes into our history:

```bash
git switch main
git fetch upstream --tags
git merge upstream/main
```

Resolve and review conflicts while retaining our modifications, including the engine source and compatible dependency constraints. Commit the resulting changes and push to `origin`. Record each imported upstream revision and behavioral change here. The invalid push URL prevents accidental pushes to upstream; fetching still uses the original GitHub URL.

## Releases and network use

Keep fork changes identifiable and retain AGPL and copyright notices. For a modified version offered over a network, prominently offer users free access to its corresponding source, including required build/install/run scripts. The source must match the deployed revision; a public repository alone does not identify that revision. See `LICENSE`, especially sections 1, 4, 5, and 13.

## Modification record

### 2026-10-10

- Established the public PDFidelity derivative with upstream history intact.
- Added fork identity, provenance, maintenance instructions, and modification notices.
- Updated package maintainer and repository URLs while preserving original authors, package name, version, CLI commands, and license.
- Configured editable sibling-engine development with uv.
- Aligned BabelDOC and PyMuPDF version constraints with our engine baseline.
- Configured Docker to install a pinned commit of our engine and removed the upstream-only upgrade/cache-busting steps.

### 2026-11-07

- Added `groq_reasoning_effort`, `groq_temperature` and `groq_max_completion_tokens` (default 16384, because gpt-oss counts reasoning tokens against that limit) to the Groq settings.
- Treated empty content or `finish_reason=length` as an incomplete completion and retried it, together with timeouts, connection errors and 5xx responses, up to three times.

### 2026-11-08

- Pinned the Dockerfile to engine commit `e6c3adc8c1d54d8ce53b252e8b3b3402c568fc25`, which includes the engine changes of 2026-11-07.

### 2026-11-09

- Added `pdf2zh_next/figure_text.py` on the `feat/figure-text-ocr` branch. After the PDF is translated, it reads the text inside raster figures with Tesseract OCR, translates the labels with Groq and writes them over the original image, using each label's background color. It runs only for source languages en, es, pt, fr, de and it, and for Latin-script target languages. It skips images that cover most of the page (scans).
- Extended the same module (commit `1b925a59`) to diagrams that draw boxes and arrows as vector graphics and put each label in its own small image. Those labels are read with OCR, translated together, covered with vector shapes in the colour behind them and rewritten as PDF text that fits each box.
- Added `pdf2zh_next/rotated_text.py` on the `feat/rotated-text` branch for text printed sideways (tables on their side, vertical labels), which the engine does not translate. Before the engine runs, a copy of each such page is appended, turned so the text reads horizontally; after it, the translated text of the copy is laid over the real page, turned back, and the copies are deleted.

### 2026-11-15

- Added an `unrotate` step to `pdf2zh_next/rotated_text.py`, run by the worker before the sideways-text step: pages shown turned through `/Rotate` are laid out the way they are shown, so the engine reads their text horizontally and translates it. Until now the engine read those pages on their side and left them untranslated. Cropped pages with `/Rotate` are left as they are.
