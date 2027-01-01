# diffeqrust

A fast ODE and DAE solver written in Rust, with a Python package. How the code fits together: [docs/how-it-works.md](docs/how-it-works.md), read it before a first change.

## Rules

- The code should also teach. Short functions, plain names, brief doc comments, the paper for every method.
- Write every decision about design or public names in `docs/decisions.md`, with the reason. Discuss interfaces first, with short examples.
- Not a port of another package. Methods come from papers. Our licence is AGPL-3.0, and a separate licence is also offered: code or numbers from elsewhere need a permissive licence, a comment that names the source, and its text in `licenses/`. KLU and UMFPACK (LGPL, GPL): only their papers. An idea that we saw in another package also gets a comment: the package, the function and the paper.
- What matters most: batches, events, DAEs, threads, error control. Population balances and PDEs come later.
- Crates are welcome where a measurement shows that they are clearly faster or make the code clearly simpler.
- No abstraction or option that nothing uses yet.

## Where things are

| Folder | What |
|---|---|
| `crates/bde/` | The solver. One loop per family (`bdf`, `rosenbrock`, `dirk`, `radau`, `explicit`), shared parts in `track`, `linear`, `start`, `solve`. Derivatives: forwards in `sens`, backwards in `tape`, and `*_sens` for each family |
| `crates/lu/` | Sparse LU: ordering, plan, factorisation, batches of four |
| `crates/models/` | Test problems |
| `crates/capi/`, `python/` | C interface and Python package |
| `workflows/` | Fits that use the package, as scripts. Only public names |
| `bench/` | The quick benchmark, and the models of the large comparison, which the tests use |
| `docs/` | Guides and details by subject. The index is [docs/README.md](docs/README.md). |
| `site/` | Makes web pages of `docs/`: `site/build.sh`, then `python3 -m http.server -d build/site`. In Blood, which only this folder needs. `site/live` is the solver in the browser, for the plots |

`Problem` in `crates/bde/src/problem.rs` is what a solver may ask of a model. For models from Python, `crates/capi/src/prepared.rs` answers with compiled functions.

## Checks before a commit

```sh
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
./build.sh && cd python && uv run --group dev pytest -q . ../workflows     # Python loads the built file, not the source
python3 bench/quick.py       # half a minute: slower or less accurate than the baseline?
```

## Documentation

- The guides, which are all pages above "Inside" in the index, say what is true now. A change that makes one wrong also changes it, in the same commit. History belongs in `decisions.md`.
- Tests run the examples from the pages: `python/test_examples_page.py` those of the guides, `examples.md` and the front page, with what they print; `python/test_api_page.py` those of `python.md` and `all-methods.md`; and `cargo test` those of `rust.md`. `python/test_links.py` follows the links between all pages.
- A measured time has its date and what measured it.
- One page for each question of a user. `getting-started.md` stays short, and `python.md` is for looking things up.
- A guide stands on its own: its first program is complete, and the next ones go on from it. What the package cannot do yet is said once, in `getting-started.md`.
- A new page goes into the index, and into `MENU` in `site/main.blood`, in the same section and order. Only those become web pages; links to others go to GitHub. Plain Markdown only, no HTML: the site escapes it.
- What the site makes of plain Markdown: a link to `glossary.md#word` shows the meaning at the pointer; neighbouring blocks such as ```` ```sh uv ```` and ```` ```sh pip ```` become one with a choice; a table whose first column is "Kind", in `timings.md`, becomes a chart.
- What a page has only on the web, such as a plot, is a file in `site/parts`, and `PARTS` in `site/main.blood` says where it goes.
- `.github/workflows/pages.yml` publishes the site. It runs on a push to `main` that changes the pages, and by hand.

## Benchmarks

- `bench/quick.py` needs `egfr.net`: `$NETS` names its folder. If it is worse for a good reason, say so in the commit and run it with `--save`.
- The comparison with other packages is not in this repository yet.
- Compare the same method across packages, at equal error. Never give a ratio between different methods. Report the error with every time, and never claim a speedup from a busy machine.
