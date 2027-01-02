# diffeqrust

A fast ODE and DAE solver written in Rust, with a Python package. How the code fits together: [docs/how-it-works.md](docs/how-it-works.md), read it before a first change.

## Rules

- The code should also teach. Short functions, plain names, brief doc comments, the paper for every method.
- A type is named by its role, and the name has to be true of everything that uses it: `SolverCache`, `EventTracker`, `LinearSolverSelector`. No metaphors, and no name that another type already has in any crate.
- The usual words of the field come first, and one thing has one name everywhere: `jac` and `jac_pattern` for df/dy, `param_jac` for df/dp, `mass_matrix`, `time_derivative`, `hessian_product`, `error_weights`, `y_new`, `linear_rhs`, `residual`. Single letters only as in the papers: `t`, `y`, `h`, `k`, `c`.
- Write every decision about design or public names in `docs/decisions.md`, with the reason. Discuss interfaces first, with short examples.
- Not a port of another package. Methods come from papers. Our licence is AGPL-3.0, and a separate licence is also offered: code or numbers from elsewhere need a permissive licence, a comment that names the source, and its text in `licenses/`. KLU and UMFPACK (LGPL, GPL): only their papers. An idea that we saw in another package also gets a comment: the package, the function and the paper.
- What matters most: batches, events, DAEs, threads, error control. Population balances and PDEs come later.
- Crates are welcome where a measurement shows that they are clearly faster or make the code clearly simpler.
- A file names what it imports. No `use crate::*`; only tests take everything of the file they test.
- No abstraction or option that nothing uses yet.

## Where things are

| Folder | What |
|---|---|
| `crates/bde/` | The solver. `methods/` has one loop per family (`bdf`, `rosenbrock`, `dirk`, `radau`, `explicit`), and `auto`, which goes from one to another; they share `linear/` and `stepping/`. `derivatives/`: forwards in `sens`, backwards in `tape`, and `*_sens` for each family |
| `crates/lu/` | Sparse LU: ordering, plan, factorisation, batches of four |
| `crates/models/` | Test problems |
| `crates/capi/`, `python/` | C interface and Python package. `python/diffeqrust/compile/` makes machine code of a model; the files around it are what users call |
| `workflows/` | Fits that use the package, as scripts. Only public names |
| `skills/diffeqrust/` | What a coding agent reads to use the package. A change of a public name or option changes it too; `python/tests/test_skill.py` runs its programs |
| `docs/` | Guides and details by subject. The index is [docs/README.md](docs/README.md). |
| `site/` | Makes web pages of `docs/`: `site/build.sh`, then `python3 -m http.server -d build/site`. In Blood, which only this folder needs. `site/live` is the solver in the browser, for the plots |

`OdeProblem` in `crates/bde/src/problem.rs` is what a solver may ask of a model. For models from Python, `crates/capi/src/model.rs` answers with compiled functions.

## Checks before a commit

```sh
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
uvx ruff check --config python/pyproject.toml python workflows
./build.sh && cd python && uv run --group dev pytest -q tests ../workflows     # Python loads the built file, not the source
cd .. && uvx pyright -p python --pythonpath python/.venv/bin/python     # After the tests, as they install what it reads
```

## Documentation

- The guides, which are all pages above "Inside" in the index, say what is true now. A change that makes one wrong also changes it, in the same commit. History belongs in `decisions.md`.
- Tests run the examples from the pages: `python/tests/test_examples_page.py` those of the guides, `examples.md` and the front page, with what they print; `python/tests/test_api_page.py` those of `python.md` and `all-methods.md`; and `cargo test` those of `rust.md`. `python/tests/test_links.py` follows the links between all pages.
- A measured time has its date and what measured it.
- One page for each question of a user. `getting-started.md` stays short, and `python.md` is for looking things up.
- A guide stands on its own: its first program is complete, and the next ones go on from it. What the package cannot do yet is said once, in `getting-started.md`.
- A new page goes into the index, and into `MENU` in `site/main.blood`, in the same section and order. Only those become web pages; links to others go to GitHub. Plain Markdown only, no HTML: the site escapes it.
- What the site makes of plain Markdown: a link to `glossary.md#word` shows the meaning at the pointer; neighbouring blocks such as ```` ```sh uv ```` and ```` ```sh pip ```` become one with a choice; a table whose first column is "Kind", in `timings.md`, becomes a chart.
- What a page has only on the web, such as a plot, is a file in `site/parts`, and `PARTS` in `site/main.blood` says where it goes.
- `.github/workflows/pages.yml` publishes the site. It runs on a push to `main` that changes the pages, and by hand.

## Benchmarks

- They are in a repository of their own, which is not public yet: a quick check of steps, errors and instructions, one version against another, and the comparison with other packages. A change to a solver passes the quick check there before it is merged.
- Compare the same method across packages, at equal error. Never give a ratio between different methods. Report the error with every time, and never claim a speedup from a busy machine.
