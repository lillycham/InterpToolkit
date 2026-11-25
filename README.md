# InterpToolkit

Reusable infrastructure for SAE feature and native neuron basis interpretability research, with a local file-based experiment store and browser viewer.

## Architecture

- **Models & Sites (`interptoolkit.sites`, `interptoolkit.adapter`)**: `Site(kind, layer, loop)` addresses residual, MLP input/activation/output, and attention sites with first-class loop indexing for looped transformers. `PyTorchModuleAdapter` handles hook lifecycle and pass counting; built-in adapters cover Hugging Face `AutoModelForCausalLM`, `ilo-toki-lili` (`TokiLlamaAdapter`), and `looped-transformers` (`LoopedLMAdapter`).
- **Unified Basis (`interptoolkit.basis`, `interptoolkit.sae`)**: Both `NeuronBasis` (native MLP neurons with optional matched-$L_0$ top-$k$ / keep-fraction masking) and `SAEBasis` (in-house `TopKSAE` trainer plus unified loader for `tiny-lm`, SAELens, Gemma Scope, EleutherAI `sparsify`, and Qwen-Scope) implement the same `Basis` protocol.
- **Metrics & Interventions (`interptoolkit.corpus`, `interptoolkit.metrics`, `interptoolkit.intervene`)**: Batched activation collection, faithfulness frontiers ($\Delta\text{NLL}$, KL, $R^2$ vs. $L_0$), basis overlap vs. random null, temporal loop overlap, polysemanticity (`intra_cos`, `sv1_frac`, greedy cosine modes, $\exp(H)$, bimodal domain mix), direct unembed `max_z`, token purity, contrastive Cohen's $d$, and unit ablation / scaled steering with KL guardrails.
- **Run Store, Labeling & Local UI (`interptoolkit.store`, `interptoolkit.ui`)**: Runs write plain JSON/JSONL directories under `~/.local/share/interptoolkit/runs` (respecting `$XDG_DATA_HOME` and `$INTERPTOOLKIT_RUNS`), indexed into a rebuildable SQLite cache. Per-unit labels live in a sibling `labels.json` (editable inline in the UI or via MCP) and export cleanly to `feature-sky`'s `{id: label}` JSON format.
- **Feature Sky Integration (`interptoolkit.sky`)**: `feature-sky` is wired in as a separate flake input (`flake = false`). `export_sky_layout()` exports 3-D star layouts (`layout.json` and `features_L*.json`) for both SAE features and native neurons into `<run>/artifacts/sky/`, and `interptoolkit ui` mounts the viewer at `/sky/<study>/<run_id>/` with live `labels.json` overlay.
- **MCP Server (`interptoolkit.mcp`)**: Zero-dependency stdio MCP server (`python -m interptoolkit mcp`) so agents can browse studies/runs, query unlabeled units, inspect full unit cards, and write labels directly back to `labels.json`.

## Quick start

```sh
nix develop
python -m pytest -q
```

Run the example Toki Pona SAE-vs-neurons study (logs to `~/.local/share/interptoolkit/runs`):

```sh
nix develop -c python examples/toki_pona_sae_vs_neurons.py
```

Launch the local experiment & unit viewer:

```sh
nix develop -c python -m interptoolkit ui --port 8780
```

Start the stdio MCP server (for agent auto-interp & labeling):

```sh
nix develop -c python -m interptoolkit mcp
```

## Using from another repo

Add `InterpToolkit` as a flake input and apply `interptoolkit.overlays.default` to expose `ps.interptoolkit` in your Python package set (same pattern as `suzunaan`).
