# Intelligence Grouting

Intelligent prediction of unit grout take for karst dam-foundation curtain
grouting, combining sequence decomposition with deep sequence models.

Curtain grouting is a key anti-seepage measure for dams built on karst
foundations. How much grout a given section will take (the *unit grout take*)
depends on fracture development, grouting pressure, slurry properties and
construction sequence, and is traditionally estimated from experience. This
project studies data-driven prediction of unit grout take from field
monitoring records, to support grouting design and construction decisions.

## Status

This is the public showcase repository of an ongoing research project.
It contains a runnable demo on **synthetic data only**. The full research
code and field data will be open-sourced after the related paper is
published; no unpublished results or project data are included here.

## Approach (overview)

1. **Sequence construction** — grouting records are organised into
   multivariate sequences per grouting section.
2. **Decomposition** — each sequence is decomposed into components at
   different time scales, separating trend from fluctuation.
3. **Sequence modelling** — recurrent models (GRU family) learn the
   mapping from construction and geological covariates to unit grout take.
4. **Evaluation** — predictions are assessed with frozen test protocols
   and compared against simple, interpretable baselines.

## Demo

A minimal, self-contained demo on synthetic data:

```bash
pip install -r requirements.txt
python demo/synthetic_demo.py
```

The demo generates a synthetic multivariate sequence, builds sliding-window
samples, trains a small GRU regressor, and reports RMSE/MAE on a held-out
split. It illustrates the data pipeline and modelling interface only; it is
not the research model and uses no real grouting data.

## Repository layout

```
demo/                  synthetic-data demo
.github/               issue templates
CONTRIBUTING.md        contribution guide
LICENSE                MIT
```

## Contributing

Issues and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
Please do not include any real project or field data in issues.

## License

MIT — see [LICENSE](LICENSE).

---

中文说明见 [README.zh-CN.md](README.zh-CN.md)。
