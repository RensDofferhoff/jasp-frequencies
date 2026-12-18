# jasp-frequencies

Classical and Bayesian Binomial, Multinomial, A/B Test, Contingency Tables, and Log-Linear Regression module for NEO JASP (Python SDK + jasp-graphs + jaspbayes-rs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs) + [`jasp-stats/jaspBayesCore`](https://github.com/jasp-stats/jaspBayesCore).

## Analyses Included
- `BinomialTest`
- `MultinomialTest`
- `ContingencyTables`
- `RegressionLogLinear`
- `BinomialTestBayesian`
- `ABTestBayesian`
- `MultinomialTestBayesian`
- `InformedMultinomialTestBayesian`
- `InformedBinomialTestBayesian`
- `ContingencyTablesBayesian`
- `RegressionLogLinearBayesian`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-frequencies.git

# Run module test suite
pytest tests
```
