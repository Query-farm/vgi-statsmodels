<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Regression with Inference (p-Values, CIs) & Hypothesis Tests in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-statsmodels/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-statsmodels/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-statsmodels/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-statsmodels?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/statsmodels/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-statsmodels</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **regression with full
statistical inference** and **hypothesis tests** to DuckDB/SQL: OLS / logistic /
GLM regression (coefficients, standard errors, p-values, confidence intervals),
whole-model fit statistics, two-sample t-tests, and the Augmented Dickey-Fuller
stationarity test — backed by [statsmodels](https://www.statsmodels.org/) and
[patsy](https://patsy.readthedocs.io/) (both BSD).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/statsmodels/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'statsmodels' AS statsmodels (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-statsmodels@v0.5.0 vgi-statsmodels'
);

-- Fit y ~ x by OLS and read each term's coefficient and p-value.
SELECT term, round(coef, 3) AS coef, round(p_value, 6) AS p_value
FROM statsmodels.main.ols(
  (SELECT * FROM (VALUES (1,5.1),(2,7.9),(3,11.2),(4,13.8)) AS t(x, y)),
  formula := 'y ~ x'
)
ORDER BY term;

-- Report the R-squared goodness-of-fit for an OLS model of y on x.
SELECT round(value, 4) AS r_squared
FROM statsmodels.main.model_stats(
  (SELECT * FROM (VALUES (1,5.1),(2,7.9),(3,11.2),(4,13.8)) AS t(x, y)),
  formula := 'y ~ x'
)
WHERE statistic = 'r_squared';

-- Fit a Poisson GLM of count y on x and read the log-rate coefficient on x.
SELECT term, round(coef, 3) AS coef
FROM statsmodels.main.glm(
  (
    SELECT * FROM (
      VALUES (1,1),(2,2),(3,2),(4,4),(5,5),(6,7),(7,9),(8,12)
    ) AS t(x, y)
  ),
  formula := 'y ~ x',
  family := 'poisson'
)
WHERE term = 'x';
```

## Documentation

- **[Orchard: Regression with Inference (p-Values, CIs) & Hypothesis Tests](https://query.farm/products/orchard/connectors/statsmodels/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/statsmodels/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make check      # everything CI runs: lint, unit tests, SQL tests
make test-unit  # unit + in-process tables + Client RPC tests
make test-sql   # haybarn-unittest SQL end to end (authoritative)
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
