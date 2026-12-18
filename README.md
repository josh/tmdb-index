# tmdb-index

An enhanced version of the [TMDB Daily ID Export](https://developer.themoviedb.org/docs/daily-id-exports) with IMDb, TVDB and Wikidata IDs, stored as [parquet files](https://parquet.apache.org/).

Each run reads the IDs that TMDB lists as changed, marks which IDs are in the daily export, then fetches external IDs for the changed rows, some rows that were never retrieved and the oldest rows.

```
>>> import polars as pl
>>> pl.read_parquet("https://josh.github.io/tmdb-index/tmdb-movie.parquet").filter(pl.col("imdb_numeric_id") == 111161)
┌──────────┬─────────────┬──────────────┬──────────────────┬────────────────┬─────────────────────────────┬───────────────────────┬───────────────────────────┐
│ id (u32) ┆ date (date) ┆ adult (bool) ┆ in_export (bool) ┆ success (bool) ┆ retrieved_at (datetime[ns]) ┆ imdb_numeric_id (u32) ┆ wikidata_numeric_id (u32) │
╞══════════╪═════════════╪══════════════╪══════════════════╪════════════════╪═════════════════════════════╪═══════════════════════╪═══════════════════════════╡
│ 278      ┆ 2023-03-05  ┆ false        ┆ true             ┆ true           ┆ 2023-03-05 16:04:53         ┆ 111161                ┆ 172241                    │
└──────────┴─────────────┴──────────────┴──────────────────┴────────────────┴─────────────────────────────┴───────────────────────┴───────────────────────────┘
```

There is one index per type:

- <https://josh.github.io/tmdb-index/tmdb-movie.parquet>
- <https://josh.github.io/tmdb-index/tmdb-tv.parquet>
- <https://josh.github.io/tmdb-index/tmdb-person.parquet>

## Schema

Rows are sorted by `id`, with one row for every ID from 0 to the largest known.

| Column | Type | Description |
| --- | --- | --- |
| `id` | uint32 | TMDB ID. |
| `date` | date | Last day TMDB listed the ID as changed. |
| `adult` | bool | Whether TMDB marks the ID as adult. |
| `in_export` | bool | Whether the ID is in the latest daily export. Movies also count the collection export. |
| `success` | bool | Whether the last external ID fetch found the ID. |
| `retrieved_at` | timestamp (ns) | When external IDs were last fetched, in UTC. |
| `imdb_numeric_id` | uint32 | IMDb ID without the `tt` or `nm` prefix. |
| `tvdb_id` | uint32 | TVDB ID. Only in the TV index. |
| `wikidata_numeric_id` | uint32 | Wikidata ID without the `Q` prefix. |

## Usage

```sh
go install github.com/josh/tmdb-index@latest
TMDB_INDEX_URL=https://josh.github.io/tmdb-index/tmdb-movie.parquet \
  TMDB_TYPE=movie \
  TMDB_API_KEY=... \
  tmdb-index tmdb-movie.parquet
```

`TMDB_API_URL` can point at an authenticating proxy that adds `api_key` itself, so the job never holds the key. `TMDB_API_KEY` can then be left unset.

The updated index is written to `FILE`. The existing index is read from `TMDB_INDEX_URL`, or from `FILE` itself when unset. A missing local file starts an empty index, but any HTTP error fails the run.

Changes are read from the day before the last recorded one through yesterday in UTC. With daily runs, each day is read three times so that late entries leave no gaps. Today is left for the next run, so each change is fetched once. A row that fails to fetch keeps its old values and is retried on the next run if it changed. Ten failures in a row fail the run without writing the index.

## Configuration

| Environment variable | Flag | Description |
| --- | --- | --- |
| | `FILE` | Output parquet path. Required. |
| `TMDB_TYPE` | `-tmdb-type` | `movie`, `tv` or `person`. Required. |
| `TMDB_INDEX_URL` | `-tmdb-index-url` | URL or local path of the existing index. Defaults to `FILE`. |
| `TMDB_API_KEY` | | TMDB API key. Required unless `TMDB_API_URL` points at a proxy that adds it. |
| `TMDB_API_URL` | `-tmdb-api-url` | Alternate TMDB API base URL, such as an authenticating proxy. Defaults to `https://api.themoviedb.org`. |
| `TMDB_BACKFILL_LIMIT` | `-backfill-limit` | Maximum never retrieved rows to fetch. Defaults to 10. |
| `TMDB_REFRESH_LIMIT` | `-refresh-limit` | Number of oldest rows to refresh. Defaults to 10. |
| `TMDB_DAYS_LIMIT` | `-days-limit` | Maximum days of changes to read. Defaults to 30. Use at least 3, since two earlier days are read again. |
| `DRY_RUN` | `-dry-run`, `-n` | Do everything except write the index. |
| | `-v` | Enable verbose logging. |
| | `-version`, `-V` | Print the version. |
