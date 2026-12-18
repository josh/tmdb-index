package main

import (
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/parquet-go/parquet-go"
)

func date(y int, m time.Month, d int) day {
	return dayOf(time.Date(y, m, d, 0, 0, 0, 0, time.UTC))
}

func emptyIndex(n int) index {
	return index(nil).grow(n)
}

func ids(idx index) []uint32 {
	var ids []uint32
	for _, r := range idx {
		ids = append(ids, *r.ID)
	}
	return ids
}

func countRetrieved(idx index) int {
	n := 0
	for _, r := range idx {
		if r.RetrievedAt != nil {
			n++
		}
	}
	return n
}

func requireAPI(t *testing.T) tmdb {
	t.Helper()
	apiURL, apiKey := envString("TMDB_API_URL", defaultAPIURL), os.Getenv("TMDB_API_KEY")
	if apiKey == "" && apiURL == defaultAPIURL {
		t.Skip("TMDB_API_URL or TMDB_API_KEY not set")
	}
	return newTMDB(apiURL, apiKey)
}

func TestNewIndex(t *testing.T) {
	adult := new(true)
	for name, rows := range map[string][]row{
		"gap":      {{ID: new(uint32(0))}, {ID: new(uint32(2)), Adult: adult}},
		"unsorted": {{ID: new(uint32(2)), Adult: adult}, {ID: new(uint32(0))}, {ID: new(uint32(1))}},
		"dense":    {{ID: new(uint32(0))}, {ID: new(uint32(1))}, {ID: new(uint32(2)), Adult: adult}},
	} {
		idx, err := newIndex(rows)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if got := ids(idx); !slices.Equal(got, []uint32{0, 1, 2}) {
			t.Errorf("%s: got ids %v", name, got)
		}
		if idx[0].Adult != nil || idx[1].Adult != nil || idx[2].Adult != adult {
			t.Errorf("%s: rows moved", name)
		}
	}
	if idx, err := newIndex(nil); err != nil || len(idx) != 0 {
		t.Errorf("empty: got %v, %v", idx, err)
	}
	if _, err := newIndex([]row{{ID: new(uint32(1))}, {ID: new(uint32(1))}}); err == nil {
		t.Error("expected an error for a duplicate id")
	}
	if _, err := newIndex([]row{{}}); err == nil {
		t.Error("expected an error for a missing id")
	}
}

func TestLoadIndexMissingFile(t *testing.T) {
	idx, err := loadIndex(t.Context(), filepath.Join(t.TempDir(), "missing.parquet"))
	if err != nil || len(idx) != 0 {
		t.Errorf("got %d rows, %v", len(idx), err)
	}
}

func TestWriteIndex(t *testing.T) {
	idx := emptyIndex(3)
	idx[0].Success = new(false)
	idx[2] = row{
		ID:                new(uint32(2)),
		Date:              new(int32(date(2024, 1, 2))),
		Adult:             new(false),
		InExport:          new(true),
		Success:           new(true),
		RetrievedAt:       new(time.Date(2024, 1, 3, 4, 5, 6, 789, time.UTC).UnixNano()),
		IMDbNumericID:     new(uint32(4294967295)),
		TVDbID:            new(uint32(5)),
		WikidataNumericID: new(uint32(6)),
	}
	for name, media := range mediaTypes {
		path := filepath.Join(t.TempDir(), "out.parquet")
		if _, err := writeIndex(path, media, idx); err != nil {
			t.Fatal(err)
		}
		got, err := loadIndex(t.Context(), path)
		if err != nil {
			t.Fatal(err)
		}
		if added, updated := changeSummary(media.columns(), idx, got); added != 0 || updated != 0 {
			t.Errorf("%s: %d added and %d updated after a round trip", name, added, updated)
		}
		if hasTVDb := got[2].TVDbID != nil; hasTVDb != (name == "tv") {
			t.Errorf("%s: tvdb_id written = %v", name, hasTVDb)
		}
		checkSchema(t, path, media)
	}
}

func checkSchema(t *testing.T, path string, media mediaType) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	pf, err := parquet.OpenFile(f, info.Size())
	if err != nil {
		t.Fatal(err)
	}
	types := map[string]string{
		"id":                  "INT(32,false)",
		"date":                "DATE",
		"adult":               "BOOLEAN",
		"in_export":           "BOOLEAN",
		"success":             "BOOLEAN",
		"retrieved_at":        "TIMESTAMP(isAdjustedToUTC=false,unit=NANOS)",
		"imdb_numeric_id":     "INT(32,false)",
		"tvdb_id":             "INT(32,false)",
		"wikidata_numeric_id": "INT(32,false)",
	}
	var got, want []string
	for _, field := range pf.Schema().Fields() {
		got = append(got, field.Name()+" "+field.Type().String())
	}
	for _, c := range media.columns() {
		want = append(want, c.name+" "+types[c.name])
	}
	if !slices.Equal(got, want) {
		t.Errorf("%s schema:\n got %v\nwant %v", media.name, got, want)
	}
}

func TestPublishedIndex(t *testing.T) {
	for name, env := range map[string]string{
		"movie":  "TMDB_MOVIE_INDEX_URL",
		"tv":     "TMDB_TV_INDEX_URL",
		"person": "TMDB_PERSON_INDEX_URL",
	} {
		t.Run(name, func(t *testing.T) {
			source := os.Getenv(env)
			if source == "" {
				t.Skipf("%s not set", env)
			}
			data, err := readSource(t.Context(), source, time.Minute)
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "index.parquet")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			checkSchema(t, path, mediaTypes[name])
			idx, err := readIndex(data)
			if err != nil {
				t.Fatal(err)
			}
			if len(idx) < 300_000 {
				t.Errorf("got %d rows", len(idx))
			}
			for i, r := range idx {
				if int(*r.ID) != i {
					t.Fatalf("row %d has id %d", i, *r.ID)
				}
			}
		})
	}
}

func TestParseRetryAfter(t *testing.T) {
	now := time.Date(2024, 1, 2, 3, 4, 5, 0, time.UTC)
	for v, want := range map[string]time.Duration{
		"":                              0,
		"soon":                          0,
		"7":                             7 * time.Second,
		"Tue, 02 Jan 2024 03:04:35 GMT": 30 * time.Second,
	} {
		if got := parseRetryAfter(v, now); got != want {
			t.Errorf("parseRetryAfter(%q) = %s, want %s", v, got, want)
		}
	}
}

// Errors are logged, so they must not include the key.
func TestAPIKeyStaysOutOfErrors(t *testing.T) {
	const key = "not-a-real-key"
	for _, apiURL := range []string{defaultAPIURL, "http://127.0.0.1:1"} {
		req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, apiURL+"/3/movie/603/external_ids", nil)
		if err != nil {
			t.Fatal(err)
		}
		_, _, err = fetchOnce(newTMDB(apiURL, key).client, req, 10*time.Second)
		if err == nil || strings.Contains(err.Error(), key) {
			t.Errorf("%s: got error %v", apiURL, err)
		}
	}
}

func TestParseID(t *testing.T) {
	if got := parseID("tt0133093", titleRE); got == nil || *got != 133093 {
		t.Errorf("tt0133093: got %v", got)
	}
	if got := parseID("https://www.imdb.com/title/tt0133093/", titleRE); got == nil || *got != 133093 {
		t.Errorf("IMDb URL: got %v", got)
	}
	if got := parseID("nm0000206", nameRE); got == nil || *got != 206 {
		t.Errorf("nm0000206: got %v", got)
	}
	if got := parseID("Q83495", wikidataRE); got == nil || *got != 83495 {
		t.Errorf("Q83495: got %v", got)
	}
	for _, s := range []string{"", "tt", "0133093", "nm0000206", "tt4294967296"} {
		if got := parseID(s, titleRE); got != nil {
			t.Errorf("parseID(%q) = %d", s, *got)
		}
	}
}

func TestParseTVDbID(t *testing.T) {
	if got := parseTVDbID(72521); got == nil || *got != 72521 {
		t.Errorf("72521: got %v", got)
	}
	for _, n := range []int64{0, -1, 4294967296} {
		if got := parseTVDbID(n); got != nil {
			t.Errorf("parseTVDbID(%d) = %d", n, *got)
		}
	}
}

func TestExportDay(t *testing.T) {
	if got := exportDay(time.Date(2024, 1, 2, 7, 59, 0, 0, time.UTC)); got != date(2024, 1, 1) {
		t.Errorf("07:59: got %s", got)
	}
	if got := exportDay(time.Date(2024, 1, 2, 8, 0, 0, 0, time.UTC)); got != date(2024, 1, 2) {
		t.Errorf("08:00: got %s", got)
	}
}

func TestChangeDays(t *testing.T) {
	now := time.Date(2024, 1, 10, 8, 5, 0, 0, time.UTC)
	movie := mediaTypes["movie"]
	dated := func(dates ...day) index {
		idx := emptyIndex(len(dates) + 1)
		for i, d := range dates {
			idx[i].Date = new(int32(d))
		}
		return idx
	}
	for name, tc := range map[string]struct {
		idx   index
		limit int
		want  []day
	}{
		"daily run":       {dated(date(2024, 1, 1), date(2024, 1, 8)), 7, []day{date(2024, 1, 7), date(2024, 1, 8), date(2024, 1, 9)}},
		"second run":      {dated(date(2024, 1, 9)), 7, []day{date(2024, 1, 8), date(2024, 1, 9)}},
		"dated today":     {dated(date(2024, 1, 10)), 7, []day{date(2024, 1, 9)}},
		"behind":          {dated(date(2023, 12, 1)), 3, []day{date(2023, 11, 30), date(2023, 12, 1), date(2023, 12, 2)}},
		"first day":       {dated(date(2012, 10, 5)), 1, []day{date(2012, 10, 5)}},
		"empty index":     {nil, 2, []day{date(2012, 10, 5), date(2012, 10, 6)}},
		"no dates":        {emptyIndex(3), 1, []day{date(2012, 10, 5)}},
		"changes skipped": {dated(date(2024, 1, 8)), 0, nil},
	} {
		if got := changeDays(tc.idx, movie, now, tc.limit); !slices.Equal(got, tc.want) {
			t.Errorf("%s: got %v, want %v", name, got, tc.want)
		}
	}
}

func TestApplyChanges(t *testing.T) {
	idx := emptyIndex(3)
	idx[0].IMDbNumericID = new(uint32(7))
	idx[1].Date = new(int32(date(2024, 1, 5)))
	idx = applyChanges(idx, date(2024, 1, 4), []change{
		{ID: new(uint32(0)), Adult: new(true)},
		{ID: new(uint32(1))},
		{Adult: new(true)},
		{ID: new(uint32(4)), Adult: new(false)},
	})
	if got := ids(idx); !slices.Equal(got, []uint32{0, 1, 2, 3, 4}) {
		t.Fatalf("got ids %v", got)
	}
	if day(*idx[0].Date) != date(2024, 1, 4) || !*idx[0].Adult || *idx[0].IMDbNumericID != 7 {
		t.Error("changed row was not updated in place")
	}
	if day(*idx[1].Date) != date(2024, 1, 5) {
		t.Error("date moved backwards")
	}
	if idx[2].Date != nil || idx[3].Date != nil {
		t.Error("unchanged rows got a date")
	}
	if day(*idx[4].Date) != date(2024, 1, 4) || *idx[4].Adult {
		t.Error("new row was not set")
	}
}

func TestSelectRows(t *testing.T) {
	at := func(d day, hour int) *int64 { return new(d.time().Add(time.Duration(hour) * time.Hour).UnixNano()) }
	changed := new(int32(date(2024, 1, 5)))
	idx := emptyIndex(8)
	idx[0].Date, idx[0].RetrievedAt = changed, at(date(2024, 1, 4), 8)
	idx[1].Date, idx[1].RetrievedAt = changed, at(date(2024, 1, 5), 18)
	idx[2].Date, idx[2].RetrievedAt = changed, at(date(2024, 1, 6), 0)
	idx[3].RetrievedAt = at(date(2024, 1, 2), 8)
	idx[4].RetrievedAt = at(date(2024, 1, 1), 8)
	idx[5].Date = changed

	for _, tc := range []struct {
		backfill, refresh int
		want              []uint32
	}{
		{0, 0, []uint32{0, 1}},
		{2, 0, []uint32{0, 1, 5, 6}},
		{0, 1, []uint32{0, 1, 4}},
		{0, 2, []uint32{0, 1, 3, 4}},
		{99, 99, []uint32{0, 1, 2, 3, 4, 5, 6, 7}},
	} {
		if got := selectRows(idx, tc.backfill, tc.refresh).ids; !slices.Equal(got, tc.want) {
			t.Errorf("backfill %d, refresh %d: got %v, want %v", tc.backfill, tc.refresh, got, tc.want)
		}
	}
}

func TestStats(t *testing.T) {
	old := emptyIndex(3)
	old[0].Adult = new(true)
	old[1].Adult = new(false)
	cur := slices.Clone(old).grow(4)
	cur[0].Adult = new(false)
	cur[1].IMDbNumericID = new(uint32(111))
	cur[2].IMDbNumericID = new(uint32(111))
	cur[3].Adult = new(true)

	columns := mediaTypes["movie"].columns()
	if added, updated := changeSummary(columns, old, cur); added != 1 || updated != 3 {
		t.Errorf("got %d added, %d updated", added, updated)
	}
	if added, updated := changeSummary(columns, old, old); added != 0 || updated != 0 {
		t.Errorf("unchanged: got %d added, %d updated", added, updated)
	}
	stats := make(map[string]columnStat)
	for _, s := range columnStats(columns, old, cur) {
		stats[s.name] = s
	}
	if _, ok := stats["tvdb_id"]; ok {
		t.Error("movie stats include tvdb_id")
	}
	if s := stats["id"]; !s.unique || s.nulls != 0 || s.updated != 0 {
		t.Errorf("id: %+v", s)
	}
	if s := stats["adult"]; s.trues != 1 || s.falses != 2 || s.nulls != 1 || s.updated != 1 {
		t.Errorf("adult: %+v", s)
	}
	if s := stats["imdb_numeric_id"]; s.unique || s.nulls != 2 || s.updated != 2 {
		t.Errorf("imdb_numeric_id: %+v", s)
	}
}

func TestLatestExport(t *testing.T) {
	t.Parallel()
	for name, want := range map[string]int{
		"movie":      1_000_000,
		"collection": 5_000,
		"tv_series":  100_000,
		"person":     1_000_000,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ids, err := latestExport(t.Context(), name, time.Now())
			if err != nil {
				t.Fatal(err)
			}
			if len(ids) < want {
				t.Errorf("got %d ids", len(ids))
			}
		})
	}
}

func TestLatestExportFallsBackOneDay(t *testing.T) {
	t.Parallel()
	tomorrow := time.Now().Add(24 * time.Hour)
	if _, err := latestExport(t.Context(), "collection", tomorrow); err != nil {
		t.Error(err)
	}
	if _, err := latestExport(t.Context(), "collection", tomorrow.Add(5*24*time.Hour)); err == nil {
		t.Error("expected an error for an export in the future")
	}
}

func TestUpdateExportFlags(t *testing.T) {
	t.Parallel()
	idx := emptyIndex(3000)
	idx[0].InExport = new(true)
	if err := updateExportFlags(t.Context(), mediaTypes["movie"], idx, time.Now()); err != nil {
		t.Fatal(err)
	}
	// 603 is a movie and 2344 is a collection.
	for id, want := range map[int]bool{603: true, 2344: true, 0: false} {
		if got := *idx[id].InExport; got != want {
			t.Errorf("id %d: got %v", id, got)
		}
	}
}

func TestChanges(t *testing.T) {
	t.Parallel()
	api := requireAPI(t)
	for _, name := range []string{"movie", "tv", "person"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			changes, err := api.changes(t.Context(), mediaTypes[name], date(2025, 1, 1))
			if err != nil {
				t.Fatal(err)
			}
			unique := make(map[uint32]bool)
			for _, c := range changes {
				unique[*c.ID] = true
			}
			if len(unique) < 1000 {
				t.Errorf("got %d unique ids", len(unique))
			}
		})
	}
	changes, err := api.changes(t.Context(), mediaTypes["movie"], dayOf(time.Now())+3)
	if err != nil || len(changes) != 0 {
		t.Errorf("future day: got %d changes, %v", len(changes), err)
	}
}

func TestFetchRow(t *testing.T) {
	t.Parallel()
	api := requireAPI(t)
	start := time.Now().UnixNano()
	r, err := api.fetchRow(t.Context(), mediaTypes["movie"], row{ID: new(uint32(603)), Adult: new(false), TVDbID: new(uint32(1))})
	if err != nil {
		t.Fatal(err)
	}
	if !*r.Success || *r.RetrievedAt < start || *r.IMDbNumericID != 133093 || *r.WikidataNumericID != 83495 || r.TVDbID != nil || *r.Adult {
		t.Errorf("movie 603: %+v", r)
	}
	r, err = api.fetchRow(t.Context(), mediaTypes["tv"], row{ID: new(uint32(688))})
	if err != nil {
		t.Fatal(err)
	}
	if !*r.Success || *r.IMDbNumericID != 200276 || *r.TVDbID != 72521 || *r.WikidataNumericID != 3577037 {
		t.Errorf("tv 688: %+v", r)
	}
	r, err = api.fetchRow(t.Context(), mediaTypes["movie"], row{ID: new(uint32(0)), IMDbNumericID: new(uint32(1))})
	if err != nil {
		t.Fatal(err)
	}
	if *r.Success || r.RetrievedAt == nil || r.IMDbNumericID != nil {
		t.Errorf("movie 0: %+v", r)
	}
}

func TestUpdate(t *testing.T) {
	t.Parallel()
	api := requireAPI(t)
	now := time.Now()
	for name, media := range mediaTypes {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			cfg := config{media: media, daysLimit: 3}
			idx, err := api.update(t.Context(), cfg, nil, now)
			if err != nil {
				t.Fatal(err)
			}
			if len(idx) == 0 || countRetrieved(idx) != 0 {
				t.Fatalf("%d rows, %d retrieved without a backfill", len(idx), countRetrieved(idx))
			}
			if name == "movie" && (day(*idx[522].Date) < media.firstDay || *idx[522].Adult || !*idx[522].InExport) {
				t.Errorf("movie 522: %+v", idx[522])
			}

			cfg.daysLimit, cfg.backfillLimit = 1, 12
			idx, err = api.update(t.Context(), cfg, idx, now)
			if err != nil {
				t.Fatal(err)
			}
			if got := countRetrieved(idx); got != 12 {
				t.Errorf("backfill retrieved %d rows", got)
			}

			before := slices.Clone(idx)
			cfg.backfillLimit, cfg.refreshLimit = 0, 5
			idx, err = api.update(t.Context(), cfg, idx, now)
			if err != nil {
				t.Fatal(err)
			}
			refreshed := 0
			for id := range before {
				if before[id].RetrievedAt != idx[id].RetrievedAt {
					refreshed++
				}
			}
			if got := countRetrieved(idx); got != 12 || refreshed != 5 {
				t.Errorf("refreshed %d rows, %d retrieved", refreshed, got)
			}
		})
	}
}
