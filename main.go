package main

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/parquet-go/parquet-go"
)

const (
	Version                = "2.0.0"
	defaultAPIURL          = "https://api.themoviedb.org"
	exportURL              = "https://files.tmdb.org/p/exports"
	defaultBackfillLimit   = 10
	defaultRefreshLimit    = 10
	defaultDaysLimit       = 30
	maxAttempts            = 5
	maxRetryDelay          = time.Minute
	maxConsecutiveFailures = 10
	maxChangePages         = 1000 // TMDB rejects later pages
	rowGroupSize           = 128 * 1024
	readBatchSize          = 8 * 1024
	dateLayout             = "2006-01-02"
)

var retryStatuses = map[int]bool{
	http.StatusRequestTimeout:      true,
	http.StatusTooEarly:            true,
	http.StatusTooManyRequests:     true,
	http.StatusInternalServerError: true,
	http.StatusBadGateway:          true,
	http.StatusServiceUnavailable:  true,
	http.StatusGatewayTimeout:      true,
}

var (
	titleRE    = regexp.MustCompile(`tt(\d+)`)
	nameRE     = regexp.MustCompile(`nm(\d+)`)
	wikidataRE = regexp.MustCompile(`Q(\d+)`)
)

type statusError struct {
	method     string
	url        string
	status     int
	retryAfter time.Duration
}

func (e *statusError) Error() string {
	return fmt.Sprintf("%s %s: HTTP %d", e.method, e.url, e.status)
}

func since(start time.Time) time.Duration {
	return time.Since(start).Round(time.Millisecond)
}

func parseRetryAfter(v string, now time.Time) time.Duration {
	if n, err := strconv.Atoi(v); err == nil {
		return time.Duration(n) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		return t.Sub(now)
	}
	return 0
}

func fetch(client *http.Client, req *http.Request, timeout time.Duration) ([]byte, error) {
	for attempt := 1; ; attempt++ {
		start := time.Now()
		body, status, err := fetchOnce(client, req, timeout)
		slog.Debug("http request",
			"method", req.Method,
			"url", req.URL.Redacted(),
			"attempt", attempt,
			"status", status,
			"bytes", len(body),
			"duration", since(start),
		)
		if err == nil {
			return body, nil
		}
		var se *statusError
		if (errors.As(err, &se) && !retryStatuses[se.status]) || attempt == maxAttempts || req.Context().Err() != nil {
			return nil, err
		}
		delay := time.Second << (attempt - 1)
		if se != nil {
			delay = min(max(delay, se.retryAfter), maxRetryDelay)
		}
		slog.Warn("retrying http request",
			"method", req.Method,
			"url", req.URL.Redacted(),
			"attempt", attempt,
			"delay", delay,
			"err", err,
		)
		select {
		case <-time.After(delay):
		case <-req.Context().Done():
			return nil, req.Context().Err()
		}
	}
}

func fetchOnce(client *http.Client, req *http.Request, timeout time.Duration) ([]byte, int, error) {
	ctx, cancel := context.WithTimeout(req.Context(), timeout)
	defer cancel()
	resp, err := client.Do(req.Clone(ctx))
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, resp.StatusCode, err
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return body, resp.StatusCode, &statusError{
			method:     req.Method,
			url:        req.URL.Redacted(),
			status:     resp.StatusCode,
			retryAfter: parseRetryAfter(resp.Header.Get("Retry-After"), time.Now()),
		}
	}
	return body, resp.StatusCode, nil
}

func isURL(source string) bool {
	u, err := url.Parse(source)
	return err == nil && (strings.EqualFold(u.Scheme, "http") || strings.EqualFold(u.Scheme, "https"))
}

func readSource(ctx context.Context, source string, timeout time.Duration) ([]byte, error) {
	if isURL(source) {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, source, nil)
		if err != nil {
			return nil, err
		}
		return fetch(http.DefaultClient, req, timeout)
	}
	slog.Debug("reading local file", "path", source)
	return os.ReadFile(source)
}

// day counts days since the Unix epoch, as parquet dates do.
type day int32

func dayOf(t time.Time) day {
	return day(t.Unix() / 86400)
}

func (d day) time() time.Time {
	return time.Unix(int64(d)*86400, 0).UTC()
}

func (d day) String() string {
	return d.time().Format(dateLayout)
}

type mediaType struct {
	name     string
	exports  []string
	firstDay day // first day TMDB has changes for
	imdbRE   *regexp.Regexp
	hasTVDb  bool
}

var mediaTypes = map[string]mediaType{
	"movie": {
		name:     "movie",
		exports:  []string{"movie", "collection"},
		firstDay: dayOf(time.Date(2012, 10, 5, 0, 0, 0, 0, time.UTC)),
		imdbRE:   titleRE,
	},
	"tv": {
		name:     "tv",
		exports:  []string{"tv_series"},
		firstDay: dayOf(time.Date(2012, 12, 31, 0, 0, 0, 0, time.UTC)),
		imdbRE:   titleRE,
		hasTVDb:  true,
	},
	"person": {
		name:     "person",
		exports:  []string{"person"},
		firstDay: dayOf(time.Date(2012, 10, 5, 0, 0, 0, 0, time.UTC)),
		imdbRE:   nameRE,
	},
}

// row is one TMDB ID. Dates are days and timestamps are nanoseconds since the
// Unix epoch. Rows share pointers, so replace a field instead of writing
// through it.
type row struct {
	ID                *uint32 `parquet:"id,optional"`
	Date              *int32  `parquet:"date,optional,date"`
	Adult             *bool   `parquet:"adult,optional"`
	InExport          *bool   `parquet:"in_export,optional"`
	Success           *bool   `parquet:"success,optional"`
	RetrievedAt       *int64  `parquet:"retrieved_at,optional,timestamp(nanosecond:local)"`
	IMDbNumericID     *uint32 `parquet:"imdb_numeric_id,optional"`
	TVDbID            *uint32 `parquet:"tvdb_id,optional"`
	WikidataNumericID *uint32 `parquet:"wikidata_numeric_id,optional"`
}

// index holds the row for each TMDB ID at that position, without gaps.
type index []row

func (idx index) grow(n int) index {
	for id := len(idx); id < n; id++ {
		idx = append(idx, row{ID: new(uint32(id))})
	}
	return idx
}

func newIndex(rows []row) (index, error) {
	size, dense := 0, true
	for i, r := range rows {
		if r.ID == nil {
			return nil, fmt.Errorf("row %d has no id", i)
		}
		size = max(size, int(*r.ID)+1)
		dense = dense && int(*r.ID) == i
	}
	if dense {
		return rows, nil
	}
	idx := make(index, size)
	for _, r := range rows {
		if idx[*r.ID].ID != nil {
			return nil, fmt.Errorf("duplicate id %d", *r.ID)
		}
		idx[*r.ID] = r
	}
	for id := range idx {
		if idx[id].ID == nil {
			idx[id].ID = new(uint32(id))
		}
	}
	return idx, nil
}

func readIndex(data []byte) (index, error) {
	f, err := parquet.OpenFile(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, err
	}
	r := parquet.NewGenericReader[row](f)
	defer r.Close()
	rows := make([]row, f.NumRows())
	// Reading every row in one call takes several times the memory.
	for read := 0; read < len(rows); {
		n, err := r.Read(rows[read:min(read+readBatchSize, len(rows))])
		read += n
		if err != nil && read < len(rows) {
			return nil, fmt.Errorf("read %d of %d rows: %w", read, len(rows), err)
		}
	}
	return newIndex(rows)
}

func loadIndex(ctx context.Context, source string) (index, error) {
	start := time.Now()
	data, err := readSource(ctx, source, 60*time.Second)
	if errors.Is(err, fs.ErrNotExist) {
		slog.Warn("TMDB index not found, starting empty index", "path", source)
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	idx, err := readIndex(data)
	if err != nil {
		return nil, fmt.Errorf("read TMDB index: %w", err)
	}
	slog.Info("loaded TMDB index", "rows", len(idx), "bytes", len(data), "duration", since(start))
	return idx, nil
}

func writeIndex(path string, media mediaType, idx index) (int64, error) {
	f, err := os.CreateTemp(filepath.Dir(path), ".tmdb-index-*.parquet")
	if err != nil {
		return 0, err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	options := []parquet.WriterOption{
		parquet.Compression(&parquet.Zstd),
		parquet.MaxRowsPerRowGroup(rowGroupSize),
	}
	if !media.hasTVDb {
		options = append(options, parquet.StructTag(`parquet:"-"`, "TVDbID"))
	}
	w := parquet.NewGenericWriter[row](f, options...)
	if _, err := w.Write(idx); err != nil {
		return 0, err
	}
	if err := w.Close(); err != nil {
		return 0, err
	}
	info, err := f.Stat()
	if err != nil {
		return 0, err
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	return info.Size(), os.Rename(f.Name(), path)
}

// keyTransport adds the API key as late as possible, which keeps it out of
// logged URLs and errors.
type keyTransport struct {
	key string
}

func (t keyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	query := req.URL.Query()
	query.Set("api_key", t.key)
	req.URL.RawQuery = query.Encode()
	return http.DefaultTransport.RoundTrip(req)
}

type tmdb struct {
	apiURL string
	client *http.Client
}

func newTMDB(apiURL, apiKey string) tmdb {
	client := &http.Client{
		// Following a redirect could send the key to another host.
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	if apiKey != "" {
		client.Transport = keyTransport{key: apiKey}
	}
	return tmdb{apiURL: strings.TrimRight(apiURL, "/") + "/3", client: client}
}

func (t tmdb) get(ctx context.Context, path string, query url.Values, v any) error {
	u := t.apiURL + path
	if len(query) > 0 {
		u += "?" + query.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return err
	}
	body, err := fetch(t.client, req, 10*time.Second)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(body, v); err != nil {
		return fmt.Errorf("parse TMDB %s: %w", path, err)
	}
	return nil
}

type change struct {
	ID    *uint32 `json:"id"`
	Adult *bool   `json:"adult"`
}

func (t tmdb) changes(ctx context.Context, media mediaType, d day) ([]change, error) {
	var changes []change
	// Pages are cached separately and can disagree on total_pages, so read
	// until one is empty.
	for page := 1; page <= maxChangePages; page++ {
		var resp struct {
			Results []change `json:"results"`
		}
		// end_date is inclusive.
		err := t.get(ctx, "/"+media.name+"/changes", url.Values{
			"start_date": {d.String()},
			"end_date":   {d.String()},
			"page":       {strconv.Itoa(page)},
		}, &resp)
		if err != nil {
			return nil, err
		}
		if len(resp.Results) == 0 {
			return changes, nil
		}
		changes = append(changes, resp.Results...)
	}
	slog.Warn("TMDB changes truncated", "type", media.name, "day", d, "changes", len(changes))
	return changes, nil
}

// changeDays starts a day before the last recorded one, so that each day is
// read on three daily runs and late entries leave no gaps. It stops at
// yesterday so that rows are always fetched on a later day than they changed,
// and reading a day again does not fetch its rows again.
func changeDays(idx index, media mediaType, now time.Time, limit int) []day {
	yesterday := dayOf(now) - 1
	first := media.firstDay
	for _, r := range idx {
		if r.Date != nil {
			first = max(first, day(*r.Date)-1)
		}
	}
	var days []day
	for d := min(first, yesterday); d <= yesterday && len(days) < limit; d++ {
		days = append(days, d)
	}
	return days
}

func applyChanges(idx index, d day, changes []change) index {
	size := len(idx)
	for _, c := range changes {
		if c.ID != nil {
			size = max(size, int(*c.ID)+1)
		}
	}
	idx = idx.grow(size)
	date := new(int32(d))
	for _, c := range changes {
		if c.ID == nil {
			continue
		}
		r := &idx[*c.ID]
		if r.Date == nil || *r.Date < *date {
			r.Date = date
		}
		r.Adult = c.Adult
	}
	return idx
}

func (t tmdb) updateChanges(ctx context.Context, media mediaType, idx index, now time.Time, limit int) (index, error) {
	for _, d := range changeDays(idx, media, now, limit) {
		start := time.Now()
		changes, err := t.changes(ctx, media, d)
		if err != nil {
			return nil, fmt.Errorf("TMDB changes on %s: %w", d, err)
		}
		before := len(idx)
		idx = applyChanges(idx, d, changes)
		slog.Info("fetched TMDB changes", "day", d, "changes", len(changes), "added", len(idx)-before, "duration", since(start))
	}
	return idx, nil
}

// exportDay returns the newest daily export, which is published by 08:00 UTC.
func exportDay(now time.Time) day {
	return dayOf(now.Add(-8 * time.Hour))
}

func fetchExport(ctx context.Context, name string, d day) ([]uint32, error) {
	u := fmt.Sprintf("%s/%s_ids_%s.json.gz", exportURL, name, d.time().Format("01_02_2006"))
	data, err := readSource(ctx, u, 5*time.Minute)
	if err != nil {
		return nil, err
	}
	gz, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", u, err)
	}
	var ids []uint32
	dec := json.NewDecoder(gz)
	for {
		var entry struct {
			ID *uint32 `json:"id"`
		}
		if err := dec.Decode(&entry); errors.Is(err, io.EOF) {
			return ids, nil
		} else if err != nil {
			return nil, fmt.Errorf("parse %s: %w", u, err)
		}
		if entry.ID == nil {
			return nil, fmt.Errorf("parse %s: entry without id", u)
		}
		ids = append(ids, *entry.ID)
	}
}

func latestExport(ctx context.Context, name string, now time.Time) ([]uint32, error) {
	start := time.Now()
	d := exportDay(now)
	ids, err := fetchExport(ctx, name, d)
	// Missing exports are a 403, not a 404.
	if se, ok := errors.AsType[*statusError](err); ok && (se.status == http.StatusForbidden || se.status == http.StatusNotFound) {
		slog.Warn("TMDB export unavailable, trying the previous day", "name", name, "day", d)
		d--
		ids, err = fetchExport(ctx, name, d)
	}
	if err != nil {
		return nil, fmt.Errorf("TMDB %s export: %w", name, err)
	}
	slog.Info("fetched TMDB export", "name", name, "day", d, "ids", len(ids), "duration", since(start))
	return ids, nil
}

func updateExportFlags(ctx context.Context, media mediaType, idx index, now time.Time) error {
	exported := make([]bool, len(idx))
	for _, name := range media.exports {
		ids, err := latestExport(ctx, name, now)
		if err != nil {
			return err
		}
		for _, id := range ids {
			if int(id) < len(exported) {
				exported[id] = true
			}
		}
	}
	yes, no := new(true), new(false)
	for id := range idx {
		if exported[id] {
			idx[id].InExport = yes
		} else {
			idx[id].InExport = no
		}
	}
	return nil
}

type externalIDs struct {
	IMDbID     string `json:"imdb_id"`
	TVDbID     int64  `json:"tvdb_id"`
	WikidataID string `json:"wikidata_id"`
}

func parseID(s string, re *regexp.Regexp) *uint32 {
	if s == "" {
		return nil
	}
	if m := re.FindStringSubmatch(s); m != nil {
		if n, err := strconv.ParseUint(m[1], 10, 32); err == nil {
			return new(uint32(n))
		}
	}
	slog.Warn("invalid external ID", "value", s)
	return nil
}

func parseTVDbID(n int64) *uint32 {
	if n == 0 {
		return nil
	}
	if n != int64(uint32(n)) {
		slog.Warn("invalid TVDB ID", "value", n)
		return nil
	}
	return new(uint32(n))
}

// fetchRow returns r with its external IDs replaced by the current ones.
func (t tmdb) fetchRow(ctx context.Context, media mediaType, r row) (row, error) {
	now := time.Now()
	var ids externalIDs
	err := t.get(ctx, fmt.Sprintf("/%s/%d/external_ids", media.name, *r.ID), nil, &ids)
	se, ok := errors.AsType[*statusError](err)
	found := !ok || se.status != http.StatusNotFound
	if err != nil && found {
		return row{}, err
	}
	r.Success = new(found)
	r.RetrievedAt = new(now.UnixNano())
	r.IMDbNumericID = parseID(ids.IMDbID, media.imdbRE)
	r.WikidataNumericID = parseID(ids.WikidataID, wikidataRE)
	r.TVDbID = nil
	if media.hasTVDb {
		r.TVDbID = parseTVDbID(ids.TVDbID)
	}
	return r, nil
}

type selection struct {
	ids                        []uint32
	changed, backfill, refresh int
}

// selectRows picks rows that changed since they were retrieved, the lowest IDs
// that were never retrieved, and the rows retrieved longest ago.
func selectRows(idx index, backfillLimit, refreshLimit int) selection {
	var s selection
	var retrieved []uint32
	for i, r := range idx {
		id := uint32(i)
		switch {
		case r.RetrievedAt == nil:
			if s.backfill < backfillLimit {
				s.backfill++
				s.ids = append(s.ids, id)
			}
		case r.Date != nil && day(*r.Date) >= dayOf(time.Unix(0, *r.RetrievedAt)):
			s.changed++
			s.ids = append(s.ids, id)
		default:
			retrieved = append(retrieved, id)
		}
	}
	slices.SortFunc(retrieved, func(a, b uint32) int {
		return cmp.Or(cmp.Compare(*idx[a].RetrievedAt, *idx[b].RetrievedAt), cmp.Compare(a, b))
	})
	s.refresh = min(max(refreshLimit, 0), len(retrieved))
	s.ids = append(s.ids, retrieved[:s.refresh]...)
	slices.Sort(s.ids)
	return s
}

func (t tmdb) updateExternalIDs(ctx context.Context, media mediaType, idx index, backfillLimit, refreshLimit int) error {
	start := time.Now()
	s := selectRows(idx, backfillLimit, refreshLimit)
	slog.Info("selected rows to fetch", "changed", s.changed, "backfill", s.backfill, "refresh", s.refresh)
	fetched, missing, failed, consecutive := 0, 0, 0, 0
	for i, id := range s.ids {
		if i > 0 && i%1000 == 0 {
			slog.Info("fetching TMDB external IDs", "progress", i, "total", len(s.ids), "duration", since(start))
		}
		r, err := t.fetchRow(ctx, media, idx[id])
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			slog.Warn("failed to fetch TMDB external IDs", "id", id, "err", err)
			failed++
			consecutive++
			if consecutive == maxConsecutiveFailures {
				return fmt.Errorf("giving up after %d consecutive failures: %w", consecutive, err)
			}
			continue
		}
		consecutive = 0
		if *r.Success {
			fetched++
		} else {
			missing++
		}
		idx[id] = r
	}
	slog.Info("fetched TMDB external IDs", "fetched", fetched, "not_found", missing, "failed", failed, "duration", since(start))
	if failed > 0 && failed == len(s.ids) {
		return fmt.Errorf("all %d TMDB lookups failed", failed)
	}
	return nil
}

// column reads a field as an integer and whether it is set.
type column struct {
	name   string
	isBool bool
	value  func(*row) (int64, bool)
}

func number[T int32 | int64 | uint32](p *T) (int64, bool) {
	if p == nil {
		return 0, false
	}
	return int64(*p), true
}

func boolean(p *bool) (int64, bool) {
	if p == nil || !*p {
		return 0, p != nil
	}
	return 1, true
}

var allColumns = []column{
	{"id", false, func(r *row) (int64, bool) { return number(r.ID) }},
	{"date", false, func(r *row) (int64, bool) { return number(r.Date) }},
	{"adult", true, func(r *row) (int64, bool) { return boolean(r.Adult) }},
	{"in_export", true, func(r *row) (int64, bool) { return boolean(r.InExport) }},
	{"success", true, func(r *row) (int64, bool) { return boolean(r.Success) }},
	{"retrieved_at", false, func(r *row) (int64, bool) { return number(r.RetrievedAt) }},
	{"imdb_numeric_id", false, func(r *row) (int64, bool) { return number(r.IMDbNumericID) }},
	{"tvdb_id", false, func(r *row) (int64, bool) { return number(r.TVDbID) }},
	{"wikidata_numeric_id", false, func(r *row) (int64, bool) { return number(r.WikidataNumericID) }},
}

func (m mediaType) columns() []column {
	return slices.DeleteFunc(slices.Clone(allColumns), func(c column) bool {
		return c.name == "tvdb_id" && !m.hasTVDb
	})
}

func (c column) equal(a, b *row) bool {
	av, aok := c.value(a)
	bv, bok := c.value(b)
	return av == bv && aok == bok
}

func changeSummary(columns []column, old, cur index) (added, updated int) {
	for id := range min(len(old), len(cur)) {
		if slices.ContainsFunc(columns, func(c column) bool { return !c.equal(&old[id], &cur[id]) }) {
			updated++
		}
	}
	return len(cur) - len(old), updated
}

type columnStat struct {
	column
	nulls   int
	trues   int
	falses  int
	unique  bool
	updated int
}

func columnStats(columns []column, old, cur index) []columnStat {
	stats := make([]columnStat, len(columns))
	for i, c := range columns {
		s := columnStat{column: c}
		values := make([]int64, 0, len(cur))
		for id := range cur {
			if id < len(old) && !c.equal(&old[id], &cur[id]) {
				s.updated++
			}
			v, ok := c.value(&cur[id])
			switch {
			case !ok:
				s.nulls++
				continue
			case v == 0:
				s.falses++
			default:
				s.trues++
			}
			values = append(values, v)
		}
		slices.Sort(values)
		s.unique = len(slices.Compact(values)) == len(cur)-s.nulls
		stats[i] = s
	}
	return stats
}

func logColumnStats(columns []column, old, cur index) {
	for _, s := range columnStats(columns, old, cur) {
		attrs := []any{"name", s.name, "nulls", s.nulls, "unique", s.unique, "updated", s.updated}
		if s.isBool {
			attrs = append(attrs, "true", s.trues, "false", s.falses)
		}
		slog.Info("column stats", attrs...)
	}
}

type config struct {
	output        string
	media         mediaType
	indexURL      string
	apiURL        string
	apiKey        string
	backfillLimit int
	refreshLimit  int
	daysLimit     int
	dryRun        bool
	showVersion   bool
}

func envBool(name string) (bool, error) {
	v := os.Getenv(name)
	if v == "" {
		return false, nil
	}
	b, err := strconv.ParseBool(v)
	if err != nil {
		return false, fmt.Errorf("invalid %s: %q", name, v)
	}
	return b, nil
}

func envInt(name string, fallback int) (int, error) {
	v := os.Getenv(name)
	if v == "" {
		return fallback, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("invalid %s: %q", name, v)
	}
	return n, nil
}

func envString(name, fallback string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return fallback
}

func parseConfig(level *slog.LevelVar) (config, error) {
	cfg := config{
		indexURL: os.Getenv("TMDB_INDEX_URL"),
		apiURL:   envString("TMDB_API_URL", defaultAPIURL),
		apiKey:   os.Getenv("TMDB_API_KEY"),
	}
	var err error
	if cfg.dryRun, err = envBool("DRY_RUN"); err != nil {
		return cfg, err
	}
	if cfg.backfillLimit, err = envInt("TMDB_BACKFILL_LIMIT", defaultBackfillLimit); err != nil {
		return cfg, err
	}
	if cfg.refreshLimit, err = envInt("TMDB_REFRESH_LIMIT", defaultRefreshLimit); err != nil {
		return cfg, err
	}
	if cfg.daysLimit, err = envInt("TMDB_DAYS_LIMIT", defaultDaysLimit); err != nil {
		return cfg, err
	}

	flag.Usage = func() {
		fmt.Fprintf(flag.CommandLine.Output(), "usage: %s [flags] FILE\n", filepath.Base(os.Args[0]))
		flag.PrintDefaults()
	}
	mediaName := flag.String("tmdb-type", os.Getenv("TMDB_TYPE"), "TMDB type to index: movie, tv or person (env TMDB_TYPE)")
	flag.StringVar(&cfg.indexURL, "tmdb-index-url", cfg.indexURL, "existing TMDB index parquet URL or path, defaults to FILE (env TMDB_INDEX_URL)")
	flag.StringVar(&cfg.apiURL, "tmdb-api-url", cfg.apiURL, "TMDB API base URL, such as an authenticating proxy (env TMDB_API_URL)")
	flag.IntVar(&cfg.backfillLimit, "backfill-limit", cfg.backfillLimit, "maximum never retrieved rows to fetch (env TMDB_BACKFILL_LIMIT)")
	flag.IntVar(&cfg.refreshLimit, "refresh-limit", cfg.refreshLimit, "number of oldest rows to refresh (env TMDB_REFRESH_LIMIT)")
	flag.IntVar(&cfg.daysLimit, "days-limit", cfg.daysLimit, "maximum days of changes to read (env TMDB_DAYS_LIMIT)")
	flag.BoolVar(&cfg.dryRun, "dry-run", cfg.dryRun, "skip writing the index (env DRY_RUN)")
	flag.BoolVar(&cfg.dryRun, "n", cfg.dryRun, "shorthand for -dry-run")
	verbose := flag.Bool("v", false, "enable verbose logging")
	flag.BoolVar(&cfg.showVersion, "version", false, "print version information")
	flag.BoolVar(&cfg.showVersion, "V", false, "shorthand for -version")
	flag.Parse()

	if cfg.showVersion {
		return cfg, nil
	}
	if *verbose {
		level.Set(slog.LevelDebug)
	}
	switch flag.NArg() {
	case 0:
		return cfg, errors.New("output FILE argument is required")
	case 1:
		cfg.output = flag.Arg(0)
	default:
		return cfg, fmt.Errorf("unexpected arguments: %s", strings.Join(flag.Args()[1:], " "))
	}
	var ok bool
	if cfg.media, ok = mediaTypes[*mediaName]; !ok {
		return cfg, fmt.Errorf("TMDB_TYPE must be movie, tv or person, got %q", *mediaName)
	}
	if cfg.apiKey == "" && cfg.apiURL == defaultAPIURL {
		return cfg, errors.New("TMDB_API_KEY is required unless TMDB_API_URL points at an authenticating proxy")
	}
	if cfg.indexURL == "" {
		cfg.indexURL = cfg.output
	}
	return cfg, nil
}

func (t tmdb) update(ctx context.Context, cfg config, idx index, now time.Time) (index, error) {
	idx, err := t.updateChanges(ctx, cfg.media, idx, now, cfg.daysLimit)
	if err != nil {
		return nil, err
	}
	if err := updateExportFlags(ctx, cfg.media, idx, now); err != nil {
		return nil, err
	}
	if err := t.updateExternalIDs(ctx, cfg.media, idx, cfg.backfillLimit, cfg.refreshLimit); err != nil {
		return nil, err
	}
	return idx, nil
}

func run(ctx context.Context, level *slog.LevelVar) error {
	start := time.Now()
	cfg, err := parseConfig(level)
	if err != nil {
		return err
	}
	if cfg.showVersion {
		fmt.Println(Version)
		return nil
	}
	slog.Info("starting index update",
		"version", Version,
		"output", cfg.output,
		"tmdb_type", cfg.media.name,
		"tmdb_index", cfg.indexURL,
		"tmdb_api_url", cfg.apiURL,
		"tmdb_api_key", cfg.apiKey != "",
		"backfill_limit", cfg.backfillLimit,
		"refresh_limit", cfg.refreshLimit,
		"days_limit", cfg.daysLimit,
		"dry_run", cfg.dryRun,
	)

	old, err := loadIndex(ctx, cfg.indexURL)
	if err != nil {
		return err
	}
	idx, err := newTMDB(cfg.apiURL, cfg.apiKey).update(ctx, cfg, slices.Clone(old), start)
	if err != nil {
		return err
	}
	if len(idx) < len(old) {
		return fmt.Errorf("new index has %d rows, fewer than the original %d", len(idx), len(old))
	}

	if cfg.dryRun {
		slog.Info("dry run, skipping write", "path", cfg.output)
	} else {
		size, err := writeIndex(cfg.output, cfg.media, idx)
		if err != nil {
			return fmt.Errorf("write TMDB index: %w", err)
		}
		slog.Info("wrote TMDB index", "path", cfg.output, "rows", len(idx), "bytes", size)
	}

	columns := cfg.media.columns()
	logColumnStats(columns, old, idx)
	added, updated := changeSummary(columns, old, idx)
	slog.Info("finished index update", "rows", len(idx), "added", added, "updated", updated, "duration", since(start))
	return nil
}

func main() {
	level := new(slog.LevelVar)
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level})))
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	err := run(ctx, level)
	stop()
	if err != nil {
		slog.Error("index update failed", "err", err)
		os.Exit(1)
	}
}
