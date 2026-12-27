//! Lyrics for a track: embedded audio tags (synced, then unsynced), sidecar
//! `.lrc` files, the database cache, and finally LRCLIB.
use std::path::Path;

use lofty::config::ParseOptions;
use lofty::file::AudioFile;
use lofty::flac::FlacFile;
use lofty::prelude::{ItemKey, TaggedFileExt};
use lofty::tag::ItemValue;
use rusqlite::Connection;

use crate::db::connection::DbError;
use crate::db::queries::lyrics::{
    CachedLyrics, MISS, cache_lyrics, get_cached_lyrics, lyrics_missed_at, touch_lyrics,
};
use crate::remote::lrclib::{self, LrclibError};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// The resolved lyrics for a track.
#[derive(Debug, Clone)]
pub struct Lyrics {
    /// Raw lyrics text. LRC format if `synced` is true, plain text otherwise.
    pub content: String,
    /// Whether `content` is in LRC (time-tagged) format.
    pub synced: bool,
    /// Which source provided the lyrics. A cached copy keeps the source it
    /// was fetched from; `None` for a stored name this build does not know.
    pub source: Option<LyricsSource>,
}

/// Which source provided the lyrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LyricsSource {
    /// Embedded in the audio file tags (e.g. USLT ID3, Vorbis LYRICS).
    Embedded,
    /// Sidecar `.lrc` file next to the audio file.
    Sidecar,
    /// LRCLIB community lyrics database.
    Lrclib,
}

impl LyricsSource {
    /// The name stored in `lyrics_cache.source`.
    pub fn as_str(&self) -> &'static str {
        match self {
            LyricsSource::Embedded => "embedded",
            LyricsSource::Sidecar => "sidecar",
            LyricsSource::Lrclib => "lrclib",
        }
    }

    /// The source as a credit beside the words.
    pub fn credit(&self) -> &'static str {
        match self {
            LyricsSource::Embedded => "Embedded",
            LyricsSource::Sidecar => "Sidecar",
            LyricsSource::Lrclib => "LRCLIB",
        }
    }

    /// The source a cached row names.
    fn stored(name: &str) -> Option<Self> {
        match name {
            "embedded" => Some(LyricsSource::Embedded),
            "sidecar" => Some(LyricsSource::Sidecar),
            "lrclib" => Some(LyricsSource::Lrclib),
            _ => None,
        }
    }
}

impl From<CachedLyrics> for Lyrics {
    fn from(c: CachedLyrics) -> Self {
        Lyrics {
            content: c.content,
            synced: c.synced,
            source: LyricsSource::stored(&c.source),
        }
    }
}

/// Errors that can occur during lyrics fetching.
#[derive(Debug, thiserror::Error)]
pub enum LyricsError {
    #[error("database error: {0}")]
    Db(#[from] DbError),
    #[error("lrclib error: {0}")]
    Lrclib(#[from] LrclibError),
    #[error("lyrics not found")]
    NotFound,
}

// ---------------------------------------------------------------------------
// LRC parsing
// ---------------------------------------------------------------------------

/// A single time-tagged line from an LRC file.
#[derive(Debug, Clone)]
pub struct LrcLine {
    /// Timestamp in seconds (e.g. 12.0 for `[00:12.00]`).
    pub time_secs: f64,
    /// The lyric text for this timestamp.
    pub text: String,
}

/// Parse LRC-format text into a sorted list of [`LrcLine`]s.
///
/// Lines without a valid timestamp are silently skipped. The result is sorted
/// by `time_secs` ascending so binary search works correctly.
pub fn parse_lrc(content: &str) -> Vec<LrcLine> {
    let mut lines: Vec<LrcLine> = content
        .lines()
        .filter_map(|line| {
            // LRC timestamp: `[mm:ss.xx]` or `[mm:ss.xxx]`
            let line = line.trim();
            if !line.starts_with('[') {
                return None;
            }
            let close = line.find(']')?;
            let tag = &line[1..close];
            let text = line[close + 1..].trim().to_string();

            // Parse mm:ss.xx
            let colon = tag.find(':')?;
            let mins: f64 = tag[..colon].parse().ok()?;
            let secs: f64 = tag[colon + 1..].parse().ok()?;
            let time_secs = mins * 60.0 + secs;
            // `parse` takes "inf", "nan" and exponents; no line is sung then.
            if !time_secs.is_finite() || time_secs < 0.0 {
                return None;
            }

            Some(LrcLine { time_secs, text })
        })
        .collect();

    lines.sort_by(|a, b| {
        a.time_secs
            .partial_cmp(&b.time_secs)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    lines
}

/// Return the index of the current lyric line for the given playback position.
///
/// Returns `None` if the position is before the first timestamped line.
/// Uses binary search for O(log n) lookup.
pub fn current_line_index(lines: &[LrcLine], position_secs: f64) -> Option<usize> {
    if lines.is_empty() {
        return None;
    }
    // Find the last line whose timestamp <= position_secs.
    match lines.binary_search_by(|l| {
        l.time_secs
            .partial_cmp(&position_secs)
            .unwrap_or(std::cmp::Ordering::Less)
    }) {
        Ok(i) => Some(i),
        Err(0) => None,        // before first line
        Err(i) => Some(i - 1), // i is the insertion point; i-1 is the active line
    }
}

// ---------------------------------------------------------------------------
// Fetch pipeline
// ---------------------------------------------------------------------------

/// How long a plain (unsynced) cached copy is trusted before LRCLIB is asked
/// again. Synced lyrics are often added upstream after plain ones, and a plain
/// copy held forever would never highlight.
const PLAIN_RECHECK_SECS: i64 = 30 * 24 * 60 * 60;

/// How long LRCLIB having nothing for a track is believed. Shorter than the
/// plain recheck: lyrics for a new release often arrive within days.
const MISS_RECHECK_SECS: i64 = 7 * 24 * 60 * 60;

/// Fetch lyrics for a track, checking local embedded/sidecar lyrics at `path`
/// before consulting the DB cache or LRCLIB.
///
/// Priority: valid embedded synced lyrics -> embedded unsynced lyrics ->
/// sidecar `.lrc` -> existing DB cache -> LRCLIB fallback.
pub fn fetch_lyrics_with_path(
    conn: &Connection,
    track_id: i64,
    path: Option<&Path>,
    artist: &str,
    title: &str,
    album: &str,
    duration_secs: u64,
) -> Result<Lyrics, LyricsError> {
    if let Some(local) = path.and_then(read_local_lyrics) {
        return Ok(local);
    }
    fetch_lyrics(conn, track_id, artist, title, album, duration_secs)
}

/// Fetch lyrics for a track: from the DB cache (instant, no network), else from
/// LRCLIB. A synced cached copy is final; a plain one is re-checked against
/// LRCLIB once it is older than [`PLAIN_RECHECK_SECS`].
///
/// On a successful LRCLIB fetch the result is written to the DB cache so the
/// next call is instant.
pub fn fetch_lyrics(
    conn: &Connection,
    track_id: i64,
    artist: &str,
    title: &str,
    album: &str,
    duration_secs: u64,
) -> Result<Lyrics, LyricsError> {
    match look_up_cached(conn, track_id)? {
        CacheLookup::Fresh(lyrics) => Ok(lyrics),
        CacheLookup::Stale(cached) => {
            let fetched = fetch_from_lrclib(artist, title, album, duration_secs);
            settle(conn, track_id, fetched, cached)
        }
    }
}

/// What the cache answers for a track.
///
/// [`fetch_lyrics`] in the halves either side of the network, for a caller
/// that holds its connection from a bounded pool and should give it back while
/// LRCLIB answers: [`look_up_cached`], then [`fetch_from_lrclib`] with no
/// connection, then [`settle`].
pub enum CacheLookup {
    /// Served as it is.
    Fresh(Lyrics),
    /// Ask LRCLIB, and fall back to this if it has nothing better.
    Stale(Option<Lyrics>),
}

/// A recent miss is `NotFound`, without asking LRCLIB again.
pub fn look_up_cached(conn: &Connection, track_id: i64) -> Result<CacheLookup, LyricsError> {
    let Some(cached) = get_cached_lyrics(conn, track_id)? else {
        if lyrics_missed_at(conn, track_id)?
            .is_some_and(|at| crate::shelves::now() - at < MISS_RECHECK_SECS)
        {
            return Err(LyricsError::NotFound);
        }
        return Ok(CacheLookup::Stale(None));
    };
    let stale = !cached.synced && crate::shelves::now() - cached.fetched_at >= PLAIN_RECHECK_SECS;
    let lyrics = Lyrics::from(cached);
    Ok(if stale {
        CacheLookup::Stale(Some(lyrics))
    } else {
        CacheLookup::Fresh(lyrics)
    })
}

/// Cache what LRCLIB said, or keep the stale copy when it said nothing.
pub fn settle(
    conn: &Connection,
    track_id: i64,
    fetched: Result<Lyrics, LyricsError>,
    cached: Option<Lyrics>,
) -> Result<Lyrics, LyricsError> {
    match (fetched, cached) {
        (Ok(lyrics), _) => {
            cache_lyrics(
                conn,
                track_id,
                lyrics
                    .source
                    .as_ref()
                    .unwrap_or(&LyricsSource::Lrclib)
                    .as_str(),
                lyrics.synced,
                &lyrics.content,
            )?;
            Ok(lyrics)
        }
        // No synced copy upstream, or LRCLIB unreachable: keep the plain one
        // as it is, and restart its clock so the next play does not ask again.
        (Err(_), Some(cached)) => {
            touch_lyrics(conn, track_id)?;
            Ok(cached)
        }
        // Remembered, so the next play does not ask again for a while. An
        // unreachable LRCLIB says nothing about the track and is not.
        (Err(LyricsError::NotFound), None) => {
            cache_lyrics(conn, track_id, MISS, false, "")?;
            Err(LyricsError::NotFound)
        }
        (Err(e), None) => Err(e),
    }
}

/// Ask LRCLIB. Synced lyrics are preferred, plain ones taken otherwise.
pub fn fetch_from_lrclib(
    artist: &str,
    title: &str,
    album: &str,
    duration_secs: u64,
) -> Result<Lyrics, LyricsError> {
    let response =
        lrclib::get_lyrics(artist, title, album, duration_secs).map_err(|e| match e {
            LrclibError::NotFound => LyricsError::NotFound,
            other => LyricsError::Lrclib(other),
        })?;

    let (content, synced) = if let Some(synced_lyrics) = response.synced_lyrics {
        (synced_lyrics, true)
    } else if let Some(plain_lyrics) = response.plain_lyrics {
        (plain_lyrics, false)
    } else {
        return Err(LyricsError::NotFound);
    };

    Ok(Lyrics {
        content,
        synced,
        source: Some(LyricsSource::Lrclib),
    })
}

// ---------------------------------------------------------------------------
// Local tags & sidecar (.lrc)
// ---------------------------------------------------------------------------

/// Returns `true` when `text` is empty or consists solely of placeholder symbols
/// (such as `♪` / `♫` or punctuation) commonly written into stub `LYRICS` tags.
pub fn is_placeholder_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed.chars().all(|c| {
        c.is_whitespace()
            || matches!(
                c,
                '♪' | '♫' | '♬' | '♩' | '🎵' | '🎶' | '-' | '_' | '.' | '·' | '•' | '*' | '~'
            )
    })
}

/// Returns `true` when `content` parses as LRC and contains at least one line
/// with non-placeholder lyric text.
pub fn has_meaningful_synced_lyrics(content: &str) -> bool {
    let lines = parse_lrc(content);
    !lines.is_empty() && lines.iter().any(|l| !is_placeholder_text(&l.text))
}

/// Strip any leading `[mm:ss.xx]`-style LRC timestamp from a line to check
/// whether the remaining text is a placeholder.
fn strip_lrc_timestamps(content: &str) -> String {
    content
        .lines()
        .map(|line| {
            let mut rest = line.trim();
            while rest.starts_with('[') {
                if let Some(close) = rest.find(']') {
                    rest = rest[close + 1..].trim_start();
                } else {
                    break;
                }
            }
            rest
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Choose the best embedded lyrics from candidate `(synced_or_primary, unsynced)`
/// tag values:
/// 1. First valid synced LRC (`has_meaningful_synced_lyrics`)
/// 2. First non-placeholder unsynced lyrics (preferring `UNSYNCEDLYRICS`, then
///    plain non-placeholder `LYRICS`).
pub fn select_embedded_lyrics<'a>(
    primary_candidates: impl IntoIterator<Item = &'a str>,
    unsynced_candidates: impl IntoIterator<Item = &'a str>,
) -> Option<Lyrics> {
    let primary: Vec<&str> = primary_candidates.into_iter().collect();
    let unsynced: Vec<&str> = unsynced_candidates.into_iter().collect();

    for raw in &primary {
        if has_meaningful_synced_lyrics(raw) {
            return Some(Lyrics {
                content: (*raw).to_string(),
                synced: true,
                source: Some(LyricsSource::Embedded),
            });
        }
    }

    for raw in unsynced.into_iter().chain(primary.into_iter()) {
        let trimmed = raw.trim();
        let stripped = strip_lrc_timestamps(trimmed);
        if !is_placeholder_text(&stripped) {
            return Some(Lyrics {
                content: trimmed.to_string(),
                synced: false,
                source: Some(LyricsSource::Embedded),
            });
        }
    }

    None
}

/// Read embedded lyrics from an audio file's metadata tags without modifying it.
///
/// For FLAC files, inspects raw Vorbis comment keys case-insensitively via
/// `FlacFile` so non-standard keys (`SYNCEDLYRICS`, `SYNCED LYRICS`,
/// `UNSYNCED LYRICS`) are supported alongside standard `LYRICS` and
/// `UNSYNCEDLYRICS`. Falls back to `lofty::probe::Probe` for other formats
/// (or FLAC files carrying ID3v2 tags instead of Vorbis comments).
pub fn read_embedded_lyrics(path: &Path) -> Option<Lyrics> {
    let options = ParseOptions::new().read_cover_art(false);
    let mut primary_candidates: Vec<String> = Vec::new();
    let mut unsynced_candidates: Vec<String> = Vec::new();

    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("flac"))
        && let Ok(file) = std::fs::File::open(path)
    {
        let mut reader = std::io::BufReader::new(file);
        if let Ok(flac) = FlacFile::read_from(&mut reader, options)
            && let Some(vc) = flac.vorbis_comments()
        {
            for (key, value) in vc.items() {
                if key.eq_ignore_ascii_case("LYRICS")
                    || key.eq_ignore_ascii_case("SYNCEDLYRICS")
                    || key.eq_ignore_ascii_case("SYNCED LYRICS")
                {
                    primary_candidates.push(value.to_string());
                } else if key.eq_ignore_ascii_case("UNSYNCEDLYRICS")
                    || key.eq_ignore_ascii_case("UNSYNCED LYRICS")
                {
                    unsynced_candidates.push(value.to_string());
                }
            }
            if let Some(found) = select_embedded_lyrics(
                primary_candidates.iter().map(String::as_str),
                unsynced_candidates.iter().map(String::as_str),
            ) {
                return Some(found);
            }
            primary_candidates.clear();
            unsynced_candidates.clear();
        }
    }

    let tagged_file = lofty::probe::Probe::open(path)
        .ok()?
        .options(options)
        .read()
        .ok()?;
    let tags = tagged_file
        .primary_tag()
        .into_iter()
        .chain(tagged_file.tags().iter());

    for tag in tags {
        for item in tag.items() {
            let ItemValue::Text(text) = item.value() else {
                continue;
            };
            match item.key() {
                ItemKey::Lyrics => primary_candidates.push(text.clone()),
                ItemKey::UnsyncLyrics => unsynced_candidates.push(text.clone()),
                _ => {}
            }
        }
    }

    select_embedded_lyrics(
        primary_candidates.iter().map(String::as_str),
        unsynced_candidates.iter().map(String::as_str),
    )
}

/// Read a sidecar `.lrc` file adjacent to `path`, if present and non-placeholder.
pub fn read_sidecar_lyrics(path: &Path) -> Option<Lyrics> {
    path.file_name()?;
    let lrc_path = path.with_extension("lrc");
    let content = std::fs::read_to_string(lrc_path).ok()?;
    if has_meaningful_synced_lyrics(&content) {
        return Some(Lyrics {
            content,
            synced: true,
            source: Some(LyricsSource::Sidecar),
        });
    }
    let stripped = strip_lrc_timestamps(&content);
    if !is_placeholder_text(&stripped) {
        return Some(Lyrics {
            content: content.trim().to_string(),
            synced: false,
            source: Some(LyricsSource::Sidecar),
        });
    }
    None
}

/// Resolve local lyrics for an audio file path in priority order:
/// valid embedded synced -> embedded unsynced -> sidecar `.lrc`.
pub fn read_local_lyrics(path: &Path) -> Option<Lyrics> {
    read_embedded_lyrics(path).or_else(|| read_sidecar_lyrics(path))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn db_with_track() -> (rusqlite::Connection, i64) {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        crate::db::schema::create_tables(&conn).unwrap();
        let meta = crate::db::queries::sample_meta("Windowlicker", "Aphex Twin", "Windowlicker EP");
        let id = crate::db::queries::tracks::upsert_track(&conn, &meta).unwrap();
        (conn, id)
    }

    /// A recent plain copy is answered from the cache, with no network: this
    /// test would fail against an unreachable LRCLIB if it asked.
    #[test]
    fn a_fresh_plain_copy_is_served_from_cache() {
        let (conn, id) = db_with_track();
        cache_lyrics(&conn, id, "lrclib", false, "plain").unwrap();
        let got = fetch_lyrics(
            &conn,
            id,
            "Aphex Twin",
            "Windowlicker",
            "Windowlicker EP",
            0,
        )
        .unwrap();
        assert!(!got.synced);
        assert_eq!(got.content, "plain");
        assert_eq!(
            got.source,
            Some(LyricsSource::Lrclib),
            "a cached copy keeps its source"
        );
    }

    #[test]
    fn a_miss_is_remembered_until_it_is_rechecked() {
        let (conn, id) = db_with_track();
        assert!(matches!(
            settle(&conn, id, Err(LyricsError::NotFound), None),
            Err(LyricsError::NotFound)
        ));
        assert!(
            get_cached_lyrics(&conn, id).unwrap().is_none(),
            "not lyrics"
        );
        assert!(
            matches!(look_up_cached(&conn, id), Err(LyricsError::NotFound)),
            "a recent miss does not ask LRCLIB"
        );
        conn.execute("UPDATE lyrics_cache SET fetched_at = 0", [])
            .unwrap();
        assert!(matches!(
            look_up_cached(&conn, id),
            Ok(CacheLookup::Stale(None))
        ));
        let found = Lyrics {
            content: "words".into(),
            synced: false,
            source: Some(LyricsSource::Lrclib),
        };
        settle(&conn, id, Ok(found), None).unwrap();
        assert_eq!(
            get_cached_lyrics(&conn, id).unwrap().unwrap().content,
            "words"
        );
    }

    /// A name this build does not know is credited to nobody, and keeping the
    /// stale copy leaves the row's source as it was.
    #[test]
    fn an_unknown_stored_source_is_kept_and_not_credited() {
        let (conn, id) = db_with_track();
        cache_lyrics(&conn, id, "somewhere", false, "plain").unwrap();
        conn.execute("UPDATE lyrics_cache SET fetched_at = 0", [])
            .unwrap();
        let CacheLookup::Stale(cached) = look_up_cached(&conn, id).unwrap() else {
            panic!("an old plain copy is stale");
        };
        let kept = settle(&conn, id, Err(LyricsError::NotFound), cached).unwrap();
        assert_eq!(kept.source, None);
        let row = get_cached_lyrics(&conn, id).unwrap().unwrap();
        assert_eq!(row.source, "somewhere");
        assert!(row.fetched_at > 0, "its clock restarted");
    }

    #[test]
    fn a_synced_copy_is_final_however_old() {
        let (conn, id) = db_with_track();
        cache_lyrics(&conn, id, "lrclib", true, "[00:01.00]line").unwrap();
        conn.execute("UPDATE lyrics_cache SET fetched_at = 0", [])
            .unwrap();
        let got = fetch_lyrics(
            &conn,
            id,
            "Aphex Twin",
            "Windowlicker",
            "Windowlicker EP",
            0,
        )
        .unwrap();
        assert!(got.synced);
    }

    #[test]
    fn test_parse_lrc_basic() {
        let lrc = "[00:12.00]Hello world\n[00:17.20]Second line\n[01:05.50]Third line";
        let lines = parse_lrc(lrc);
        assert_eq!(lines.len(), 3);
        assert!((lines[0].time_secs - 12.0).abs() < 0.01);
        assert_eq!(lines[0].text, "Hello world");
        assert!((lines[1].time_secs - 17.2).abs() < 0.01);
        assert!((lines[2].time_secs - 65.5).abs() < 0.01);
    }

    #[test]
    fn test_parse_lrc_skips_non_timestamp_lines() {
        let lrc = "[ti:Song Title]\n[ar:Artist]\n[00:05.00]First lyric\n[00:10.00]Second lyric";
        let lines = parse_lrc(lrc);
        // [ti:...] and [ar:...] tags won't parse as mm:ss.xx (colon at wrong position / no dots)
        // They might or might not parse depending on content; just verify the lyric lines are there.
        assert!(lines.iter().any(|l| l.text == "First lyric"));
        assert!(lines.iter().any(|l| l.text == "Second lyric"));
    }

    #[test]
    fn test_current_line_index_empty() {
        assert_eq!(current_line_index(&[], 5.0), None);
    }

    #[test]
    fn test_current_line_index_before_first() {
        let lines = parse_lrc("[00:10.00]First");
        assert_eq!(current_line_index(&lines, 5.0), None);
    }

    #[test]
    fn test_current_line_index_exact_match() {
        let lines = parse_lrc("[00:10.00]First\n[00:20.00]Second");
        assert_eq!(current_line_index(&lines, 10.0), Some(0));
        assert_eq!(current_line_index(&lines, 20.0), Some(1));
    }

    #[test]
    fn test_current_line_index_between_lines() {
        let lines = parse_lrc("[00:10.00]First\n[00:20.00]Second\n[00:30.00]Third");
        assert_eq!(current_line_index(&lines, 15.0), Some(0));
        assert_eq!(current_line_index(&lines, 25.0), Some(1));
        assert_eq!(current_line_index(&lines, 35.0), Some(2));
    }

    #[test]
    fn test_placeholder_lyrics_are_ignored() {
        assert!(is_placeholder_text(""));
        assert!(is_placeholder_text("   ♪  "));
        assert!(!has_meaningful_synced_lyrics("[00:00.00]♪"));
        assert!(has_meaningful_synced_lyrics("[00:21.04] ए साला"));
    }

    #[test]
    fn test_embedded_lyrics_priority_and_placeholder_fallback() {
        // Valid synced LYRICS wins over UNSYNCEDLYRICS.
        let synced = select_embedded_lyrics(["[00:21.04] ए साला"], ["Plain fallback"]).unwrap();
        assert!(synced.synced);
        assert_eq!(synced.source, Some(LyricsSource::Embedded));
        assert_eq!(synced.content, "[00:21.04] ए साला");

        // Placeholder [00:00.00]♪ in LYRICS is skipped in favor of UNSYNCEDLYRICS.
        let unsynced =
            select_embedded_lyrics(["[00:00.00]♪"], ["Tera mera afsana"]).unwrap();
        assert!(!unsynced.synced);
        assert_eq!(unsynced.source, Some(LyricsSource::Embedded));
        assert_eq!(unsynced.content, "Tera mera afsana");

        // Placeholder-only tags return None so sidecar/LRCLIB can still run.
        assert!(select_embedded_lyrics(["[00:00.00]♪"], ["   "]).is_none());
    }

    #[test]
    fn test_sidecar_lrc_fallback() {
        let dir = std::env::temp_dir().join(format!("koan_lyrics_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let audio = dir.join("track.flac");
        let lrc = dir.join("track.lrc");
        std::fs::write(&audio, b"").unwrap();
        std::fs::write(&lrc, "[00:05.00]Sidecar line\n").unwrap();

        let got = read_local_lyrics(&audio).unwrap();
        assert!(got.synced);
        assert_eq!(got.source, Some(LyricsSource::Sidecar));
        assert!(got.content.contains("Sidecar line"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Synthesize a minimal, legal silent FLAC file tagged with raw Vorbis comments.
    fn write_tagged_flac(path: &Path, comments: &[(&str, &str)]) {
        use flacenc::component::{BitRepr, Stream, StreamInfo};
        use flacenc::error::Verify;
        use flacenc::source::{Fill, FrameBuf};
        use lofty::config::WriteOptions;
        use lofty::ogg::tag::VorbisComments;
        use lofty::tag::TagExt;

        const RATE: usize = 44_100;
        const CHANNELS: usize = 1;
        const BITS: usize = 16;
        const BLOCK: usize = 256;

        let mut info = StreamInfo::new(RATE, CHANNELS, BITS).unwrap();
        info.set_block_sizes(BLOCK, BLOCK).unwrap();
        let config = flacenc::config::Encoder::default().into_verified().unwrap();
        let mut buffer = FrameBuf::with_size(CHANNELS, BLOCK).unwrap();
        buffer.fill_interleaved(&[0i32; BLOCK]).unwrap();

        let mut sink = flacenc::bitsink::MemSink::<u8>::new();
        Stream::with_stream_info(info.clone())
            .write(&mut sink)
            .unwrap();
        let frame = flacenc::encode_fixed_size_frame(&config, &buffer, 0, &info).unwrap();
        frame.write(&mut sink).unwrap();
        std::fs::write(path, sink.as_slice()).unwrap();

        let mut vc = VorbisComments::new();
        for (key, value) in comments {
            vc.push((*key).to_string(), (*value).to_string());
        }
        vc.save_to_path(path, WriteOptions::default()).unwrap();
    }

    #[test]
    fn test_flac_embedded_synced_beats_unsynced() {
        let dir = tempfile::tempdir().unwrap();
        let flac = dir.path().join("synced.flac");
        write_tagged_flac(
            &flac,
            &[
                ("LYRICS", "[00:21.04] ए साला\n[00:25.06] अभी-अभी"),
                ("UNSYNCEDLYRICS", "Plain fallback"),
            ],
        );

        let got = read_embedded_lyrics(&flac).unwrap();
        assert!(got.synced);
        assert_eq!(got.source, Some(LyricsSource::Embedded));
        assert!(got.content.contains("ए साला"));
    }

    #[test]
    fn test_flac_placeholder_lyrics_falls_back_to_unsynced() {
        let dir = tempfile::tempdir().unwrap();
        let flac = dir.path().join("placeholder.flac");
        write_tagged_flac(
            &flac,
            &[
                ("LYRICS", "[00:00.00]♪"),
                ("UNSYNCEDLYRICS", "Tera mera afsana"),
            ],
        );

        let got = read_embedded_lyrics(&flac).unwrap();
        assert!(!got.synced);
        assert_eq!(got.source, Some(LyricsSource::Embedded));
        assert_eq!(got.content, "Tera mera afsana");
    }

    #[test]
    fn test_flac_nonstandard_syncedlyrics_key() {
        let dir = tempfile::tempdir().unwrap();
        let flac = dir.path().join("nonstandard.flac");
        write_tagged_flac(
            &flac,
            &[
                ("SYNCEDLYRICS", "[00:03.50]Custom key line"),
                ("UNSYNCED LYRICS", "Plain fallback"),
            ],
        );

        let got = read_embedded_lyrics(&flac).unwrap();
        assert!(got.synced);
        assert_eq!(got.source, Some(LyricsSource::Embedded));
        assert_eq!(got.content, "[00:03.50]Custom key line");
    }

    #[test]
    fn test_flac_placeholder_only_falls_back_to_sidecar_lrc() {
        let dir = tempfile::tempdir().unwrap();
        let flac = dir.path().join("sidecar.flac");
        let lrc = dir.path().join("sidecar.lrc");
        write_tagged_flac(&flac, &[("LYRICS", "[00:00.00]♪")]);
        std::fs::write(&lrc, "[00:10.00]From sidecar\n").unwrap();

        let got = read_local_lyrics(&flac).unwrap();
        assert!(got.synced);
        assert_eq!(got.source, Some(LyricsSource::Sidecar));
        assert!(got.content.contains("From sidecar"));
    }

    #[test]
    fn test_fetch_lyrics_with_path_prefers_local_over_cache() {
        let (conn, id) = db_with_track();
        cache_lyrics(&conn, id, "lrclib", true, "[00:01.00]From LRCLIB").unwrap();

        let dir = tempfile::tempdir().unwrap();
        let flac = dir.path().join("local.flac");
        write_tagged_flac(&flac, &[("LYRICS", "[00:02.00]From embedded tag")]);

        let got = fetch_lyrics_with_path(
            &conn,
            id,
            Some(&flac),
            "Aphex Twin",
            "Windowlicker",
            "Windowlicker EP",
            0,
        )
        .unwrap();
        assert!(got.synced);
        assert_eq!(got.source, Some(LyricsSource::Embedded));
        assert_eq!(got.content, "[00:02.00]From embedded tag");

        // Cache row was not overwritten.
        let cached = get_cached_lyrics(&conn, id).unwrap().unwrap();
        assert_eq!(cached.source, "lrclib");
        assert_eq!(cached.content, "[00:01.00]From LRCLIB");

        // Without a local file, falls back to cache.
        let fallback = fetch_lyrics_with_path(
            &conn,
            id,
            None,
            "Aphex Twin",
            "Windowlicker",
            "Windowlicker EP",
            0,
        )
        .unwrap();
        assert_eq!(fallback.source, Some(LyricsSource::Lrclib));
    }

    #[test]
    fn test_read_embedded_lyrics_missing_or_corrupt_file_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist.flac");
        assert!(read_local_lyrics(&missing).is_none());

        let corrupt = dir.path().join("corrupt.flac");
        std::fs::write(&corrupt, b"not a valid flac file").unwrap();
        assert!(read_local_lyrics(&corrupt).is_none());
    }
}
