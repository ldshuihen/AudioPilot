use rusqlite::{Connection, OpenFlags, OptionalExtension};
use std::collections::HashMap;
use std::path::Path;

use crate::audio::encoder::DecodedAudio;
use crate::error::{AppError, AppResult};

// Audacity sampleFormat constants (from au3-math/SampleFormat.h)
const SAMPLE_FMT_INT16: i64 = 0x0002_0001;
const SAMPLE_FMT_INT24: i64 = 0x0004_0001;
const SAMPLE_FMT_FLOAT: i64 = 0x0004_000F;

// Audacity ProjectSerializer FieldTypes opcodes (from au3-project-file-io/ProjectSerializer.cpp)
const FT_CHAR_SIZE: u8 = 0;
const FT_START_TAG: u8 = 1;
const FT_END_TAG: u8 = 2;
const FT_STRING: u8 = 3;
const FT_INT: u8 = 4;
const FT_BOOL: u8 = 5;
const FT_LONG: u8 = 6;
const FT_LONG_LONG: u8 = 7;
const FT_SIZE_T: u8 = 8;
const FT_FLOAT: u8 = 9;
const FT_DOUBLE: u8 = 10;
const FT_DATA: u8 = 11;
const FT_RAW: u8 = 12;
const FT_PUSH: u8 = 13;
const FT_POP: u8 = 14;
const FT_NAME: u8 = 15;
const FT_BLOB: u8 = 16;

const DEFAULT_AUP_SAMPLE_RATE: u32 = 44_100;

/// Returns true if the path extension is `.aup4` or `.aup3`, or the file starts with the SQLite 3 header.
pub fn is_audacity_project_file(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if ext.eq_ignore_ascii_case("aup4") || ext.eq_ignore_ascii_case("aup3") {
            return true;
        }
    }
    if let Ok(mut file) = std::fs::File::open(path) {
        use std::io::Read;
        let mut magic = [0u8; 16];
        if file.read_exact(&mut magic).is_ok() && &magic == b"SQLite format 3\0" {
            return true;
        }
    }
    false
}

/// Decodes an Audacity 4 (`.aup4`) or Audacity 3 (`.aup3`) SQLite project file directly into PCM audio.
///
/// Opens the SQLite database strictly read-only so the user's Audacity project is never modified.
/// Parses the binary XML document from `project` (falling back to `autosave` and `project_history`),
/// reconstructs track/clip timelines from `sampleblocks`, mixes down unmuted/soloed tracks, and
/// falls back to concatenating raw `sampleblocks` if the project XML is missing or damaged.
pub fn decode_aup_project(path: &Path) -> AppResult<DecodedAudio> {
    let conn = open_aup_readonly(path)?;

    // Verify `sampleblocks` table exists
    let has_sampleblocks: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sampleblocks' LIMIT 1",
            [],
            |_| Ok(true),
        )
        .optional()
        .map_err(|e| AppError::Audio(format!("无法读取 AUP 工程结构: {e}")))?
        .unwrap_or(false);

    if !has_sampleblocks {
        return Err(AppError::Audio(
            "该文件不是有效的 Audacity .aup4/.aup3 工程（缺少 sampleblocks 音频表）".into(),
        ));
    }

    // Load project binary XML (project -> autosave -> latest project_history)
    let mut parsed_project = None;
    if let Some((dict, doc)) = load_project_blobs(&conn) {
        if let Ok(proj) = parse_binary_xml_project(&dict, &doc) {
            parsed_project = Some(proj);
        }
    }

    if let Some(proj) = parsed_project {
        if let Ok(Some(mixed)) = mixdown_parsed_project(&conn, &proj) {
            if !mixed.samples_f32.is_empty() {
                return Ok(mixed);
            }
        }
        // Fallback using parsed project sample rate if XML had no readable waveblocks
        let rate = proj.rate.unwrap_or(DEFAULT_AUP_SAMPLE_RATE);
        return fallback_concat_sampleblocks(&conn, rate);
    }

    fallback_concat_sampleblocks(&conn, DEFAULT_AUP_SAMPLE_RATE)
}

fn open_aup_readonly(path: &Path) -> AppResult<Connection> {
    let ro_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    if let Ok(conn) = Connection::open_with_flags(path, ro_flags) {
        return Ok(conn);
    }

    // Retry with SQLite URI `immutable=1` in case the project is currently open in Audacity or on read-only media
    let normalized = path.to_string_lossy().replace('\\', "/");
    let encoded = normalized
        .replace('%', "%25")
        .replace('#', "%23")
        .replace('?', "%3F");
    let uri = if encoded.starts_with('/') {
        format!("file:{encoded}?immutable=1")
    } else {
        format!("file:/{encoded}?immutable=1")
    };

    Connection::open_with_flags(
        &uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| {
        AppError::Audio(format!(
            "无法以只读方式打开 Audacity 工程（若正在 Audacity 中打开请先保存或关闭后再试）: {e}"
        ))
    })
}

fn load_project_blobs(conn: &Connection) -> Option<(Vec<u8>, Vec<u8>)> {
    let queries = [
        "SELECT dict, doc FROM project WHERE dict IS NOT NULL AND doc IS NOT NULL ORDER BY id ASC LIMIT 1",
        "SELECT dict, doc FROM autosave WHERE dict IS NOT NULL AND doc IS NOT NULL ORDER BY id ASC LIMIT 1",
        "SELECT dict, doc FROM project_history WHERE dict IS NOT NULL AND doc IS NOT NULL ORDER BY generation DESC LIMIT 1",
    ];
    for sql in queries {
        if let Ok(Some((dict, doc))) = conn
            .query_row(sql, [], |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, Vec<u8>>(1)?)))
            .optional()
        {
            if !doc.is_empty() {
                return Some((dict, doc));
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
enum AttrValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl AttrValue {
    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(v) => Some(v.round() as i64),
            Self::Bool(b) => Some(if *b { 1 } else { 0 }),
            Self::Str(s) => s.trim().parse::<i64>().ok(),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Str(s) => s.trim().parse::<f64>().ok(),
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Int(v) => Some(*v != 0),
            Self::Float(v) => Some(*v != 0.0),
            Self::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => Some(true),
                "0" | "false" | "no" => Some(false),
                _ => None,
            },
        }
    }
}

#[derive(Debug, Default)]
struct ParsedAupProject {
    rate: Option<u32>,
    tracks: Vec<ParsedWaveTrack>,
}

#[derive(Debug, Default)]
struct ParsedWaveTrack {
    rate: Option<u32>,
    mute: bool,
    solo: bool,
    gain: f32,
    clips: Vec<ParsedWaveClip>,
}

#[derive(Debug, Default)]
struct ParsedWaveClip {
    offset_sec: f64,
    trim_left_sec: f64,
    trim_right_sec: f64,
    sequences: Vec<ParsedSequence>,
}

#[derive(Debug, Default)]
struct ParsedSequence {
    blocks: Vec<ParsedWaveBlock>,
}

#[derive(Debug, Clone)]
struct ParsedWaveBlock {
    start: i64,
    len: usize,
    block_id: i64,
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_u8(&mut self) -> AppResult<u8> {
        if self.pos >= self.buf.len() {
            return Err(AppError::Audio("AUP 二进制 XML 意外结束".into()));
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_bytes(&mut self, len: usize) -> AppResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| AppError::Audio("AUP 字段长度溢出".into()))?;
        if end > self.buf.len() {
            return Err(AppError::Audio("AUP 二进制 XML 字段截断".into()));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u16(&mut self) -> AppResult<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i32(&mut self) -> AppResult<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u32(&mut self) -> AppResult<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i64(&mut self) -> AppResult<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> AppResult<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> AppResult<f64> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn decode_aup_string(bytes: &[u8], char_size: u8) -> String {
    match char_size {
        1 => String::from_utf8_lossy(bytes).into_owned(),
        2 => {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        4 => bytes
            .chunks_exact(4)
            .filter_map(|c| char::from_u32(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn parse_binary_xml_project(dict: &[u8], doc: &[u8]) -> AppResult<ParsedAupProject> {
    let mut combined = Vec::with_capacity(dict.len() + doc.len());
    combined.extend_from_slice(dict);
    combined.extend_from_slice(doc);

    let mut reader = BinReader::new(&combined);
    let mut ids: HashMap<u16, String> = HashMap::new();
    let mut id_stack: Vec<HashMap<u16, String>> = Vec::new();
    let mut char_size: u8 = 1;

    let mut project = ParsedAupProject::default();
    let mut pending_tag: Option<String> = None;
    let mut pending_attrs: Vec<(String, AttrValue)> = Vec::new();

    let mut cur_track: Option<ParsedWaveTrack> = None;
    let mut cur_clip: Option<ParsedWaveClip> = None;
    let mut cur_seq: Option<ParsedSequence> = None;

    let flush_pending = |pending_tag: &mut Option<String>,
                         pending_attrs: &mut Vec<(String, AttrValue)>,
                         project: &mut ParsedAupProject,
                         cur_track: &mut Option<ParsedWaveTrack>,
                         cur_clip: &mut Option<ParsedWaveClip>,
                         cur_seq: &mut Option<ParsedSequence>| {
        let Some(tag) = pending_tag.take() else {
            return;
        };
        let attrs = std::mem::take(pending_attrs);
        let find = |key: &str| -> Option<&AttrValue> {
            attrs
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        };

        match tag.as_str() {
            "project" => {
                if let Some(r) = find("rate").and_then(AttrValue::as_f64) {
                    if r > 0.0 {
                        project.rate = Some(r.round() as u32);
                    }
                }
            }
            "wavetrack" => {
                let rate = find("rate")
                    .and_then(AttrValue::as_f64)
                    .filter(|&r| r > 0.0)
                    .map(|r| r.round() as u32);
                let mute = find("mute").and_then(AttrValue::as_bool).unwrap_or(false);
                let solo = find("solo").and_then(AttrValue::as_bool).unwrap_or(false);
                let gain = find("gain")
                    .and_then(AttrValue::as_f64)
                    .map(|g| g as f32)
                    .unwrap_or(1.0);
                *cur_track = Some(ParsedWaveTrack {
                    rate,
                    mute,
                    solo,
                    gain,
                    clips: Vec::new(),
                });
            }
            "waveclip" => {
                let offset_sec = find("offset").and_then(AttrValue::as_f64).unwrap_or(0.0);
                let trim_left_sec = find("trimLeft").and_then(AttrValue::as_f64).unwrap_or(0.0);
                let trim_right_sec = find("trimRight").and_then(AttrValue::as_f64).unwrap_or(0.0);
                *cur_clip = Some(ParsedWaveClip {
                    offset_sec,
                    trim_left_sec,
                    trim_right_sec,
                    sequences: Vec::new(),
                });
            }
            "sequence" => {
                *cur_seq = Some(ParsedSequence::default());
            }
            "waveblock" => {
                let start = find("start").and_then(AttrValue::as_i64).unwrap_or(0);
                let len = find("len")
                    .and_then(AttrValue::as_i64)
                    .unwrap_or(0)
                    .max(0) as usize;
                if let Some(block_id) = find("blockid").and_then(AttrValue::as_i64) {
                    if let Some(seq) = cur_seq.as_mut() {
                        seq.blocks.push(ParsedWaveBlock {
                            start,
                            len,
                            block_id,
                        });
                    }
                }
            }
            _ => {}
        }
    };

    while !reader.is_eof() {
        let op = reader.read_u8()?;
        match op {
            FT_CHAR_SIZE => {
                char_size = reader.read_u8()?;
            }
            FT_PUSH => {
                id_stack.push(ids.clone());
                ids.clear();
            }
            FT_POP => {
                if let Some(prev) = id_stack.pop() {
                    ids = prev;
                }
            }
            FT_NAME => {
                let id = reader.read_u16()?;
                let len = reader.read_u16()? as usize;
                let raw = reader.read_bytes(len)?;
                ids.insert(id, decode_aup_string(raw, char_size));
            }
            FT_START_TAG => {
                flush_pending(
                    &mut pending_tag,
                    &mut pending_attrs,
                    &mut project,
                    &mut cur_track,
                    &mut cur_clip,
                    &mut cur_seq,
                );
                let id = reader.read_u16()?;
                let name = ids
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| AppError::Audio(format!("AUP 字典缺少标签 ID {id}")))?;
                pending_tag = Some(name);
            }
            FT_END_TAG => {
                flush_pending(
                    &mut pending_tag,
                    &mut pending_attrs,
                    &mut project,
                    &mut cur_track,
                    &mut cur_clip,
                    &mut cur_seq,
                );
                let id = reader.read_u16()?;
                let name = ids.get(&id).map(String::as_str).unwrap_or("");
                match name {
                    "sequence" => {
                        if let Some(seq) = cur_seq.take() {
                            if let Some(clip) = cur_clip.as_mut() {
                                clip.sequences.push(seq);
                            } else if let Some(track) = cur_track.as_mut() {
                                // Legacy/flat track sequence without explicit <waveclip>
                                track.clips.push(ParsedWaveClip {
                                    offset_sec: 0.0,
                                    trim_left_sec: 0.0,
                                    trim_right_sec: 0.0,
                                    sequences: vec![seq],
                                });
                            }
                        }
                    }
                    "waveclip" => {
                        if let Some(clip) = cur_clip.take() {
                            if let Some(track) = cur_track.as_mut() {
                                track.clips.push(clip);
                            }
                        }
                    }
                    "wavetrack" => {
                        if let Some(track) = cur_track.take() {
                            project.tracks.push(track);
                        }
                    }
                    _ => {}
                }
            }
            FT_STRING => {
                let id = reader.read_u16()?;
                let len = reader.read_i32()?.max(0) as usize;
                let raw = reader.read_bytes(len)?;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((
                        name.clone(),
                        AttrValue::Str(decode_aup_string(raw, char_size)),
                    ));
                }
            }
            FT_INT => {
                let id = reader.read_u16()?;
                let val = reader.read_i32()? as i64;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Int(val)));
                }
            }
            FT_BOOL => {
                let id = reader.read_u16()?;
                let val = reader.read_u8()? != 0;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Bool(val)));
                }
            }
            FT_LONG => {
                let id = reader.read_u16()?;
                let val = reader.read_i32()? as i64;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Int(val)));
                }
            }
            FT_LONG_LONG => {
                let id = reader.read_u16()?;
                let val = reader.read_i64()?;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Int(val)));
                }
            }
            FT_SIZE_T => {
                let id = reader.read_u16()?;
                let val = reader.read_u32()? as i64;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Int(val)));
                }
            }
            FT_FLOAT => {
                let id = reader.read_u16()?;
                let val = reader.read_f32()? as f64;
                let _digits = reader.read_i32()?;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Float(val)));
                }
            }
            FT_DOUBLE => {
                let id = reader.read_u16()?;
                let val = reader.read_f64()?;
                let _digits = reader.read_i32()?;
                if let Some(name) = ids.get(&id) {
                    pending_attrs.push((name.clone(), AttrValue::Float(val)));
                }
            }
            FT_DATA | FT_RAW => {
                flush_pending(
                    &mut pending_tag,
                    &mut pending_attrs,
                    &mut project,
                    &mut cur_track,
                    &mut cur_clip,
                    &mut cur_seq,
                );
                let len = reader.read_i32()?.max(0) as usize;
                let _ = reader.read_bytes(len)?;
            }
            FT_BLOB => {
                let _id = reader.read_u16()?;
                let len = reader.read_i32()?.max(0) as usize;
                let _ = reader.read_bytes(len)?;
            }
            other => {
                return Err(AppError::Audio(format!(
                    "无法识别的 AUP 二进制 XML 字段类型: {other}"
                )));
            }
        }
    }

    flush_pending(
        &mut pending_tag,
        &mut pending_attrs,
        &mut project,
        &mut cur_track,
        &mut cur_clip,
        &mut cur_seq,
    );
    if let Some(seq) = cur_seq.take() {
        if let Some(clip) = cur_clip.as_mut() {
            clip.sequences.push(seq);
        }
    }
    if let Some(clip) = cur_clip.take() {
        if let Some(track) = cur_track.as_mut() {
            track.clips.push(clip);
        }
    }
    if let Some(track) = cur_track.take() {
        project.tracks.push(track);
    }

    Ok(project)
}

fn decode_sampleblock_bytes(sample_format: i64, bytes: &[u8]) -> Vec<f32> {
    match sample_format {
        SAMPLE_FMT_INT16 => bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0)
            .collect(),
        SAMPLE_FMT_INT24 => {
            // Audacity stores int24Sample as 4-byte little-endian signed 32-bit integers scaled to 24-bit [-2^23, 2^23-1]
            bytes
                .chunks_exact(4)
                .map(|c| {
                    let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    (v as f32 / 8_388_608.0).clamp(-1.0, 1.0)
                })
                .collect()
        }
        SAMPLE_FMT_FLOAT => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => {
            // Best-effort fallback: treat 4-byte aligned blobs as f32
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
    }
}

fn read_sequence_samples(conn: &Connection, seq: &ParsedSequence) -> AppResult<Vec<f32>> {
    let mut blocks = seq.blocks.clone();
    blocks.sort_by_key(|b| b.start);

    let mut stmt = conn
        .prepare("SELECT sampleformat, samples FROM sampleblocks WHERE blockid = ?1")
        .map_err(|e| AppError::Audio(format!("查询 AUP sampleblocks 失败: {e}")))?;

    let mut out = Vec::new();
    for b in blocks {
        if b.block_id <= 0 {
            let silent_len = if b.len > 0 {
                b.len
            } else {
                (-b.block_id).max(0) as usize
            };
            out.resize(out.len() + silent_len, 0.0);
            continue;
        }

        if let Some((fmt, blob)) = stmt
            .query_row([b.block_id], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
            })
            .optional()
            .map_err(|e| AppError::Audio(format!("读取 AUP 音频块 {} 失败: {e}", b.block_id)))?
        {
            let mut decoded = decode_sampleblock_bytes(fmt, &blob);
            if b.len > 0 && decoded.len() > b.len {
                decoded.truncate(b.len);
            }
            out.extend_from_slice(&decoded);
        } else if b.len > 0 {
            // Missing block fallback: fill silence rather than failing entire import
            out.resize(out.len() + b.len, 0.0);
        }
    }
    Ok(out)
}

fn resample_linear_mono(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == dst_rate || src_rate == 0 || dst_rate == 0 {
        return samples.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last_idx = samples.len() - 1;
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = (src_pos.floor() as usize).min(last_idx);
        let next_idx = (idx + 1).min(last_idx);
        let frac = (src_pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next_idx] * frac);
    }
    out
}

fn mixdown_parsed_project(
    conn: &Connection,
    proj: &ParsedAupProject,
) -> AppResult<Option<DecodedAudio>> {
    if proj.tracks.is_empty() {
        return Ok(None);
    }

    // Respect solo/mute flags; if every track is muted, include all tracks so import still yields audio
    let any_solo = proj.tracks.iter().any(|t| t.solo);
    let mut active_tracks: Vec<&ParsedWaveTrack> = proj
        .tracks
        .iter()
        .filter(|t| if any_solo { t.solo } else { !t.mute })
        .collect();
    if active_tracks.is_empty() {
        active_tracks = proj.tracks.iter().collect();
    }

    let target_rate = proj
        .rate
        .or_else(|| active_tracks.iter().find_map(|t| t.rate))
        .unwrap_or(DEFAULT_AUP_SAMPLE_RATE);

    let max_channels = active_tracks
        .iter()
        .flat_map(|t| t.clips.iter())
        .map(|c| c.sequences.len())
        .max()
        .unwrap_or(0);
    if max_channels == 0 {
        return Ok(None);
    }
    let out_channels: u16 = if max_channels >= 2 { 2 } else { 1 };

    struct PlacedClip {
        start_frame: usize,
        gain: f32,
        channels: Vec<Vec<f32>>,
    }

    let mut placed: Vec<PlacedClip> = Vec::new();
    let mut total_frames: usize = 0;

    for track in active_tracks {
        let track_rate = track.rate.unwrap_or(target_rate);
        let gain = if track.gain.is_finite() {
            track.gain
        } else {
            1.0
        };

        for clip in &track.clips {
            if clip.sequences.is_empty() {
                continue;
            }
            let mut ch_buffers = Vec::with_capacity(clip.sequences.len());
            for seq in &clip.sequences {
                let raw = read_sequence_samples(conn, seq)?;
                if raw.is_empty() {
                    continue;
                }

                let trim_left_samples = ((clip.trim_left_sec.max(0.0)) * track_rate as f64).round()
                    as usize;
                let trim_right_samples = ((clip.trim_right_sec.max(0.0)) * track_rate as f64)
                    .round() as usize;

                let start_idx = trim_left_samples.min(raw.len());
                let end_idx = raw.len().saturating_sub(trim_right_samples).max(start_idx);
                let trimmed = &raw[start_idx..end_idx];
                if trimmed.is_empty() {
                    continue;
                }

                let resampled = if track_rate != target_rate {
                    resample_linear_mono(trimmed, track_rate, target_rate)
                } else {
                    trimmed.to_vec()
                };
                ch_buffers.push(resampled);
            }

            if ch_buffers.is_empty() {
                continue;
            }

            let play_start_sec = (clip.offset_sec + clip.trim_left_sec).max(0.0);
            let start_frame = (play_start_sec * target_rate as f64).round() as usize;
            let clip_frames = ch_buffers.iter().map(|b| b.len()).max().unwrap_or(0);
            total_frames = total_frames.max(start_frame + clip_frames);

            placed.push(PlacedClip {
                start_frame,
                gain,
                channels: ch_buffers,
            });
        }
    }

    if placed.is_empty() || total_frames == 0 {
        return Ok(None);
    }

    let ch_usize = out_channels as usize;
    let mut mix = vec![0.0_f32; total_frames * ch_usize];

    for clip in placed {
        if out_channels == 1 {
            let num_src_ch = clip.channels.len().max(1) as f32;
            for src in &clip.channels {
                for (i, &s) in src.iter().enumerate() {
                    mix[clip.start_frame + i] += (s * clip.gain) / num_src_ch;
                }
            }
        } else {
            // Stereo mixdown: mono clip duplicates into both L/R; stereo maps 0->L, 1->R
            let left = &clip.channels[0];
            let right = if clip.channels.len() > 1 {
                &clip.channels[1]
            } else {
                &clip.channels[0]
            };
            let frames = left.len().max(right.len());
            for i in 0..frames {
                let dst = (clip.start_frame + i) * 2;
                if i < left.len() {
                    mix[dst] += left[i] * clip.gain;
                }
                if i < right.len() {
                    mix[dst + 1] += right[i] * clip.gain;
                }
            }
        }
    }

    // Soft-normalize only if multi-track sum exceeds full scale
    let peak = mix.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    if peak > 1.0 {
        let inv = 1.0 / peak;
        for s in &mut mix {
            *s *= inv;
        }
    }

    Ok(Some(DecodedAudio {
        samples_f32: mix,
        sample_rate: target_rate,
        channels: out_channels,
    }))
}

fn fallback_concat_sampleblocks(conn: &Connection, sample_rate: u32) -> AppResult<DecodedAudio> {
    let mut stmt = conn
        .prepare("SELECT sampleformat, samples FROM sampleblocks ORDER BY blockid ASC")
        .map_err(|e| AppError::Audio(format!("读取 AUP sampleblocks 失败: {e}")))?;

    let rows = stmt
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?)))
        .map_err(|e| AppError::Audio(format!("遍历 AUP sampleblocks 失败: {e}")))?;

    let mut samples_f32 = Vec::new();
    for row in rows {
        let (fmt, blob) =
            row.map_err(|e| AppError::Audio(format!("解析 AUP sampleblock 失败: {e}")))?;
        samples_f32.extend(decode_sampleblock_bytes(fmt, &blob));
    }

    if samples_f32.is_empty() {
        return Err(AppError::Audio(
            "该 Audacity .aup4/.aup3 工程不包含任何音频采样块".into(),
        ));
    }

    Ok(DecodedAudio {
        samples_f32,
        sample_rate,
        channels: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestBinXmlWriter {
        dict: Vec<u8>,
        doc: Vec<u8>,
        names: HashMap<String, u16>,
    }

    impl TestBinXmlWriter {
        fn new_utf16() -> Self {
            let mut dict = Vec::new();
            dict.push(FT_CHAR_SIZE);
            dict.push(2); // UTF-16LE (Windows Audacity default)
            Self {
                dict,
                doc: Vec::new(),
                names: HashMap::new(),
            }
        }

        fn intern(&mut self, name: &str) -> u16 {
            if let Some(&id) = self.names.get(name) {
                return id;
            }
            let id = self.names.len() as u16;
            self.names.insert(name.to_string(), id);
            let utf16: Vec<u8> = name
                .encode_utf16()
                .flat_map(|u| u.to_le_bytes())
                .collect();
            self.dict.push(FT_NAME);
            self.dict.extend_from_slice(&id.to_le_bytes());
            self.dict.extend_from_slice(&(utf16.len() as u16).to_le_bytes());
            self.dict.extend_from_slice(&utf16);
            id
        }

        fn start_tag(&mut self, name: &str) {
            let id = self.intern(name);
            self.doc.push(FT_START_TAG);
            self.doc.extend_from_slice(&id.to_le_bytes());
        }

        fn end_tag(&mut self, name: &str) {
            let id = self.intern(name);
            self.doc.push(FT_END_TAG);
            self.doc.extend_from_slice(&id.to_le_bytes());
        }

        fn attr_double(&mut self, name: &str, v: f64) {
            let id = self.intern(name);
            self.doc.push(FT_DOUBLE);
            self.doc.extend_from_slice(&id.to_le_bytes());
            self.doc.extend_from_slice(&v.to_le_bytes());
            self.doc.extend_from_slice(&6_i32.to_le_bytes());
        }

        fn attr_i64(&mut self, name: &str, v: i64) {
            let id = self.intern(name);
            self.doc.push(FT_LONG_LONG);
            self.doc.extend_from_slice(&id.to_le_bytes());
            self.doc.extend_from_slice(&v.to_le_bytes());
        }

        fn attr_blob(&mut self, name: &str, bytes: &[u8]) {
            let id = self.intern(name);
            self.doc.push(FT_BLOB);
            self.doc.extend_from_slice(&id.to_le_bytes());
            self.doc.extend_from_slice(&(bytes.len() as i32).to_le_bytes());
            self.doc.extend_from_slice(bytes);
        }
    }

    fn create_aup4_schema(conn: &Connection) {
        conn.execute_batch(
            "CREATE TABLE project (id INTEGER PRIMARY KEY, dict BLOB, doc BLOB);
             CREATE TABLE autosave (id INTEGER PRIMARY KEY, dict BLOB, doc BLOB);
             CREATE TABLE project_history (generation INTEGER PRIMARY KEY AUTOINCREMENT, saved_at INTEGER, dict BLOB, doc BLOB);
             CREATE TABLE sampleblocks (
                 blockid INTEGER PRIMARY KEY AUTOINCREMENT,
                 sampleformat INTEGER,
                 summin REAL,
                 summax REAL,
                 sumrms REAL,
                 summary256 BLOB,
                 summary64k BLOB,
                 samples BLOB
             );",
        )
        .unwrap();
    }

    #[test]
    fn test_decode_aup4_utf16_binary_xml_with_float_int16_int24_and_silence() {
        let dir = tempfile::tempdir().unwrap();
        let aup4_path = dir.path().join("demo.aup4");
        let conn = Connection::open(&aup4_path).unwrap();
        create_aup4_schema(&conn);

        // Block 1: 400 float32 samples of 0.5
        let f32_bytes: Vec<u8> = vec![0.5_f32; 400]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        conn.execute(
            "INSERT INTO sampleblocks (blockid, sampleformat, samples) VALUES (1, ?1, ?2)",
            rusqlite::params![SAMPLE_FMT_FLOAT, f32_bytes],
        )
        .unwrap();

        // Block 2: 200 int16 samples of 16384 (~0.5)
        let i16_bytes: Vec<u8> = vec![16_384_i16; 200]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        conn.execute(
            "INSERT INTO sampleblocks (blockid, sampleformat, samples) VALUES (2, ?1, ?2)",
            rusqlite::params![SAMPLE_FMT_INT16, i16_bytes],
        )
        .unwrap();

        // Block 3: 200 int24 samples of 4_194_304 (~0.5) stored as i32 LE
        let i24_bytes: Vec<u8> = vec![4_194_304_i32; 200]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        conn.execute(
            "INSERT INTO sampleblocks (blockid, sampleformat, samples) VALUES (3, ?1, ?2)",
            rusqlite::params![SAMPLE_FMT_INT24, i24_bytes],
        )
        .unwrap();

        // Build Audacity 4 UTF-16LE binary XML (including AU4 FT_Blob attribute!)
        let mut w = TestBinXmlWriter::new_utf16();
        w.start_tag("project");
        w.attr_double("rate", 16_000.0);
        w.attr_blob("au4_meta", &[1, 2, 3, 4]);
        w.start_tag("wavetrack");
        w.attr_double("rate", 16_000.0);
        w.start_tag("waveclip");
        w.attr_double("offset", 0.0);
        w.start_tag("sequence");
        // Block 1 (400 samples), Silent block (100 samples), Block 2 (200), Block 3 (200) => 900 total
        w.start_tag("waveblock");
        w.attr_i64("start", 0);
        w.attr_i64("len", 400);
        w.attr_i64("blockid", 1);
        w.end_tag("waveblock");

        w.start_tag("waveblock");
        w.attr_i64("start", 400);
        w.attr_i64("len", 100);
        w.attr_i64("blockid", -100);
        w.end_tag("waveblock");

        w.start_tag("waveblock");
        w.attr_i64("start", 500);
        w.attr_i64("len", 200);
        w.attr_i64("blockid", 2);
        w.end_tag("waveblock");

        w.start_tag("waveblock");
        w.attr_i64("start", 700);
        w.attr_i64("len", 200);
        w.attr_i64("blockid", 3);
        w.end_tag("waveblock");

        w.end_tag("sequence");
        w.end_tag("waveclip");
        w.end_tag("wavetrack");
        w.end_tag("project");

        conn.execute(
            "INSERT INTO project (id, dict, doc) VALUES (1, ?1, ?2)",
            rusqlite::params![w.dict, w.doc],
        )
        .unwrap();
        drop(conn);

        assert!(is_audacity_project_file(&aup4_path));
        let decoded = decode_aup_project(&aup4_path).unwrap();
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.samples_f32.len(), 900);
        assert!((decoded.samples_f32[0] - 0.5).abs() < 1e-4);
        assert!((decoded.samples_f32[450] - 0.0).abs() < 1e-6); // silence block
        assert!((decoded.samples_f32[550] - 0.5).abs() < 1e-4); // int16 block
        assert!((decoded.samples_f32[750] - 0.5).abs() < 1e-4); // int24 block
    }

    #[test]
    fn test_decode_aup4_falls_back_to_project_history_and_raw_sampleblocks() {
        let dir = tempfile::tempdir().unwrap();
        let aup4_path = dir.path().join("recovery.aup4");
        let conn = Connection::open(&aup4_path).unwrap();
        create_aup4_schema(&conn);

        let f32_bytes: Vec<u8> = vec![0.25_f32; 320]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        conn.execute(
            "INSERT INTO sampleblocks (blockid, sampleformat, samples) VALUES (10, ?1, ?2)",
            rusqlite::params![SAMPLE_FMT_FLOAT, f32_bytes],
        )
        .unwrap();
        drop(conn);

        // No project/autosave/history rows -> gracefully recovers from raw sampleblocks
        let decoded = decode_aup_project(&aup4_path).unwrap();
        assert_eq!(decoded.samples_f32.len(), 320);
        assert!((decoded.samples_f32[10] - 0.25).abs() < 1e-6);
    }
}
