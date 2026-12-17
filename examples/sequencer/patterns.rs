// sr1978drums - PE 1978 drum machine in Rust
// Copyright (c) 2026 Simone Pandolfi
// Rust port of py78drums - see README.md
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rhythm files: the JSON written by `py_wrapper/tools/convert_patterns.py`
//! from a py78drums pattern file.

use serde_json::Value;
use sr1978drums::machine::{Gates, Trigger};

/// One rhythm: the trigger lines active at each step (16th notes).
#[derive(Debug, Clone, PartialEq)]
pub struct Pattern {
    pub name: String,
    pub steps: Vec<Gates>,
}

/// Read the rhythms of a JSON pattern file, in file order.
pub fn load(path: &str) -> Result<Vec<Pattern>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    parse(&text).map_err(|e| format!("{path}: {e}"))
}

/// Parse the JSON text of a pattern file.
pub fn parse(text: &str) -> Result<Vec<Pattern>, String> {
    let root: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let list = root["patterns"].as_array().ok_or("no \"patterns\" array")?;
    let mut out = Vec::with_capacity(list.len());
    for p in list {
        let name = p["name"]
            .as_str()
            .ok_or("pattern without a name")?
            .to_string();
        let n = p["steps"]
            .as_u64()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("{name}: bad \"steps\""))? as usize;
        let voices = p["voices"]
            .as_object()
            .ok_or_else(|| format!("{name}: no \"voices\""))?;
        let mut steps = vec![[false; 9]; n];
        for (voice, seq) in voices {
            let t =
                Trigger::by_name(voice).ok_or_else(|| format!("{name}: unknown voice {voice}"))?;
            let seq = seq
                .as_array()
                .filter(|a| a.len() == n)
                .ok_or_else(|| format!("{name}/{voice}: {n} values expected"))?;
            for (k, v) in seq.iter().enumerate() {
                steps[k][t as usize] = match v.as_u64() {
                    Some(0) => false,
                    Some(1) => true,
                    _ => return Err(format!("{name}/{voice}: values must be 0 or 1")),
                };
            }
        }
        out.push(Pattern { name, steps });
    }
    if out.is_empty() {
        return Err("no rhythms".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/patterns/");

    #[test]
    fn pe78_file_loads() {
        let pats = load(&format!("{DIR}pe78.json")).unwrap();
        assert_eq!(pats.len(), 25);
        let rock = &pats[1];
        assert_eq!(
            (rock.name.as_str(), rock.steps.len()),
            ("Slow Rock Cymbal", 24)
        );
        assert!(rock.steps[0][Trigger::Bd as usize] && rock.steps[0][Trigger::Lc as usize]);
        assert!(rock.steps[6][Trigger::Sd as usize] && !rock.steps[6][Trigger::Bd as usize]);
    }

    #[test]
    fn bad_files_are_rejected() {
        let bad = [
            r#"{"patterns": []}"#,
            r#"{"patterns": [{"name": "x", "steps": 2, "voices": {"zz": [1,0]}}]}"#,
            r#"{"patterns": [{"name": "x", "steps": 2, "voices": {"bd": [1]}}]}"#,
            r#"{"patterns": [{"name": "x", "steps": 2, "voices": {"bd": [1,2]}}]}"#,
        ];
        for b in bad {
            assert!(parse(b).is_err(), "{b}");
        }
    }
}
