// Reads one MathML expression per line on stdin; prints braille (code from argv[1], default UEB) per line.
use std::io::{self, BufRead, Write};
use libmathcat::*;

fn main() {
    let code = std::env::args().nth(1).unwrap_or_else(|| "UEB".into());
    let dir = std::env::var("MATHCAT_RULES").unwrap_or_default();
    if let Err(e) = set_rules_dir(&dir) { eprintln!("rules: {}", errors_to_string(&e)); std::process::exit(1); }
    if let Err(e) = set_preference("BrailleCode", &code) { eprintln!("pref: {}", errors_to_string(&e)); std::process::exit(1); }
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() { continue; }
        let res = set_mathml(&line).and_then(|_| get_braille(""));
        match res {
            Ok(b) => writeln!(out, "{}", b).unwrap(),
            Err(e) => writeln!(out, "ERROR\t{}", errors_to_string(&e).replace('\n', " ")).unwrap(),
        }
    }
}
