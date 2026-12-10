//! Forgiving CSS color parsing shared by `moda-text` and `moda-scene` blending.
//!
//! Notable parsing rules:
//! - all 148 CSS Color Module 4 named colors parse here;
//! - `transparent` → `(0, 0, 0, 0)`;
//! - `rgb()` / `rgba()` require a lowercase prefix, integer RGB components (`\d+`, 0-255),
//!   and `[\d.]+` prefix-parsed decimal alpha (0-1); out-of-range rejects;
//! - hex strips at most one `#` and uses ECMAScript `parseInt(s, 16)` prefix parsing
//!   (`"#1g2733"` parses r from `"1g"` → 1; empty prefix → `None`);
//! - bare hex without `#` is accepted when it matches `^[0-9a-f]{3|4|6|8}$` (and also falls
//!   through to `hex_to_rgba` on the lowercased input);
//! - `hsl()` / `hsla()` accept comma and modern space/slash syntax, clamp `s`/`l` to 0-100,
//!   wrap hue mod 360, and clamp alpha to 0-1.

/// Parse the leading base-16 digit prefix of `s` (ECMAScript `parseInt(s, 16)` semantics;
/// callers pass 1- or 2-char substrings).
fn js_parse_int_16(s: &str) -> Option<u32> {
    let mut val: Option<u32> = None;
    for c in s.chars() {
        let Some(d) = c.to_digit(16) else { break };
        val = Some(val.unwrap_or(0).saturating_mul(16).saturating_add(d));
    }
    val
}

/// Parse 3-, 4-, 6-, or 8-digit hex into `(r, g, b, a)` (`r,g,b` in 0-255, `a` in 0-1).
pub fn hex_to_rgba(hex: &str) -> Option<(f64, f64, f64, f64)> {
    if hex.is_empty() {
        return None;
    }
    // Strip only the first '#' occurrence.
    let clean = hex.replacen('#', "", 1);
    let chars: Vec<char> = clean.chars().collect();
    let two = |a: char, b: char| js_parse_int_16(&format!("{a}{b}")).map(|v| v as f64);
    let dup = |c: char| js_parse_int_16(&format!("{c}{c}")).map(|v| v as f64);
    let (r, g, b, a) = match chars.len() {
        3 => (dup(chars[0]), dup(chars[1]), dup(chars[2]), Some(1.0)),
        4 => (
            dup(chars[0]),
            dup(chars[1]),
            dup(chars[2]),
            dup(chars[3]).map(|v| v / 255.0),
        ),
        6 => (
            two(chars[0], chars[1]),
            two(chars[2], chars[3]),
            two(chars[4], chars[5]),
            Some(1.0),
        ),
        8 => (
            two(chars[0], chars[1]),
            two(chars[2], chars[3]),
            two(chars[4], chars[5]),
            two(chars[6], chars[7]).map(|v| v / 255.0),
        ),
        _ => return None,
    };
    // `isNaN(...)` validation — None ⇔ NaN.
    Some((r?, g?, b?, a?))
}

/// Parse lowercase `rgb(r, g, b)` or `rgba(r, g, b, a)` with integer RGB (0-255) and `[\d.]+` alpha (0-1).
pub fn parse_rgba_color(s: &str) -> Option<(f64, f64, f64, f64)> {
    let t = s.trim();
    let lower = t.to_lowercase();
    let rest = lower
        .strip_prefix("rgba")
        .or_else(|| lower.strip_prefix("rgb"))?;
    // ^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*([\d.]+))?\s*\)$
    // Prefixes are lowercase-only against the trimmed original string.
    if !(t.starts_with("rgb") || t.starts_with("rgba")) {
        return None;
    }
    let rest = rest.strip_prefix('(')?;
    let rest = rest.strip_suffix(')')?;
    let parts: Vec<&str> = rest.split(',').collect();
    if parts.len() != 3 && parts.len() != 4 {
        return None;
    }
    let int_part = |p: &str| -> Option<f64> {
        let p = p.trim();
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        p.parse::<f64>().ok()
    };
    let r = int_part(parts[0])?;
    let g = int_part(parts[1])?;
    let b = int_part(parts[2])?;
    let a = if parts.len() == 4 {
        let p = parts[3].trim();
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit() || c == '.') {
            return None;
        }
        // Prefix float parse over [\d.]+ (e.g. "1.2.3" parses to 1.2).
        js_parse_float(p)?
    } else {
        1.0
    };
    if !(0.0..=255.0).contains(&r) || !(0.0..=255.0).contains(&g) || !(0.0..=255.0).contains(&b) {
        return None;
    }
    if !(0.0..=1.0).contains(&a) {
        return None;
    }
    Some((r, g, b, a))
}

/// Parse the longest valid unsigned decimal prefix over a `[\d.]+` capture (stops at a second `.`).
fn js_parse_float(s: &str) -> Option<f64> {
    let mut end = 0;
    let mut seen_dot = false;
    let mut seen_digit = false;
    for (i, c) in s.char_indices() {
        if c.is_ascii_digit() {
            seen_digit = true;
            end = i + 1;
        } else if c == '.' && !seen_dot {
            seen_dot = true;
            end = i + 1;
        } else {
            break;
        }
    }
    if !seen_digit {
        return None;
    }
    s[..end]
        .trim_end_matches('.')
        .parse::<f64>()
        .ok()
        .or(Some(0.0))
}

/// Convert standard CSS HSL to RGB (0-255).
fn hsl_to_rgb(h: f64, s: f64, l: f64) -> (f64, f64, f64) {
    let s = s / 100.0;
    let l = l / 100.0;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r1, g1, b1) = match hp as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c / 2.0;
    (
        ((r1 + m) * 255.0).round(),
        ((g1 + m) * 255.0).round(),
        ((b1 + m) * 255.0).round(),
    )
}

/// Parse CSS `hsl()` / `hsla()` strings in both comma-separated and modern space/slash syntax.
pub fn parse_hsl_string(s: &str) -> Option<(f64, f64, f64, f64)> {
    let t = s.trim();
    let lower = t.to_lowercase();
    let body = lower
        .strip_prefix("hsla")
        .or_else(|| lower.strip_prefix("hsl"))?;
    let body = body.trim().strip_prefix('(')?.strip_suffix(')')?;
    let parse_num = |p: &str| -> Option<f64> {
        let p = p
            .trim()
            .trim_end_matches("deg")
            .trim_end_matches('%')
            .trim();
        p.parse::<f64>().ok()
    };
    let (h, sat, light, alpha, alpha_pct) = if body.contains(',') {
        let parts: Vec<&str> = body.split(',').collect();
        if parts.len() != 3 && parts.len() != 4 {
            return None;
        }
        let a_raw = parts.get(3).map(|p| p.trim().to_string());
        let pct = a_raw.as_deref().map(|p| p.ends_with('%')).unwrap_or(false);
        (
            parse_num(parts[0])?,
            parse_num(parts[1])?,
            parse_num(parts[2])?,
            match a_raw {
                Some(p) => parse_num(&p)?,
                None => 1.0,
            },
            pct,
        )
    } else {
        let (main, a_part) = match body.split_once('/') {
            Some((m, a)) => (m, Some(a)),
            None => (body, None),
        };
        let parts: Vec<&str> = main.split_whitespace().collect();
        if parts.len() != 3 {
            return None;
        }
        let pct = a_part.map(|p| p.trim().ends_with('%')).unwrap_or(false);
        (
            parse_num(parts[0])?,
            parse_num(parts[1])?,
            parse_num(parts[2])?,
            match a_part {
                Some(p) => parse_num(p)?,
                None => 1.0,
            },
            pct,
        )
    };
    if !h.is_finite() || !sat.is_finite() || !light.is_finite() || !alpha.is_finite() {
        return None;
    }
    let a = if alpha_pct { alpha / 100.0 } else { alpha };
    let s_c = sat.clamp(0.0, 100.0);
    let l_c = light.clamp(0.0, 100.0);
    let h_w = ((h % 360.0) + 360.0) % 360.0;
    let (r, g, b) = hsl_to_rgb(h_w, s_c, l_c);
    Some((r, g, b, a.clamp(0.0, 1.0)))
}

/// CSS Color Module 4 named colors.
pub fn named_color(name: &str) -> Option<&'static str> {
    Some(match name {
        "black" => "#000000",
        "silver" => "#c0c0c0",
        "gray" => "#808080",
        "white" => "#ffffff",
        "maroon" => "#800000",
        "red" => "#ff0000",
        "purple" => "#800080",
        "fuchsia" => "#ff00ff",
        "green" => "#008000",
        "lime" => "#00ff00",
        "olive" => "#808000",
        "yellow" => "#ffff00",
        "navy" => "#000080",
        "blue" => "#0000ff",
        "teal" => "#008080",
        "aqua" => "#00ffff",
        "aliceblue" => "#f0f8ff",
        "antiquewhite" => "#faebd7",
        "aquamarine" => "#7fffd4",
        "azure" => "#f0ffff",
        "beige" => "#f5f5dc",
        "bisque" => "#ffe4c4",
        "blanchedalmond" => "#ffebcd",
        "blueviolet" => "#8a2be2",
        "brown" => "#a52a2a",
        "burlywood" => "#deb887",
        "cadetblue" => "#5f9ea0",
        "chartreuse" => "#7fff00",
        "chocolate" => "#d2691e",
        "coral" => "#ff7f50",
        "cornflowerblue" => "#6495ed",
        "cornsilk" => "#fff8dc",
        "crimson" => "#dc143c",
        "cyan" => "#00ffff",
        "darkblue" => "#00008b",
        "darkcyan" => "#008b8b",
        "darkgoldenrod" => "#b8860b",
        "darkgray" => "#a9a9a9",
        "darkgrey" => "#a9a9a9",
        "darkgreen" => "#006400",
        "darkkhaki" => "#bdb76b",
        "darkmagenta" => "#8b008b",
        "darkolivegreen" => "#556b2f",
        "darkorange" => "#ff8c00",
        "darkorchid" => "#9932cc",
        "darkred" => "#8b0000",
        "darksalmon" => "#e9967a",
        "darkseagreen" => "#8fbc8f",
        "darkslateblue" => "#483d8b",
        "darkslategray" => "#2f4f4f",
        "darkslategrey" => "#2f4f4f",
        "darkturquoise" => "#00ced1",
        "darkviolet" => "#9400d3",
        "deeppink" => "#ff1493",
        "deepskyblue" => "#00bfff",
        "dimgray" => "#696969",
        "dimgrey" => "#696969",
        "dodgerblue" => "#1e90ff",
        "firebrick" => "#b22222",
        "floralwhite" => "#fffaf0",
        "forestgreen" => "#228b22",
        "gainsboro" => "#dcdcdc",
        "ghostwhite" => "#f8f8ff",
        "gold" => "#ffd700",
        "goldenrod" => "#daa520",
        "greenyellow" => "#adff2f",
        "grey" => "#808080",
        "honeydew" => "#f0fff0",
        "hotpink" => "#ff69b4",
        "indianred" => "#cd5c5c",
        "indigo" => "#4b0082",
        "ivory" => "#fffff0",
        "khaki" => "#f0e68c",
        "lavender" => "#e6e6fa",
        "lavenderblush" => "#fff0f5",
        "lawngreen" => "#7cfc00",
        "lemonchiffon" => "#fffacd",
        "lightblue" => "#add8e6",
        "lightcoral" => "#f08080",
        "lightcyan" => "#e0ffff",
        "lightgoldenrodyellow" => "#fafad2",
        "lightgray" => "#d3d3d3",
        "lightgrey" => "#d3d3d3",
        "lightgreen" => "#90ee90",
        "lightpink" => "#ffb6c1",
        "lightsalmon" => "#ffa07a",
        "lightseagreen" => "#20b2aa",
        "lightskyblue" => "#87cefa",
        "lightslategray" => "#778899",
        "lightslategrey" => "#778899",
        "lightsteelblue" => "#b0c4de",
        "lightyellow" => "#ffffe0",
        "limegreen" => "#32cd32",
        "linen" => "#faf0e6",
        "magenta" => "#ff00ff",
        "mediumaquamarine" => "#66cdaa",
        "mediumblue" => "#0000cd",
        "mediumorchid" => "#ba55d3",
        "mediumpurple" => "#9370db",
        "mediumseagreen" => "#3cb371",
        "mediumslateblue" => "#7b68ee",
        "mediumspringgreen" => "#00fa9a",
        "mediumturquoise" => "#48d1cc",
        "mediumvioletred" => "#c71585",
        "midnightblue" => "#191970",
        "mintcream" => "#f5fffa",
        "mistyrose" => "#ffe4e1",
        "moccasin" => "#ffe4b5",
        "navajowhite" => "#ffdead",
        "oldlace" => "#fdf5e6",
        "olivedrab" => "#6b8e23",
        "orange" => "#ffa500",
        "orangered" => "#ff4500",
        "orchid" => "#da70d6",
        "palegoldenrod" => "#eee8aa",
        "palegreen" => "#98fb98",
        "paleturquoise" => "#afeeee",
        "palevioletred" => "#db7093",
        "papayawhip" => "#ffefd5",
        "peachpuff" => "#ffdab9",
        "peru" => "#cd853f",
        "pink" => "#ffc0cb",
        "plum" => "#dda0dd",
        "powderblue" => "#b0e0e6",
        "rosybrown" => "#bc8f8f",
        "royalblue" => "#4169e1",
        "saddlebrown" => "#8b4513",
        "salmon" => "#fa8072",
        "sandybrown" => "#f4a460",
        "seagreen" => "#2e8b57",
        "seashell" => "#fff5ee",
        "sienna" => "#a0522d",
        "skyblue" => "#87ceeb",
        "slateblue" => "#6a5acd",
        "slategray" => "#708090",
        "slategrey" => "#708090",
        "snow" => "#fffafa",
        "springgreen" => "#00ff7f",
        "steelblue" => "#4682b4",
        "tan" => "#d2b48c",
        "thistle" => "#d8bfd8",
        "tomato" => "#ff6347",
        "turquoise" => "#40e0d0",
        "violet" => "#ee82ee",
        "wheat" => "#f5deb3",
        "whitesmoke" => "#f5f5f5",
        "yellowgreen" => "#9acd32",
        "rebeccapurple" => "#663399",
        _ => return None,
    })
}

/// Forgiving CSS color parse collapsed to its numeric `(r, g, b, a)` result:
/// `r, g, b` in 0-255 (integers or rounded) and `a` in 0-1.
pub fn parse_color_input(input: &str) -> Option<(f64, f64, f64, f64)> {
    if input.is_empty() {
        return None;
    }
    let clean = input.trim().to_lowercase();
    if clean == "transparent" {
        return Some((0.0, 0.0, 0.0, 0.0));
    }
    if let Some(hex) = named_color(&clean) {
        if let Some(rgba) = hex_to_rgba(hex) {
            return Some(rgba);
        }
    }
    // already rgb()/rgba()? (matched against the ORIGINAL input)
    if let Some(rgba) = parse_rgba_color(input) {
        return Some(rgba);
    }
    // bare hex without '#'
    let hex_input = if matches!(clean.len(), 3 | 4 | 6 | 8)
        && clean.chars().all(|c| c.is_ascii_hexdigit())
    {
        format!("#{clean}")
    } else {
        clean
    };
    if let Some(rgba) = hex_to_rgba(&hex_input) {
        return Some(rgba);
    }
    if let Some(rgba) = parse_hsl_string(input) {
        return Some(rgba);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_and_transparent_colors() {
        assert_eq!(parse_color_input("rebeccapurple"), Some((102.0, 51.0, 153.0, 1.0)));
        assert_eq!(parse_color_input("  Coral "), Some((255.0, 127.0, 80.0, 1.0)));
        assert_eq!(parse_color_input("TRANSPARENT"), Some((0.0, 0.0, 0.0, 0.0)));
        assert_eq!(named_color("rebeccapurple"), Some("#663399"));
        assert_eq!(named_color("notacolor"), None);
    }

    #[test]
    fn hex_and_malformed_hex_prefixes() {
        assert_eq!(parse_color_input("#1d2733"), Some((29.0, 39.0, 51.0, 1.0)));
        assert_eq!(parse_color_input("ff0000"), Some((255.0, 0.0, 0.0, 1.0)));
        // Prefix hex parsing stops at the first non-hex char ("1g" -> 1).
        assert_eq!(parse_color_input("#1g2733"), Some((1.0, 39.0, 51.0, 1.0)));
        assert_eq!(parse_color_input("1g2733"), Some((1.0, 39.0, 51.0, 1.0)));
        // Empty hex prefix rejects.
        assert_eq!(parse_color_input("#g12733"), None);
        // Double '#' leaves second '#' in the first channel ("#1" has empty hex prefix).
        assert_eq!(parse_color_input("##ff000"), None);
        // 4- and 8-digit hex with alpha.
        let (r, g, b, a) = parse_color_input("#f008").unwrap();
        assert_eq!((r, g, b), (255.0, 0.0, 0.0));
        assert!((a - 0x88 as f64 / 255.0).abs() < 1e-12);
    }

    #[test]
    fn rgb_and_out_of_range_values() {
        assert_eq!(parse_color_input("rgb(0, 128, 255)"), Some((0.0, 128.0, 255.0, 1.0)));
        assert_eq!(parse_color_input("rgba(255, 0, 0, 0.5)"), Some((255.0, 0.0, 0.0, 0.5)));
        // Prefix float alpha: "0.2.3" -> 0.2, "1.2.3" -> 1.2 (out of range -> None).
        assert_eq!(parse_color_input("rgba(10, 20, 30, 0.2.3)"), Some((10.0, 20.0, 30.0, 0.2)));
        assert_eq!(parse_color_input("rgba(10, 20, 30, 1.2.3)"), None);
        // Out-of-range channels, floats, negatives, and uppercase prefix reject.
        assert_eq!(parse_color_input("rgb(256, 0, 0)"), None);
        assert_eq!(parse_color_input("rgb(0, 300, 0)"), None);
        assert_eq!(parse_color_input("rgba(0, 0, 0, 1.5)"), None);
        assert_eq!(parse_color_input("rgb(-1, 0, 0)"), None);
        assert_eq!(parse_color_input("rgb(1.5, 0, 0)"), None);
        assert_eq!(parse_color_input("RGB(255, 0, 0)"), None);
    }

    #[test]
    fn hsl_wrapped_hues_and_clamping() {
        assert_eq!(parse_color_input("hsl(0, 100%, 50%)"), Some((255.0, 0.0, 0.0, 1.0)));
        assert_eq!(parse_color_input("hsl(360, 100%, 50%)"), Some((255.0, 0.0, 0.0, 1.0)));
        assert_eq!(parse_color_input("hsl(-120, 100%, 50%)"), Some((0.0, 0.0, 255.0, 1.0)));
        assert_eq!(parse_color_input("hsl(480deg, 100%, 50%)"), Some((0.0, 255.0, 0.0, 1.0)));
        assert_eq!(parse_color_input("HSL(720 150% 50% / 150%)"), Some((255.0, 0.0, 0.0, 1.0)));
        assert_eq!(parse_color_input("hsla(-240, 100%, 50%, 50%)"), Some((0.0, 255.0, 0.0, 0.5)));
    }
}
