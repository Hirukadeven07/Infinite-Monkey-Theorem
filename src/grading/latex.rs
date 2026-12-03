//! LaTeX answers: normalization, then parsing into sets, tuples, relations and expressions.

use std::sync::LazyLock;

use regex::Regex;

use super::num::Num;

/// Inputs longer than this are compared as strings only.
pub const MAX_LEN: usize = 400;
const MAX_DEPTH: usize = 64;

// -- normalization ------------------------------------------------------------------------

static THOUSANDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$").unwrap());
static NEG_SPACE_THOUSANDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",\\!\s*").unwrap());
static IN_PREFIX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[A-Za-z]\s*\\in\s*").unwrap());
static CHOICE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\(([A-Z])\)$").unwrap());
static UNIT: LazyLock<Regex> = LazyLock::new(|| {
    let units = "cm|mm|km|m|in|inch|inches|ft|feet|foot|yd|yards?|miles?|meters?|metres?|centimeters?|\
                 kilometers?|units?|sq|square|cubic|degrees?|dollars?|cents?|hours?|hrs?|minutes?|mins?|\
                 seconds?|secs?|days?|weeks?|months?|years?|mph|pounds?|lbs?|ounces?|oz|grams?|kg|liters?|\
                 litres?|gallons?|cups?|people|persons?|students?|ways|times|calories|points|cents";
    Regex::new(&format!(r"^(.*\S)\s+(?:{units})(?:\^\d|\^\{{\d\}})?$")).unwrap()
});
const TEXT_CMDS: [&str; 9] =
    ["text", "textbf", "textit", "textnormal", "mathrm", "mathbf", "mathit", "mbox", "operatorname"];
// `\!` is a negative space (as in `10,\!080`), so it is removed rather than turned into a space.
const SPACING: [&str; 8] = [r"\,", r"\;", r"\:", r"\ ", r"\quad", r"\qquad", "~", r"\displaystyle"];

/// Replace `\cmd{X}` by `X` for the text-like commands, respecting nested braces.
fn unwrap_text(s: &str) -> String {
    let mut s = s.to_string();
    for cmd in TEXT_CMDS {
        let pat = format!("\\{cmd}{{");
        while let Some(at) = s.find(&pat) {
            let open = at + pat.len();
            let Some(close) = matching(&s, open - 1) else { break };
            s = format!("{}{}{}", &s[..at], &s[open..close], &s[close + 1..]);
        }
    }
    s
}

/// Index of the brace closing the `{` at `open`.
fn matching(s: &str, open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, b) in s.bytes().enumerate().skip(open) {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Canonical text of an answer: wrappers, spacing, units and decorations removed.
pub fn normalize(raw: &str) -> String {
    // Protect `\\` (matrix row breaks) from the `\ ` and `\,` spacing rules below.
    let mut s = unwrap_text(raw.trim()).replace(r"\\", "\u{0}");
    // `11,\! 111` is a thousands separator; `11, \! 111` is a list.
    s = NEG_SPACE_THOUSANDS.replace_all(&s, ",").into_owned();
    for (from, to) in [
        (r"\left.", ""),
        (r"\right.", ""),
        (r"\left", ""),
        (r"\right", ""),
        (r"\!", ""),
        (r"\dfrac", r"\frac"),
        (r"\tfrac", r"\frac"),
        (r"\cfrac", r"\frac"),
        (r"^{\circ}", ""),
        (r"^\circ", ""),
        (r"\circ", ""),
        (r"\degree", ""),
        ("°", ""),
        (r"\$", ""),
        ("$", ""),
        ("{,}", ","),
        (r"\%", "%"),
        (r"\dots", ""),
        (r"\ldots", ""),
    ] {
        s = s.replace(from, to);
    }
    for sp in SPACING {
        s = s.replace(sp, " ");
    }
    let mut s = s.trim().trim_end_matches('.').trim().to_string();
    s = IN_PREFIX.replace(&s, "").into_owned();
    while let Some(c) = UNIT.captures(&s) {
        s = c[1].to_string();
    }
    if THOUSANDS.is_match(&s) {
        s = s.replace(',', "");
    }
    if let Some(c) = CHOICE.captures(&s) {
        s = c[1].to_string();
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace('\u{0}', r"\\")
}

// -- answers ------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    Scalar(Expr),
    /// `(a, b)`, `[a, b)`, ...: ordered, brackets matter.
    Seq {
        open: char,
        close: char,
        items: Vec<Answer>,
    },
    /// `\{a, b\}` or a bare `a, b`: unordered.
    Set(Vec<Answer>),
    Union(Vec<Answer>),
    Matrix(Vec<Vec<Expr>>),
    Rel {
        op: RelOp,
        lhs: Expr,
        rhs: Expr,
    },
    /// `x = <tuple, set, matrix...>`: an assignment of something that isn't a single value.
    Assign {
        var: String,
        rhs: Box<Answer>,
    },
}

/// Find top-level occurrences of any of `pats` (outside brackets/braces).
fn top_level_splits(s: &str, pats: &[&str]) -> Vec<(usize, usize)> {
    let b = s.as_bytes();
    let mut out = vec![];
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        if s[i..].starts_with(r"\{") {
            depth += 1;
            i += 2;
            continue;
        }
        if s[i..].starts_with(r"\}") {
            depth -= 1;
            i += 2;
            continue;
        }
        match b[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            if let Some(p) = pats.iter().find(|p| s[i..].starts_with(**p)) {
                // `\le` must not match `\left`; `<` inside `\leq` etc. are handled by order.
                let end = i + p.len();
                let cmd_continues =
                    p.starts_with('\\') && s.as_bytes().get(end).is_some_and(|c| c.is_ascii_alphabetic());
                if !cmd_continues {
                    out.push((i, end));
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

fn split_at(s: &str, cuts: &[(usize, usize)]) -> Vec<String> {
    let mut parts = vec![];
    let mut start = 0;
    for &(a, b) in cuts {
        parts.push(s[start..a].trim().to_string());
        start = b;
    }
    parts.push(s[start..].trim().to_string());
    parts
}

/// The index of the bracket closing the one at 0, treating ( and [ alike (intervals mix them).
fn outer_close(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

pub fn parse_answer(s: &str) -> Option<Answer> {
    parse_answer_depth(s, 0)
}

fn parse_answer_depth(s: &str, depth: usize) -> Option<Answer> {
    let s = s.trim();
    if s.is_empty() || s.len() > MAX_LEN || depth > 8 {
        return None;
    }
    if let Some(m) = parse_matrix(s) {
        return Some(m);
    }
    let rels =
        top_level_splits(s, &[r"\leq", r"\geq", r"\neq", r"\le", r"\ge", r"\ne", "<=", ">=", "≤", "≥", "=", "<", ">"]);
    // `x = 1, y = 2` is a list of equations, not one chain.
    if rels.len() > 1 && !top_level_splits(s, &[","]).is_empty() {
        return Some(Answer::Set(items(s, depth)?));
    }
    if !rels.is_empty() {
        let ops: Vec<RelOp> = rels
            .iter()
            .map(|&(a, b)| match &s[a..b] {
                "=" => RelOp::Eq,
                r"\neq" | r"\ne" => RelOp::Ne,
                "<" => RelOp::Lt,
                ">" => RelOp::Gt,
                r"\leq" | r"\le" | "<=" | "≤" => RelOp::Le,
                _ => RelOp::Ge,
            })
            .collect();
        let parts = split_at(s, &rels);
        // A chain `a = b = c` reads as `a = c`; mixed chains are compared as text.
        if ops.iter().any(|o| *o != ops[0]) && ops.len() > 1 {
            return None;
        }
        let lhs = parse_expr(&parts[0])?;
        if let (RelOp::Eq, Expr::Var(var)) = (ops[0], &lhs) {
            let rhs = parse_answer_depth(parts.last()?, depth + 1)?;
            if !matches!(rhs, Answer::Scalar(_)) {
                return Some(Answer::Assign { var: var.clone(), rhs: Box::new(rhs) });
            }
        }
        let rhs = parse_expr(parts.last()?)?;
        return Some(Answer::Rel { op: ops[0], lhs, rhs });
    }
    let unions = top_level_splits(s, &[r"\cup"]);
    if !unions.is_empty() {
        let parts = split_at(s, &unions);
        return Some(Answer::Union(parts.iter().map(|p| parse_answer_depth(p, depth + 1)).collect::<Option<_>>()?));
    }
    if let Some(inner) = s.strip_prefix(r"\{").and_then(|r| r.strip_suffix(r"\}")) {
        if top_level_splits(inner, &[r"\}"]).is_empty() {
            return Some(Answer::Set(items(inner, depth)?));
        }
    }
    let first = s.chars().next()?;
    let last = s.chars().last()?;
    if matches!(first, '(' | '[') && matches!(last, ')' | ']') && outer_close(s) == Some(s.len() - 1) {
        let inner = &s[1..s.len() - 1];
        if !top_level_splits(inner, &[","]).is_empty() {
            return Some(Answer::Seq { open: first, close: last, items: items(inner, depth)? });
        }
    }
    if !top_level_splits(s, &[","]).is_empty() || !top_level_splits(s, &[r"\pm"]).is_empty() {
        return Some(Answer::Set(items(s, depth)?));
    }
    parse_expr(s).map(Answer::Scalar)
}

/// Comma-separated items; `a \pm b` stands for two items.
fn items(s: &str, depth: usize) -> Option<Vec<Answer>> {
    let mut out = vec![];
    for part in split_at(s, &top_level_splits(s, &[","])) {
        let pm = top_level_splits(&part, &[r"\pm", r"\mp"]);
        if pm.len() == 1 {
            let (a, b) = pm[0];
            let (x, y) = (part[..a].trim(), part[b..].trim());
            let x = if x.is_empty() { "0" } else { x };
            out.push(parse_answer_depth(&format!("{x}+({y})"), depth + 1)?);
            out.push(parse_answer_depth(&format!("{x}-({y})"), depth + 1)?);
        } else {
            out.push(parse_answer_depth(&part, depth + 1)?);
        }
    }
    Some(out)
}

fn parse_matrix(s: &str) -> Option<Answer> {
    let rest = s.strip_prefix(r"\begin{")?;
    let (env, body) = rest.split_once('}')?;
    if !env.ends_with("matrix") && env != "array" {
        return None;
    }
    let body = body.strip_suffix(&format!(r"\end{{{env}}}"))?;
    let body = if env == "array" { body.trim_start().strip_prefix('{')?.split_once('}')?.1 } else { body };
    let rows: Vec<Vec<Expr>> = body
        .split(r"\\")
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .map(|r| r.split('&').map(parse_expr).collect::<Option<Vec<_>>>())
        .collect::<Option<_>>()?;
    let width = rows.first()?.len();
    rows.iter().all(|r| r.len() == width).then_some(Answer::Matrix(rows))
}

// -- expressions --------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A number; `decimals` counts the decimal places written (`0.50` has 2, `3` has 0).
    Num {
        value: Num,
        decimals: u32,
    },
    Var(String),
    Pi,
    E,
    Infinity,
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Func(String, Box<Expr>),
    Log(Box<Expr>, Box<Expr>),
    Factorial(Box<Expr>),
    Percent(Box<Expr>),
    Binom(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(String),
    Letter(String),
    Cmd(String),
    Sym(char),
}

fn tokenize(s: &str) -> Option<Vec<Tok>> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let start = i;
            let mut seen_dot = false;
            while i < chars.len() && (chars[i].is_ascii_digit() || (chars[i] == '.' && !seen_dot)) {
                seen_dot |= chars[i] == '.';
                i += 1;
            }
            // "3." at the end of a number is a trailing dot, not a decimal point.
            let mut text: String = chars[start..i].iter().collect();
            if text.ends_with('.') {
                text.pop();
                i -= 1;
            }
            out.push(Tok::Num(text));
        } else if c == '\\' {
            let start = i + 1;
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            if i == start {
                // \{ \} \| and friends
                let sym = *chars.get(i)?;
                i += 1;
                out.push(Tok::Cmd(sym.to_string()));
            } else {
                out.push(Tok::Cmd(chars[start..i].iter().collect()));
            }
        } else if c.is_alphabetic() {
            out.push(Tok::Letter(c.to_string()));
            i += 1;
        } else if "+-*/^_(){}[]|!%'".contains(c) {
            out.push(Tok::Sym(c));
            i += 1;
        } else if c == '−' {
            out.push(Tok::Sym('-'));
            i += 1;
        } else {
            return None;
        }
    }
    Some(out)
}

const FUNCS: [&str; 16] = [
    "sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "ln", "exp",
    "sqrt", "abs",
];
const GREEK: [&str; 24] = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "varepsilon",
    "zeta",
    "eta",
    "theta",
    "vartheta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "varphi",
    "chi",
    "omega",
];

pub fn parse_expr(s: &str) -> Option<Expr> {
    let toks = tokenize(s)?;
    if toks.is_empty() {
        return None;
    }
    let mut p = Parser { toks, pos: 0, depth: 0 };
    let e = p.expr()?;
    (p.pos == p.toks.len()).then_some(e)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

fn bx(e: Expr) -> Box<Expr> {
    Box::new(e)
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(&Tok::Sym(c)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eat_cmd(&mut self, name: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Cmd(c)) if c == name) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn enter(&mut self) -> Option<()> {
        self.depth += 1;
        (self.depth <= MAX_DEPTH).then_some(())
    }

    fn expr(&mut self) -> Option<Expr> {
        self.enter()?;
        let mut lhs = self.term()?;
        loop {
            if self.eat('+') {
                lhs = Expr::Add(bx(lhs), bx(self.term()?));
            } else if self.eat('-') {
                lhs = Expr::Sub(bx(lhs), bx(self.term()?));
            } else {
                break;
            }
        }
        self.depth -= 1;
        Some(lhs)
    }

    fn starts_primary(&self) -> bool {
        match self.peek() {
            Some(Tok::Num(_)) | Some(Tok::Letter(_)) => true,
            Some(Tok::Sym(c)) => matches!(c, '(' | '{' | '['),
            Some(Tok::Cmd(c)) => !matches!(
                c.as_str(),
                "cdot" | "times" | "div" | "}" | "rfloor" | "rceil" | "pm" | "mp" | "cup" | "cap" | "|"
            ),
            None => false,
        }
    }

    fn term(&mut self) -> Option<Expr> {
        let mut lhs = self.unary()?;
        loop {
            if self.eat('*') || self.eat_cmd("cdot") || self.eat_cmd("times") {
                lhs = Expr::Mul(bx(lhs), bx(self.unary()?));
            } else if self.eat('/') || self.eat_cmd("div") {
                lhs = Expr::Div(bx(lhs), bx(self.unary()?));
            } else if self.starts_primary() {
                // Implicit multiplication: 2x, 3\sqrt{2}, (a)(b).
                lhs = Expr::Mul(bx(lhs), bx(self.power()?));
            } else {
                break;
            }
        }
        Some(lhs)
    }

    fn unary(&mut self) -> Option<Expr> {
        self.enter()?;
        let e = if self.eat('-') {
            Expr::Neg(bx(self.unary()?))
        } else if self.eat('+') {
            self.unary()?
        } else {
            self.power()?
        };
        self.depth -= 1;
        Some(e)
    }

    fn power(&mut self) -> Option<Expr> {
        let base = self.postfix()?;
        if self.eat('^') {
            let exp = self.script()?;
            let e = Expr::Pow(bx(base), bx(exp));
            return self.postfix_ops(e);
        }
        Some(base)
    }

    /// The argument of `^` or `_`: a braced group, or a single character / command.
    fn script(&mut self) -> Option<Expr> {
        self.enter()?;
        let e = match self.peek()? {
            Tok::Sym('{') => self.group('{', '}')?,
            Tok::Num(n) => {
                // In LaTeX `x^23` means x^2 * 3: only the first digit is the exponent.
                let n = n.clone();
                let first: String = n.chars().take(1).collect();
                if n.len() > 1 {
                    self.toks[self.pos] = Tok::Num(n[1..].to_string());
                } else {
                    self.pos += 1;
                }
                num_expr(&first)?
            }
            Tok::Sym('-') => {
                self.pos += 1;
                Expr::Neg(bx(self.script()?))
            }
            _ => self.primary()?,
        };
        self.depth -= 1;
        Some(e)
    }

    fn postfix(&mut self) -> Option<Expr> {
        let e = self.primary()?;
        self.postfix_ops(e)
    }

    fn postfix_ops(&mut self, mut e: Expr) -> Option<Expr> {
        loop {
            if self.eat('!') {
                e = Expr::Factorial(bx(e));
            } else if self.eat('%') {
                e = Expr::Percent(bx(e));
            } else {
                return Some(e);
            }
        }
    }

    fn group(&mut self, open: char, close: char) -> Option<Expr> {
        if !self.eat(open) {
            return None;
        }
        let e = self.expr()?;
        self.eat(close).then_some(e)
    }

    /// A braced group or a single token, for `\frac12` and `\sqrt2`.
    fn arg(&mut self) -> Option<Expr> {
        match self.peek()? {
            Tok::Sym('{') => self.group('{', '}'),
            Tok::Num(n) => {
                let n = n.clone();
                let first: String = n.chars().take(1).collect();
                if n.len() > 1 {
                    self.toks[self.pos] = Tok::Num(n[1..].to_string());
                } else {
                    self.pos += 1;
                }
                num_expr(&first)
            }
            _ => self.primary(),
        }
    }

    fn subscript_name(&mut self, mut name: String) -> Option<String> {
        if self.eat('_') {
            let sub = match self.next()? {
                Tok::Sym('{') => {
                    let mut s = String::new();
                    loop {
                        match self.next()? {
                            Tok::Sym('}') => break,
                            Tok::Num(n) | Tok::Letter(n) | Tok::Cmd(n) => s.push_str(&n),
                            Tok::Sym(c) => s.push(c),
                        }
                    }
                    s
                }
                Tok::Num(n) | Tok::Letter(n) | Tok::Cmd(n) => n,
                Tok::Sym(c) => c.to_string(),
            };
            name = format!("{name}_{sub}");
        }
        Some(name)
    }

    fn primary(&mut self) -> Option<Expr> {
        self.enter()?;
        let e = match self.next()? {
            Tok::Num(n) => {
                if self.peek() == Some(&Tok::Sym('_')) {
                    // A number in another base, e.g. 2516_8: compared by name only.
                    Expr::Var(self.subscript_name(n)?)
                } else {
                    num_expr(&n)?
                }
            }
            Tok::Letter(l) => {
                let name = self.subscript_name(l)?;
                if name == "e" {
                    Expr::E
                } else {
                    Expr::Var(name)
                }
            }
            Tok::Sym('(') => {
                let e = self.expr()?;
                self.eat(')').then_some(e)?
            }
            Tok::Sym('[') => {
                let e = self.expr()?;
                self.eat(']').then_some(e)?
            }
            Tok::Sym('{') => {
                let e = self.expr()?;
                self.eat('}').then_some(e)?
            }
            Tok::Sym('|') => {
                let e = self.expr()?;
                self.eat('|').then_some(Expr::Func("abs".into(), bx(e)))?
            }
            Tok::Cmd(c) => self.command(&c)?,
            Tok::Sym(_) => return None,
        };
        self.depth -= 1;
        Some(e)
    }

    fn command(&mut self, c: &str) -> Option<Expr> {
        Some(match c {
            "frac" => {
                let n = self.arg()?;
                let d = self.arg()?;
                Expr::Div(bx(n), bx(d))
            }
            "binom" | "dbinom" | "tbinom" => {
                let n = self.arg()?;
                let k = self.arg()?;
                Expr::Binom(bx(n), bx(k))
            }
            "sqrt" => {
                if self.eat('[') {
                    let k = self.expr()?;
                    if !self.eat(']') {
                        return None;
                    }
                    let x = self.arg()?;
                    Expr::Pow(bx(x), bx(Expr::Div(bx(num_expr("1")?), bx(k))))
                } else {
                    Expr::Func("sqrt".into(), bx(self.arg()?))
                }
            }
            "pi" => Expr::Pi,
            "infty" | "infin" => Expr::Infinity,
            "lfloor" => {
                let e = self.expr()?;
                self.eat_cmd("rfloor").then(|| Expr::Func("floor".into(), bx(e)))?
            }
            "lceil" => {
                let e = self.expr()?;
                self.eat_cmd("rceil").then(|| Expr::Func("ceil".into(), bx(e)))?
            }
            "|" => {
                let e = self.expr()?;
                self.eat_cmd("|").then(|| Expr::Func("abs".into(), bx(e)))?
            }
            "log" | "lg" => {
                let base = if self.eat('_') { Some(self.script()?) } else { None };
                let power = if self.eat('^') { Some(self.script()?) } else { None };
                let x = self.func_arg()?;
                let base = base.unwrap_or(Expr::E);
                let f = Expr::Log(bx(x), bx(base));
                match power {
                    Some(p) => Expr::Pow(bx(f), bx(p)),
                    None => f,
                }
            }
            f if FUNCS.contains(&f) => {
                let power = if self.eat('^') { Some(self.script()?) } else { None };
                let x = self.func_arg()?;
                let call = Expr::Func(f.to_string(), bx(x));
                match power {
                    // \sin^{-1} x is arcsin x; \sin^2 x is (\sin x)^2.
                    Some(Expr::Neg(one)) if *one == num_expr("1")? => Expr::Func(format!("arc{f}"), call.into_arg()),
                    Some(p) => Expr::Pow(bx(call), bx(p)),
                    None => call,
                }
            }
            g if GREEK.contains(&g) => Expr::Var(self.subscript_name(g.to_string())?),
            _ => return None,
        })
    }

    /// The argument of \sin, \log...: a parenthesized or braced group, or the next factor.
    fn func_arg(&mut self) -> Option<Expr> {
        match self.peek()? {
            Tok::Sym('(') => self.group('(', ')'),
            Tok::Sym('{') => self.group('{', '}'),
            _ => self.power(),
        }
    }
}

impl Expr {
    fn into_arg(self) -> Box<Expr> {
        match self {
            Expr::Func(_, a) => a,
            other => bx(other),
        }
    }
}

fn num_expr(s: &str) -> Option<Expr> {
    let decimals = s.split_once('.').map_or(0, |(_, f)| f.len().max(1) as u32);
    Some(Expr::Num { value: Num::parse_decimal(s)?, decimals })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_strips_decorations() {
        assert_eq!(normalize(r"\$18.90"), "18.90");
        assert_eq!(normalize(r"4\text{ inches}"), "4");
        assert_eq!(normalize(r"10,\!080"), "10080");
        assert_eq!(normalize(r"\text{(B)}"), "B");
        assert_eq!(normalize(r"90^\circ"), "90");
        assert_eq!(normalize(r"x \in [0, 1]"), "[0, 1]");
        assert_eq!(normalize(r"\left( 3, \frac{\pi}{2} \right)"), r"( 3, \frac{\pi}{2} )");
    }

    #[test]
    fn parses_structures() {
        assert!(matches!(parse_answer("(1, 2)"), Some(Answer::Seq { open: '(', close: ')', .. })));
        assert!(matches!(parse_answer(r"\{1, 2\}"), Some(Answer::Set(v)) if v.len() == 2));
        assert!(matches!(parse_answer(r"1 \pm \sqrt{19}"), Some(Answer::Set(v)) if v.len() == 2));
        assert!(matches!(parse_answer("y = 2x + 3"), Some(Answer::Rel { op: RelOp::Eq, .. })));
        assert!(matches!(parse_answer(r"(-\infty, 0) \cup (1, \infty)"), Some(Answer::Union(v)) if v.len() == 2));
        assert!(matches!(
            parse_answer(r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}"),
            Some(Answer::Matrix(r)) if r.len() == 2 && r[0].len() == 2
        ));
    }

    #[test]
    fn parses_expressions() {
        for s in [r"\frac12", r"2\sqrt{2}", r"\sqrt[3]{8}", r"x^2+2x+1", r"\sin^2 x", r"\log_2 8", "6!", "50%", ".35"] {
            assert!(parse_expr(s).is_some(), "{s}");
        }
        assert!(parse_expr(r"\frac{{{").is_none());
    }
}
