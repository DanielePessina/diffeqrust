//! Values of formulas such as `2*kp1/(km1 + 3)^2`, as they appear in network files.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Bad {
    /// A formula that makes no sense, or uses a name that is not known.
    Formula { text: String },
    /// A network file without this part, or with a line in it that cannot be read.
    Part { name: String },
    /// A reaction with more than two reactants.
    TooManyReactants { line: String },
}

impl Bad {
    pub(crate) fn part(name: &str) -> Bad {
        Bad::Part { name: name.to_owned() }
    }
}

impl fmt::Display for Bad {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Bad::Formula { text } => write!(f, "cannot read the formula `{text}`"),
            Bad::Part { name } => write!(f, "the part `{name}` is missing, or has a line that cannot be read"),
            Bad::TooManyReactants { line } => write!(f, "a reaction with more than two reactants: `{line}`"),
        }
    }
}

impl Error for Bad {}

/// The value of a formula, with `known` for the names in it.
pub fn evaluate(text: &str, known: &HashMap<String, f64>) -> Result<f64, Bad> {
    let mut r = Reader { text, known, at: 0 };
    let v = r.sum()?;
    if r.peek().is_some() { Err(r.bad()) } else { Ok(v) }
}

/// Reads `text` from the left. It has read what is before `at`.
struct Reader<'a> {
    text: &'a str,
    known: &'a HashMap<String, f64>,
    at: usize,
}

impl Reader<'_> {
    fn bad(&self) -> Bad {
        Bad::Formula { text: self.text.to_owned() }
    }

    fn byte(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    /// Skips spaces, then looks at the next character. None is the end.
    fn peek(&mut self) -> Option<u8> {
        while self.byte() == Some(b' ') {
            self.at += 1;
        }
        self.byte()
    }

    fn takes(&mut self, c: u8) -> bool {
        let found = self.peek() == Some(c);
        self.at += usize::from(found);
        found
    }

    fn sum(&mut self) -> Result<f64, Bad> {
        let mut v = self.product()?;
        loop {
            if self.takes(b'+') {
                v += self.product()?;
            } else if self.takes(b'-') {
                v -= self.product()?;
            } else {
                return Ok(v);
            }
        }
    }

    fn product(&mut self) -> Result<f64, Bad> {
        let mut v = self.signed()?;
        loop {
            if self.takes(b'*') {
                v *= self.signed()?;
            } else if self.takes(b'/') {
                v /= self.signed()?;
            } else {
                return Ok(v);
            }
        }
    }

    /// `-x^2` is `-(x^2)`.
    fn signed(&mut self) -> Result<f64, Bad> {
        if self.takes(b'-') {
            return Ok(-self.signed()?);
        }
        if self.takes(b'+') {
            return self.signed();
        }
        let v = self.single()?;
        if self.takes(b'^') { Ok(v.powf(self.signed()?)) } else { Ok(v) }
    }

    fn single(&mut self) -> Result<f64, Bad> {
        if self.takes(b'(') {
            return self.bracket();
        }
        match self.peek() {
            Some(b'0'..=b'9' | b'.') => self.number(),
            Some(b'A'..=b'Z' | b'a'..=b'z' | b'_') => self.name(),
            _ => Err(self.bad()),
        }
    }

    /// A formula in brackets, after the first bracket.
    fn bracket(&mut self) -> Result<f64, Bad> {
        let v = self.sum()?;
        if self.takes(b')') { Ok(v) } else { Err(self.bad()) }
    }

    /// A number, such as 1.5e-3.
    fn number(&mut self) -> Result<f64, Bad> {
        let from = self.at;
        let mut exponent = false;
        while let Some(c) = self.byte() {
            // A sign belongs to the number only right after the `e`.
            if !(matches!(c, b'0'..=b'9' | b'.' | b'e' | b'E') || exponent && matches!(c, b'+' | b'-')) {
                break;
            }
            exponent = matches!(c, b'e' | b'E');
            self.at += 1;
        }
        self.text[from..self.at].parse().ok().ok_or_else(|| self.bad())
    }

    /// The name of a function, if a bracket follows. Otherwise it has a known value.
    fn name(&mut self) -> Result<f64, Bad> {
        let from = self.at;
        while self.byte().is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_') {
            self.at += 1;
        }
        let name = &self.text[from..self.at];
        if !self.takes(b'(') {
            return self.known.get(name).copied().ok_or_else(|| self.bad());
        }
        let v = self.bracket()?;
        match name {
            "exp" => Ok(v.exp()),
            "ln" | "log" => Ok(v.ln()),
            "sqrt" => Ok(v.sqrt()),
            _ => Err(self.bad()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formulas() {
        let known = HashMap::from([("k_1".to_owned(), 4.0)]);
        assert_eq!(evaluate("2*k_1/(1 + 3)^2", &known), Ok(0.5));
        assert_eq!(evaluate("-k_1^2 - 1.5e-1*2", &known), Ok(-16.3));
        assert_eq!(evaluate("exp(0) + sqrt(k_1)", &known), Ok(3.0));
        for bad in ["k_2", "1 +", "(1", "1 2", ""] {
            assert_eq!(evaluate(bad, &known), Err(Bad::Formula { text: bad.to_owned() }));
        }
    }
}
