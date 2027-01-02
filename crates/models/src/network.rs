//! Reaction networks with mass-action rates, read from the `.net` files of BioNetGen.

use crate::{Bad, evaluate};
use bde::{OdeProblem, SparsityPattern};
use std::collections::HashMap;

/// Reaction `r` runs at `rate[r] * y[left[r]] * y[right[r]]`, where index `n` stands for the constant 1,
/// and changes the species `species[at[r]..at[r + 1]]` by `by` times that.
#[derive(Clone)]
pub struct Network {
    n: usize,
    start: Vec<f64>,
    rate: Vec<f64>,
    left: Vec<usize>,
    right: Vec<usize>,
    at: Vec<usize>,
    species: Vec<usize>,
    by: Vec<f64>,
    /// The Jacobian's pattern, and for each of `species` its entry in the columns `left` and `right`.
    pattern: SparsityPattern,
    in_left: Vec<usize>,
    in_right: Vec<usize>,
    /// The different rate constants, in the order in which they first occur.
    rates: Vec<f64>,
    /// The pattern of df/dp, with a column for each of `rates`, and for each of `species` its entry there.
    rate_pattern: SparsityPattern,
    in_rate: Vec<usize>,
    /// `y` with a 1 behind it.
    z: Vec<f64>,
}

/// The words of each line between `begin name` and `end name`, without comments.
fn part<'a>(text: &'a str, name: &str) -> Result<Vec<Vec<&'a str>>, Bad> {
    // Find the part in the text.
    let begin = format!("begin {name}\n");
    let (_, rest) = text.split_once(&begin).ok_or_else(|| Bad::part(name))?;
    let (inside, _) = rest.split_once(&format!("end {name}")).ok_or_else(|| Bad::part(name))?;
    // Split its lines into words.
    let words = |line: &'a str| line.split(' ').take_while(|w| !w.starts_with('#')).filter(|w| !w.is_empty()).collect();
    Ok(inside.lines().map(words).filter(|w: &Vec<_>| !w.is_empty()).collect())
}

/// Species numbers in `1,5`, from 0. `0` alone means no species.
fn numbers(list: &str) -> Result<Vec<usize>, Bad> {
    let mut v = vec![];
    for w in list.split(',') {
        let i: usize = w.parse().ok().ok_or_else(|| Bad::part("reactions"))?;
        if i > 0 {
            v.push(i - 1);
        }
    }
    Ok(v)
}

impl Network {
    pub fn read(text: &str) -> Result<Network, Bad> {
        // Parameters: formulas, which may use the names before them.
        let mut known = HashMap::new();
        for words in part(text, "parameters")? {
            if words.len() < 3 {
                return Err(Bad::part("parameters"));
            }
            let v = evaluate(&words[2..].join(" "), &known)?;
            known.insert(words[1].to_owned(), v);
        }
        // Species: their amounts at the start, and which of them never change.
        let mut start = vec![];
        let mut fixed = vec![];
        for words in part(text, "species")? {
            if words.len() < 3 {
                return Err(Bad::part("species"));
            }
            start.push(evaluate(words[words.len() - 1], &known)?);
            fixed.push(words[1].starts_with('$'));
        }
        let n = start.len();
        // Reactions: what is used, what is made, and how fast.
        let mut rate = vec![];
        let mut left = vec![];
        let mut right = vec![];
        let mut at = vec![0];
        let mut species = vec![];
        let mut by = vec![];
        for words in part(text, "reactions")? {
            if words.len() < 4 {
                return Err(Bad::part("reactions"));
            }
            let from = numbers(words[1])?;
            if from.len() > 2 {
                return Err(Bad::TooManyReactants { line: words.join(" ") });
            }
            // First the reactants, which are used up, then the products.
            let mut changes: Vec<(usize, f64)> = vec![];
            for (list, one) in [(&from, -1.0), (&numbers(words[2])?, 1.0)] {
                for &s in list {
                    if s >= n {
                        return Err(Bad::part("reactions"));
                    }
                    if fixed[s] {
                        continue;
                    }
                    // Add up the changes of the same species.
                    match changes.iter_mut().find(|c| c.0 == s) {
                        Some(c) => c.1 += one,
                        None => changes.push((s, one)),
                    }
                }
            }
            // A catalyst is used and made again: nothing changes.
            for (s, change) in changes {
                if change != 0.0 {
                    species.push(s);
                    by.push(change);
                }
            }
            // The rate constant and the reactants.
            at.push(species.len());
            rate.push(evaluate(words[3], &known)?);
            left.push(from.first().copied().unwrap_or(n));
            right.push(from.get(1).copied().unwrap_or(n));
        }

        // The pattern: a species that a reaction changes depends on its reactants.
        let mut columns: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
        for r in 0..rate.len() {
            for j in [left[r], right[r]] {
                if j < n {
                    columns[j].extend_from_slice(&species[at[r]..at[r + 1]]);
                }
            }
        }
        // Sort each column, and remove repeats.
        let mut pattern = SparsityPattern::empty(0);
        for mut column in columns {
            column.sort_unstable();
            column.dedup();
            pattern.rows.append(&mut column);
            pattern.starts.push(pattern.rows.len());
        }
        // Entry `rows.len()` takes what belongs to the constant.
        let mut in_left = vec![pattern.rows.len(); species.len()];
        let mut in_right = in_left.clone();
        for r in 0..rate.len() {
            for k in at[r]..at[r + 1] {
                if left[r] < n {
                    in_left[k] = find(&pattern, left[r], species[k]);
                }
                if right[r] < n {
                    in_right[k] = find(&pattern, right[r], species[k]);
                }
            }
        }
        let (rates, groups) = by_rate(&rate);
        let (rate_pattern, in_rate) = rate_pattern(n, &groups, &at, &species);
        let z = vec![1.0; n + 1];
        Ok(Network { n, start, rate, left, right, at, species, by, pattern, in_left, in_right, rates, rate_pattern, in_rate, z })
    }

    /// The amounts at the start.
    pub fn start(&self) -> Vec<f64> {
        self.start.clone()
    }
    pub fn reactions(&self) -> usize {
        self.rate.len()
    }
    /// The different rate constants. They are the parameters for sensitivities.
    pub fn rates(&self) -> Vec<f64> {
        self.rates.clone()
    }

    /// Puts the derivatives of all speeds by their first and by their second reactant in `out`, with the amounts in `z`.
    fn by_reactants(&self, out: &mut [f64]) {
        out.fill(0.0);
        let nz = out.len();
        for r in 0..self.rate.len() {
            let a = self.rate[r] * self.z[self.right[r]];
            let b = self.rate[r] * self.z[self.left[r]];
            for k in self.at[r]..self.at[r + 1] {
                let (e, g) = (self.in_left[k], self.in_right[k]);
                if e < nz {
                    out[e] += self.by[k] * a;
                }
                if g < nz {
                    out[g] += self.by[k] * b;
                }
            }
        }
    }
}

/// The different rate constants, and the reactions of each.
fn by_rate(rate: &[f64]) -> (Vec<f64>, Vec<Vec<usize>>) {
    let mut rates = vec![];
    let mut groups: Vec<Vec<usize>> = vec![];
    for (r, &k) in rate.iter().enumerate() {
        // Find the group with the same rate constant, or start a new one.
        match rates.iter().position(|&x| x == k) {
            Some(j) => groups[j].push(r),
            None => {
                rates.push(k);
                groups.push(vec![r]);
            }
        }
    }
    (rates, groups)
}

/// The pattern of df/dp for these groups of reactions, by columns, and where each change of a species goes in it.
fn rate_pattern(n: usize, groups: &[Vec<usize>], at: &[usize], species: &[usize]) -> (SparsityPattern, Vec<usize>) {
    let mut pattern = SparsityPattern::empty(0);
    let mut to = vec![0; species.len()];
    let mut where_is = vec![0; n];
    for group in groups {
        // Which species do the reactions with this rate constant change?
        let mut touched = vec![false; n];
        let changes = || group.iter().flat_map(|&r| at[r]..at[r + 1]);
        for k in changes() {
            touched[species[k]] = true;
        }
        // Each of them gets an entry.
        for i in 0..n {
            if touched[i] {
                where_is[i] = pattern.rows.len();
                pattern.rows.push(i);
            }
        }
        // Where each change goes.
        for k in changes() {
            to[k] = where_is[species[k]];
        }
        pattern.starts.push(pattern.rows.len());
    }
    (pattern, to)
}

/// The entry of `row` in column `j`, whose rows rise. It must be there.
fn find(g: &SparsityPattern, j: usize, row: usize) -> usize {
    let from = g.starts[j];
    from + g.rows[from..g.starts[j + 1]].partition_point(|&i| i < row)
}

impl OdeProblem for Network {
    fn n_states(&self) -> usize {
        self.n
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn jac_pattern(&self) -> SparsityPattern {
        self.pattern.clone()
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        // Copy the state, and start from zero.
        self.z[..self.n].copy_from_slice(&y[..self.n]);
        out[..self.n].fill(0.0);
        // Each reaction changes its species by its speed.
        for r in 0..self.rate.len() {
            let v = self.rate[r] * self.z[self.left[r]] * self.z[self.right[r]];
            for k in self.at[r]..self.at[r + 1] {
                out[self.species[k]] += self.by[k] * v;
            }
        }
    }
    fn jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.z[..self.n].copy_from_slice(&y[..self.n]);
        self.by_reactants(out);
        true
    }

    /// The speed `rate a b` of a reaction changes by `rate (ka b + a kb)` along `k`. Its derivatives go where those of the speed go.
    fn hessian_product_pattern(&self) -> SparsityPattern {
        self.jac_pattern()
    }
    fn hessian_product(&mut self, _t: f64, _y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        // The constant does not move.
        self.z[..self.n].copy_from_slice(&k[..self.n]);
        self.z[self.n] = 0.0;
        self.by_reactants(out);
        self.z[self.n] = 1.0;
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, _t: f64, y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        self.z[..self.n].copy_from_slice(&y[..self.n]);
        out.fill(0.0);
        for r in 0..self.rate.len() {
            let (a, b) = (self.left[r], self.right[r]);
            // The constant does not move.
            let ka = if a < self.n { k[a] } else { 0.0 };
            let kb = if b < self.n { k[b] } else { 0.0 };
            let v = ka * self.z[b] + self.z[a] * kb;
            for e in self.at[r]..self.at[r + 1] {
                out[self.in_rate[e]] += self.by[e] * v;
            }
        }
        true
    }

    fn n_params(&self) -> usize {
        self.rates.len()
    }
    fn param_scale(&self, j: usize) -> f64 {
        self.rates[j]
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        self.rate_pattern.clone()
    }
    fn param_jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.z[..self.n].copy_from_slice(&y[..self.n]);
        out.fill(0.0);
        // The speed of each reaction, by its rate constant.
        for r in 0..self.rate.len() {
            let v = self.z[self.left[r]] * self.z[self.right[r]];
            for k in self.at[r]..self.at[r + 1] {
                out[self.in_rate[k]] += self.by[k] * v;
            }
        }
        true
    }
}
