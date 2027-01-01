//! An order of elimination by nested dissection: a few columns, the separator, cut the graph in two
//! parts. They go last, and each part is cut again. Eliminating one part never touches the other.
//!
//! A. George, SIAM Journal on Numerical Analysis 10 (1973), 345. The separators are found on several
//! levels, as in G. Karypis and V. Kumar, SIAM Journal on Scientific Computing 20 (1998), 359: shrink
//! the graph by joining pairs of vertices, cut the small graph, and improve the cut on the way back.

use crate::order::{eliminate_smallest, minimum_degree, neighbours};
use crate::plan::{NONE, counts, inverse, tree, upper};
use crate::rng::Rng;
use std::collections::BinaryHeap;
use std::collections::binary_heap::PeekMut;

/// Parts of at most this many columns are not cut again.
const SMALL: usize = 100;

/// The graph is shrunk to about this many vertices.
const COARSE: usize = 40;

/// Cuts of the small graph to choose from.
const TRIES: usize = 4;

/// Times the whole graph is cut to choose the best; its parts half as often, and so on.
const CUTS: usize = 8;

/// Moves in a row without a better cut before giving up.
const PATIENCE: usize = 50;

/// Parts may differ by this share of the whole. Much freedom here gives smaller separators.
const UNEVEN: f64 = 0.5;

/// The third side of a cut, next to 0 and 1.
const SEPARATOR: usize = 2;

/// The neighbours of `v` are `near[at[v]..at[v + 1]]`. `size[v]` is the number of columns that `v` stands
/// for, and `link[e]` the number of entries of the matrix behind edge `e`.
struct Graph {
    at: Vec<usize>,
    near: Vec<usize>,
    link: Vec<usize>,
    size: Vec<usize>,
}

impl Graph {
    fn len(&self) -> usize {
        self.size.len()
    }

    fn weight(&self) -> usize {
        self.size.iter().sum()
    }

    /// The neighbours of `v`.
    fn around(&self, v: usize) -> &[usize] {
        &self.near[self.at[v]..self.at[v + 1]]
    }

    /// The neighbours of `v`, each with the number of entries behind its edge.
    fn edges(&self, v: usize) -> impl Iterator<Item = (usize, usize)> {
        let edges = self.at[v]..self.at[v + 1];
        self.near[edges.clone()].iter().copied().zip(self.link[edges].iter().copied())
    }

    /// Joins the vertices with the same `to`, which numbers the new vertices from 0 to `count - 1`.
    fn joined(&self, to: &[usize], count: usize) -> Graph {
        let n = self.len();
        let edges = self.near.len();
        let mut small = Graph { at: vec![0], near: Vec::with_capacity(edges), link: Vec::with_capacity(edges), size: vec![0; count] };
        // The members of each new vertex, as a list.
        let mut head = vec![NONE; count];
        let mut next = vec![NONE; n];
        for v in 0..n {
            small.size[to[v]] += self.size[v];
            next[v] = head[to[v]];
            head[to[v]] = v;
        }
        // Where the edge from `c` to another new vertex is, if it is there already.
        let mut edge = vec![NONE; count];
        // Collect the edges of the members, and add up those to the same vertex.
        for c in 0..count {
            let begin = small.near.len();
            let mut v = head[c];
            while v != NONE {
                for (u, link) in self.edges(v) {
                    let d = to[u];
                    if d == c {
                        continue;
                    }
                    if edge[d] != NONE && edge[d] >= begin {
                        small.link[edge[d]] += link;
                    } else {
                        edge[d] = small.near.len();
                        small.near.push(d);
                        small.link.push(link);
                    }
                }
                v = next[v];
            }
            small.at.push(small.near.len());
        }
        small
    }

    /// The vertices with `side[v] == s` and the edges between them, and their names.
    fn part(&self, side: &[usize], s: usize, names: &[usize]) -> (Graph, Vec<usize>) {
        // Number the vertices that are kept.
        let mut place = vec![NONE; self.len()];
        let kept: Vec<usize> = (0..self.len()).filter(|&v| side[v] == s).collect();
        for (k, &v) in kept.iter().enumerate() {
            place[v] = k;
        }
        // Copy the edges between them.
        let mut part = Graph { at: vec![0], near: Vec::new(), link: Vec::new(), size: kept.iter().map(|&v| self.size[v]).collect() };
        for &v in &kept {
            for (u, link) in self.edges(v) {
                if place[u] != NONE {
                    part.near.push(place[u]);
                    part.link.push(link);
                }
            }
            part.at.push(part.near.len());
        }
        (part, kept.iter().map(|&v| names[v]).collect())
    }
}

/// Numbers the columns so that those with the same neighbours, counting themselves, get the same number.
/// C. Ashcraft, SIAM Journal on Scientific Computing 16 (1995), 1404.
fn equal_columns(g: &Graph) -> (Vec<usize>, usize) {
    let n = g.len();
    let mut to = vec![NONE; n];
    // Equal columns have equal sums, which is quick to compare.
    let sum: Vec<usize> = (0..n).map(|v| v + g.around(v).iter().sum::<usize>()).collect();
    let mut seen = vec![NONE; n];
    let mut count = 0;
    // Compare each column with its neighbours.
    for v in 0..n {
        if to[v] != NONE {
            continue;
        }
        to[v] = count;
        seen[v] = v;
        for &u in g.around(v) {
            seen[u] = v;
        }
        // Equal columns are neighbours of each other.
        for &u in g.around(v) {
            let may_be_equal = to[u] == NONE && sum[u] == sum[v] && g.around(u).len() == g.around(v).len();
            if may_be_equal && g.around(u).iter().all(|&x| seen[x] == v) {
                to[u] = count;
            }
        }
        count += 1;
    }
    (to, count)
}

/// Pairs each vertex with the neighbour it shares the most entries with, in random order. Returns the
/// numbers of the pairs, and how many there are.
fn pairs(g: &Graph, dice: &mut Rng) -> (Vec<usize>, usize) {
    let n = g.len();
    // Heavier vertices than this would leave little choice for the cut.
    let most = 3 * g.weight() / (2 * COARSE) + 1;
    // Visit the vertices in random order.
    let mut turn: Vec<usize> = (0..n).collect();
    dice.shuffle(&mut turn);
    let mut mate = vec![NONE; n];
    // Give each vertex the best partner that is still free.
    for &v in &turn {
        if mate[v] != NONE {
            continue;
        }
        let mut best = 0;
        // A vertex that finds no partner is its own for now.
        mate[v] = v;
        for (u, link) in g.edges(v) {
            if mate[u] == NONE && link > best && g.size[u] + g.size[v] <= most {
                mate[v] = u;
                best = link;
            }
        }
        let partner = mate[v];
        mate[partner] = v;
    }
    // Around a vertex with many neighbours most stay alone. Those are paired with each other.
    for &v in &turn {
        let mut alone = NONE;
        for &u in g.around(v) {
            alone = pair_up(g, u, alone, most, &mut mate);
        }
    }
    // So are vertices without neighbours.
    let mut alone = NONE;
    for v in 0..n {
        if g.around(v).is_empty() {
            alone = pair_up(g, v, alone, most, &mut mate);
        }
    }

    // Numbered in the old order, which keeps neighbours close in memory.
    let mut to = vec![0; n];
    let mut count = 0;
    for v in 0..n {
        if mate[v] < v {
            to[v] = to[mate[v]];
        } else {
            to[v] = count;
            count += 1;
        }
    }
    (to, count)
}

/// Pairs `v` with `other` if both are alone. Returns the vertex that waits for a partner now, or `NONE`.
fn pair_up(g: &Graph, v: usize, other: usize, most: usize, mate: &mut [usize]) -> usize {
    if mate[v] != v {
        return other;
    }
    if other == NONE || g.size[v] + g.size[other] > most {
        return v;
    }
    mate[v] = other;
    mate[other] = v;
    NONE
}

/// Moving `v` to side `s` pulls in its neighbours on the other side. How much smaller that makes the
/// separator, and `v` in the low 32 bits, so that the largest number is the best move.
#[inline]
fn move_of(g: &Graph, pull: &[[usize; 2]], v: usize, s: usize) -> i64 {
    (g.size[v] as i64 - pull[v][1 - s] as i64) * (1 << 32) + v as i64
}

/// `side[v]` is 0, 1 or `SEPARATOR`; `weight` counts the columns of each. No edge joins side 0 to side 1.
struct Cut {
    side: Vec<usize>,
    weight: [usize; 3],
}

impl Cut {
    fn put(&mut self, g: &Graph, v: usize, s: usize) {
        self.weight[self.side[v]] -= g.size[v];
        self.weight[s] += g.size[v];
        self.side[v] = s;
    }

    /// The difference between the two parts, as a share of the whole.
    fn uneven(&self) -> f64 {
        let [a, b, separator] = self.weight.map(|w| w as f64);
        (a - b).abs() / (a + b + separator)
    }

    /// Small is good: few columns in the separator, and two parts of about the same size.
    fn cost(&self) -> f64 {
        let uneven = self.uneven();
        // Too uneven a cut is worse than any other.
        if uneven > UNEVEN { 1e18 * uneven } else { (self.weight[SEPARATOR] as f64 + 0.01) * (1.0 + 0.5 * uneven) }
    }

    /// Counts the neighbours of `v`, new in the separator, and offers its two moves.
    fn enter(&self, g: &Graph, v: usize, pull: &mut [[usize; 2]], moves: &mut [BinaryHeap<i64>; 2]) {
        pull[v] = [0; 2];
        for &u in g.around(v) {
            if self.side[u] != SEPARATOR {
                pull[v][self.side[u]] += g.size[u];
            }
        }
        for (s, heap) in moves.iter_mut().enumerate() {
            heap.push(move_of(g, pull, v, s));
        }
    }

    /// Improves a cut by moving vertices out of the separator, which pulls their neighbours on the other side
    /// into it. The best move is made even if it is a bad one, and in the end the best cut on the way is kept.
    /// C. M. Fiduccia and R. M. Mattheyses, 19th Design Automation Conference (1982), 175; for separators,
    /// C. Ashcraft and J. W. H. Liu, SIAM Journal on Matrix Analysis and Applications 19 (1998), 325.
    fn improve(&mut self, g: &Graph) {
        let n = g.len();
        // For `v` in the separator: `pull[v][s]` columns of side `s` are its neighbours.
        let mut pull = vec![[0; 2]; n];
        loop {
            // Moves to side 0 and to side 1, the best on top. A move that got worse since it was added is put
            // right when it comes up; one that got better is added again.
            let mut moves = [BinaryHeap::new(), BinaryHeap::new()];
            let mut moved = vec![false; n];
            for v in 0..n {
                if self.side[v] == SEPARATOR {
                    self.enter(g, v, &mut pull, &mut moves);
                }
            }
            let before = self.cost();
            let mut best = before;
            // Every change of side, to be able to go back.
            let mut log = Vec::new();
            let (mut keep, mut waited) = (0, 0);
            // Make one move after another, until they no longer help.
            while waited < PATIENCE.min(10 + n / 8) {
                let Some((v, s)) = self.best_move(g, &pull, &moved, &mut moves) else { break };
                // Move `v` out of the separator.
                moved[v] = true;
                log.push((v, SEPARATOR));
                self.put(g, v, s);
                // Its neighbours on the other side go into the separator.
                for &u in g.around(v) {
                    if self.side[u] == SEPARATOR {
                        pull[u][s] += g.size[v];
                    } else if self.side[u] == 1 - s {
                        log.push((u, 1 - s));
                        self.put(g, u, SEPARATOR);
                        self.enter(g, u, &mut pull, &mut moves);
                        for &x in g.around(u) {
                            if self.side[x] != SEPARATOR {
                                continue;
                            }
                            pull[x][1 - s] -= g.size[u];
                            if !moved[x] {
                                moves[s].push(move_of(g, &pull, x, s));
                            }
                        }
                    }
                }
                // Remember the best cut so far.
                let cost = self.cost();
                waited += 1;
                if cost < best {
                    best = cost;
                    keep = log.len();
                    waited = 0;
                }
            }
            // Undo the moves after the best cut.
            for &(v, s) in log[keep..].iter().rev() {
                self.put(g, v, s);
            }
            // Not better than before: done.
            if best >= before {
                break;
            }
        }
    }

    /// The better of the two best moves, as a vertex and its new side, but never to a side that is already too heavy.
    fn best_move(&self, g: &Graph, pull: &[[usize; 2]], moved: &[bool], moves: &mut [BinaryHeap<i64>; 2]) -> Option<(usize, usize)> {
        let mut found = None;
        let mut gain = i64::MIN;
        for (to, heap) in moves.iter_mut().enumerate() {
            if self.weight[to] > self.weight[1 - to] && self.uneven() > UNEVEN {
                continue;
            }
            // The best move to this side that is still up to date.
            while let Some(mut top) = heap.peek_mut() {
                let u = (*top & 0xffff_ffff) as usize;
                if self.side[u] == SEPARATOR && !moved[u] {
                    let now = move_of(g, pull, u, to);
                    if now == *top {
                        let its = now >> 32;
                        if its > gain || its == gain && self.weight[to] < self.weight[1 - to] {
                            found = Some((u, to));
                            gain = its;
                        }
                        break;
                    }
                    if now < *top {
                        *top = now;
                        continue;
                    }
                }
                PeekMut::pop(top);
            }
        }
        found
    }
}

/// Cuts a small graph: side 0 grows from one vertex until neither side is much larger than the other.
fn grow(g: &Graph, start: usize) -> Cut {
    let n = g.len();
    let mut c = Cut { side: vec![1; n], weight: [0, g.weight(), 0] };
    for k in 0..n {
        // One start is enough, unless the graph is in pieces.
        if c.cost() < 1e17 {
            break;
        }
        // Put one vertex of the heavier side in the separator, and improve from there.
        let v = (start + k) % n;
        if c.side[v] == SEPARATOR || c.weight[c.side[v]] < c.weight[1 - c.side[v]] {
            continue;
        }
        c.put(g, v, SEPARATOR);
        c.improve(g);
    }
    c
}

/// Shrinks the graph, cuts what is left, and improves that cut on the graph itself.
fn cut(g: &Graph, dice: &mut Rng) -> Cut {
    let n = g.len();
    if n > COARSE {
        let (to, count) = pairs(g, dice);
        // Go on only if that made the graph clearly smaller.
        if 20 * count < 19 * n {
            let small = cut(&g.joined(&to, count), dice);
            let mut c = Cut { side: to.iter().map(|&t| small.side[t]).collect(), weight: small.weight };
            c.improve(g);
            return c;
        }
    }
    // The graph is small: try a few random starts, and keep the best cut.
    best_of(TRIES, || grow(g, dice.below(n)))
}

/// Makes so many cuts, at least one, and returns the first of the best.
fn best_of(times: usize, mut make: impl FnMut() -> Cut) -> Cut {
    let mut best = make();
    for _ in 1..times {
        let other = make();
        if other.cost() < best.cost() {
            best = other;
        }
    }
    best
}

/// Adds the names of the vertices to `order`.
fn dissect(g: &Graph, names: &[usize], times: usize, dice: &mut Rng, order: &mut Vec<usize>) {
    if g.weight() > SMALL && g.len() > 2 {
        // Cut the graph a few times, and keep the best cut.
        let c = best_of(times, || cut(g, dice));
        // Without two parts of some size there is nothing to gain.
        if c.weight[0] > 0 && c.weight[1] > 0 && c.uneven() <= UNEVEN {
            // Order both parts in the same way; the separator goes last.
            for s in 0..2 {
                let (part, its) = g.part(&c.side, s, names);
                dissect(&part, &its, (times / 2).max(1), dice, order);
            }
            order.extend((0..g.len()).filter(|&v| c.side[v] == SEPARATOR).map(|v| names[v]));
            return;
        }
    }
    // Not cut: use minimum degree.
    let near = (0..g.len()).map(|v| g.around(v).to_vec()).collect();
    order.extend(eliminate_smallest(near, g.size.clone()).into_iter().map(|v| names[v]));
}

/// `order[k]` is the column to eliminate `k`-th. The matrix is given as for `plan`.
pub fn nested_dissection(n: usize, starts: &[usize], rows: &[usize]) -> Vec<usize> {
    assert_eq!(starts.len(), n + 1);
    // The graph of the matrix.
    let mut g = Graph { at: vec![0], near: Vec::new(), link: Vec::new(), size: vec![1; n] };
    for list in neighbours(n, starts, rows) {
        g.near.extend(list);
        g.at.push(g.near.len());
    }
    g.link = vec![1; g.near.len()];
    // Treat equal columns as one.
    let (to, count) = equal_columns(&g);
    let mut order = Vec::with_capacity(count);
    // Always the same seed, so always the same order.
    let mut dice = Rng { state: 1 };
    let names: Vec<usize> = (0..count).collect();
    dissect(&g.joined(&to, count), &names, CUTS, &mut dice, &mut order);
    // Give each column the place of its group.
    let place = inverse(&order);
    let mut columns: Vec<usize> = (0..n).collect();
    columns.sort_by_key(|&j| place[to[j]]);
    columns
}

/// Multiplications, additions and divisions of a factorisation in this order, without the zeros that
/// `plan` adds.
fn predicted(n: usize, starts: &[usize], rows: &[usize], order: &[usize]) -> f64 {
    let a = upper(n, starts, rows, &inverse(order));
    let mut sum = 0.0;
    for c in counts(n, &a, &tree(n, &a)) {
        let c = c as f64;
        sum += c * (1.0 + 2.0 * c);
    }
    sum
}

/// The better of minimum degree and nested dissection, by the operations they lead to.
pub fn best_order(n: usize, starts: &[usize], rows: &[usize]) -> Vec<usize> {
    assert_eq!(starts.len(), n + 1);
    // In a full matrix, every order is the same work.
    if rows.len() == n * n {
        return (0..n).collect();
    }
    // Minimum degree, and the work it leads to.
    let a = minimum_degree(n, starts, rows);
    let flops = predicted(n, starts, rows, &a);
    // Nested dissection takes some microseconds a column. With so little to do, hundreds of factorisations
    // would not earn that back.
    if flops <= 2000.0 * n as f64 {
        return a;
    }
    // Nested dissection, if that is less work.
    let b = nested_dissection(n, starts, rows);
    if predicted(n, starts, rows, &b) < flops { b } else { a }
}
