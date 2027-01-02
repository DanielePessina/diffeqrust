//! The part of a sparse LU that depends only on where the entries are, not on their values.
//!
//! Multifrontal method: I. S. Duff and J. K. Reid, ACM Transactions on Mathematical Software 9 (1983), 302.
//! Columns with the same rows below them form a block. Each block is eliminated in a small dense
//! matrix, its front, and what is left of the front is added to the front of its parent.

use crate::tiny::TINY;

/// Stands for "no parent".
pub(crate) const NONE: usize = usize::MAX;

#[derive(Clone)]
pub struct SymbolicLu {
    pub(crate) n: usize,
    pub(crate) entries: usize,
    /// `perm[k]` is the row and column of the matrix that is eliminated `k`-th.
    pub(crate) perm: Vec<usize>,
    pub(crate) blocks: usize,
    /// Block `b` has the columns `first[b]..first[b + 1]`.
    pub(crate) first: Vec<usize>,
    /// The rows below block `b`, rising: `rows[rows_at[b]..rows_at[b + 1]]`.
    pub(crate) rows_at: Vec<usize>,
    pub(crate) rows: Vec<usize>,
    /// For each of `rows`, its place in the parent's front.
    pub(crate) into: Vec<usize>,
    pub(crate) kids_at: Vec<usize>,
    pub(crate) kids: Vec<usize>,
    /// Where the block's numbers start: `w` rows of `w + r` in `u`, `r` rows of `w` in `l`, and
    /// what it leaves for its parent, `r` rows of `r`, in the scratch memory `s`.
    pub(crate) u_at: Vec<usize>,
    pub(crate) l_at: Vec<usize>,
    pub(crate) s_at: Vec<usize>,
    pub(crate) s_len: usize,
    /// Entry `from[e]` of the matrix goes to `u[to[e]]`, or to `l[to[e] - u.len()]`.
    pub(crate) entry_at: Vec<usize>,
    pub(crate) from: Vec<usize>,
    pub(crate) to: Vec<usize>,
    pub(crate) widest: usize,
    pub(crate) tallest: usize,
    /// Every entry is there, each column from top to bottom, and the columns are eliminated in their own order: the matrix, column after column, is the only block.
    pub(crate) full: bool,
}

impl SymbolicLu {
    pub fn size(&self) -> usize {
        self.n
    }

    /// Numbers stored for L and U, counting the zeros inside the blocks.
    pub fn stored(&self) -> usize {
        self.u_at[self.blocks] + self.l_at[self.blocks]
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Columns of the widest block.
    pub fn widest(&self) -> usize {
        self.widest
    }

    /// Multiplications, additions and divisions of one factorisation.
    pub fn flops(&self) -> f64 {
        let mut sum = 0.0;
        for b in 0..self.blocks {
            let (_, w, rows) = self.block(b);
            for k in 0..w {
                let left = (w - 1 - k + rows.len()) as f64;
                sum += left + 2.0 * left * left;
            }
        }
        sum
    }

    /// The first column of block `b`, how many columns it has, and the rows below it.
    #[inline(always)]
    pub(crate) fn block(&self, b: usize) -> (usize, usize, &[usize]) {
        let at = self.first[b];
        (at, self.first[b + 1] - at, &self.rows[self.rows_at[b]..self.rows_at[b + 1]])
    }
}

/// Entries of A + A' above the diagonal, by column, after renumbering: `list[at[i]..at[i + 1]]` are all below `i`.
pub(crate) struct Upper {
    at: Vec<usize>,
    list: Vec<usize>,
}

pub(crate) fn upper(n: usize, starts: &[usize], rows: &[usize], place: &[usize]) -> Upper {
    // Count the entries of each column.
    let mut at = vec![0; n + 1];
    for j in 0..n {
        for &row in &rows[starts[j]..starts[j + 1]] {
            let (a, b) = (place[row], place[j]);
            if a != b {
                at[a.max(b) + 1] += 1;
            }
        }
    }
    // Where each column starts.
    for i in 0..n {
        at[i + 1] += at[i];
    }
    let mut next = at.clone();
    // Put the entries there.
    let mut list = vec![0; at[n]];
    for j in 0..n {
        for &row in &rows[starts[j]..starts[j + 1]] {
            let (a, b) = (place[row], place[j]);
            if a != b {
                let i = a.max(b);
                list[next[i]] = a.min(b);
                next[i] += 1;
            }
        }
    }
    Upper { at, list }
}

pub(crate) fn inverse(p: &[usize]) -> Vec<usize> {
    let mut q = vec![0; p.len()];
    for (k, &i) in p.iter().enumerate() {
        q[i] = k;
    }
    q
}

/// The elimination tree: J. W. H. Liu, SIAM Journal on Matrix Analysis and Applications 11 (1990), 134.
pub(crate) fn tree(n: usize, a: &Upper) -> Vec<usize> {
    let mut parent = vec![NONE; n];
    let mut above = vec![NONE; n];
    for i in 0..n {
        // From each entry, climb to the top of its tree, and hang that below `i`.
        for &entry in &a.list[a.at[i]..a.at[i + 1]] {
            let mut x = entry;
            while above[x] != NONE && above[x] != i {
                let up = above[x];
                above[x] = i;
                x = up;
            }
            if above[x] == NONE {
                above[x] = i;
                parent[x] = i;
            }
        }
    }
    parent
}

/// How many rows each column of L has below the diagonal.
pub(crate) fn counts(n: usize, a: &Upper, parent: &[usize]) -> Vec<usize> {
    let mut count = vec![0; n];
    let mut seen = vec![NONE; n];
    for i in 0..n {
        seen[i] = i;
        // Climb the tree from each entry. Every new column on the way has row `i` too.
        for &entry in &a.list[a.at[i]..a.at[i + 1]] {
            let mut x = entry;
            while seen[x] != i {
                seen[x] = i;
                count[x] += 1;
                x = parent[x];
            }
        }
    }
    count
}

/// The columns ordered so that each comes right after its subtree, the child with the most rows last.
fn postorder(n: usize, parent: &[usize], count: &[usize]) -> Vec<usize> {
    // The columns with the same count are a list, the last one first.
    let mut with_count = vec![NONE; n];
    let mut same_count = vec![NONE; n];
    for i in 0..n {
        same_count[i] = with_count[count[i]];
        with_count[count[i]] = i;
    }
    // Put each column at the front of its parent's list, the largest first: then each list ends with its largest.
    // Column n stands for the root of all trees.
    let mut head = vec![NONE; n + 1];
    let mut next = vec![NONE; n];
    for mut i in with_count.into_iter().rev() {
        while i != NONE {
            let p = if parent[i] == NONE { n } else { parent[i] };
            next[i] = head[p];
            head[p] = i;
            i = same_count[i];
        }
    }
    // Walk through the tree, children before parents.
    let mut out = Vec::with_capacity(n);
    let mut stack = vec![n];
    while let Some(&x) = stack.last() {
        let child = head[x];
        if child != NONE {
            head[x] = next[child];
            stack.push(child);
        } else {
            if x != n {
                out.push(x);
            }
            stack.pop();
        }
    }
    out
}

/// Whether to join two blocks although that stores `zeros` more zeros among `all` numbers.
fn worth_joining(cols: usize, zeros: usize, all: usize) -> bool {
    let share = zeros as f64 / all as f64;
    let most = match cols {
        0..=4 => 0.3,
        5..=16 => 0.25,
        17..=48 => 0.1,
        _ => 0.05,
    };
    share < most
}

/// Columns next to each other that are eliminated together, and the zeros that are stored to make that possible.
struct Block {
    begin: usize,
    last: usize,
    zeros: usize,
}

/// Where each block leaves its `sizes[b]` numbers for its parent, and the length of that memory.
/// Each takes the lowest gap that is large enough. Once a block is done, the parts of its children are free again.
fn scratch(sizes: &[usize], kids_at: &[usize], kids: &[usize]) -> (Vec<usize>, usize) {
    // The gaps, by place: (begin, end). The last one has no end.
    let mut gaps = vec![(0, usize::MAX)];
    let mut at = vec![0; sizes.len()];
    let mut len = 0;
    for (b, &size) in sizes.iter().enumerate() {
        if size > 0 {
            let g = gaps.iter().position(|(begin, end)| end - begin >= size).expect("the last gap has no end");
            at[b] = gaps[g].0;
            len = len.max(at[b] + size);
            gaps[g].0 += size;
            if gaps[g].0 == gaps[g].1 {
                gaps.remove(g);
            }
        }
        for &kid in &kids[kids_at[b]..kids_at[b + 1]] {
            free(&mut gaps, at[kid], at[kid] + sizes[kid]);
        }
    }
    (at, len)
}

/// Adds a gap, and joins it with those that touch it.
fn free(gaps: &mut Vec<(usize, usize)>, begin: usize, end: usize) {
    let g = gaps.partition_point(|gap| gap.0 < begin);
    // There is always a gap behind it: the last one.
    let (before, behind) = (g > 0 && gaps[g - 1].1 == begin, gaps[g].0 == end);
    match (before, behind) {
        (true, true) => gaps[g - 1].1 = gaps.remove(g).1,
        (true, false) => gaps[g - 1].1 = end,
        (false, true) => gaps[g].0 = begin,
        (false, false) => gaps.insert(g, (begin, end)),
    }
}

/// The blocks from the first column to the last: columns with the same rows below them, joined with their children where that pays.
fn find_blocks(n: usize, parent: &[usize], count: &[usize]) -> Vec<Block> {
    let mut stack: Vec<Block> = Vec::new();
    // A tiny matrix is one block, without a search.
    let from = if (1..=TINY).contains(&n) {
        stack.push(Block { begin: 0, last: n - 1, zeros: 0 });
        n
    } else {
        0
    };
    for j in from..n {
        // Add the column to the last block if it has the same rows, or start a new block.
        match stack.last_mut() {
            Some(top) if top.last + 1 == j && parent[j - 1] == j && count[j - 1] == count[j] + 1 && top.zeros == 0 => top.last = j,
            _ => stack.push(Block { begin: j, last: j, zeros: 0 }),
        }
        // The block is complete when the next column does not continue it.
        if j + 1 < n && parent[j] == j + 1 && count[j] == count[j + 1] + 1 {
            continue;
        }
        // Join the block with its child where that pays.
        while let [.., child, top] = &mut stack[..] {
            if parent[child.last] == NONE || parent[child.last] > top.last {
                break;
            }
            let (wc, wt) = (child.last + 1 - child.begin, top.last + 1 - top.begin);
            let (rc, rt) = (count[child.last], count[top.last]);
            let extra = child.zeros + top.zeros + wc * (wt + rt - rc);
            let w = wc + wt;
            if !worth_joining(w, extra, w * (w + 1) / 2 + w * rt) {
                break;
            }
            child.last = top.last;
            child.zeros = extra;
            stack.pop();
        }
    }
    stack
}

/// The entries by the block that takes them, the one that eliminates the smaller of row and column: where those of each block begin, their places in `rows`,
/// and the new numbers of their columns. `of` tells which block each column is in.
fn sort_entries(n: usize, starts: &[usize], rows: &[usize], place: &[usize], of: &[usize], blocks: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut entry_at = vec![0; blocks + 1];
    for j in 0..n {
        for &row in &rows[starts[j]..starts[j + 1]] {
            entry_at[of[place[row].min(place[j])] + 1] += 1;
        }
    }
    for b in 0..blocks {
        entry_at[b + 1] += entry_at[b];
    }
    let mut from = vec![0; rows.len()];
    let mut column = vec![0; rows.len()];
    let mut next = entry_at.clone();
    for j in 0..n {
        for k in starts[j]..starts[j + 1] {
            let b = of[place[rows[k]].min(place[j])];
            from[next[b]] = k;
            column[next[b]] = place[j];
            next[b] += 1;
        }
    }
    (entry_at, from, column)
}

/// Plans the factorisation of an `n` by `n` matrix whose column `j` has the rows
/// `rows[starts[j]..starts[j + 1]]`. `order[k]` is the column to eliminate `k`-th.
pub fn plan(n: usize, starts: &[usize], rows: &[usize], order: &[usize]) -> SymbolicLu {
    assert!(starts.len() == n + 1 && order.len() == n && rows.len() == starts[n]);
    // Once to find the tree, and once more after renumbering the columns by it.
    let a = upper(n, starts, rows, &inverse(order));
    let parent = tree(n, &a);
    let count = counts(n, &a, &parent);
    let perm: Vec<usize> = postorder(n, &parent, &count).into_iter().map(|k| order[k]).collect();
    let place = inverse(&perm);
    let a = upper(n, starts, rows, &place);
    let parent = tree(n, &a);
    let count = counts(n, &a, &parent);

    let stack = find_blocks(n, &parent, &count);
    // Where each block starts, and which block each column is in.
    let blocks = stack.len();
    let mut first: Vec<usize> = stack.iter().map(|block| block.begin).collect();
    first.push(n);
    let mut of = vec![0; n];
    for b in 0..blocks {
        of[first[b]..first[b + 1]].fill(b);
    }

    let (entry_at, from, column) = sort_entries(n, starts, rows, &place, &of, blocks);

    // Rows below each block: from its entries and from its children.
    let mut rows_at = vec![0];
    let mut below: Vec<usize> = Vec::new();
    let mut up = vec![NONE; blocks];
    let mut kid_head = vec![NONE; blocks];
    let mut kid_next = vec![NONE; blocks];
    let mut seen = vec![NONE; n];
    let mut u_at = vec![0];
    let mut l_at = vec![0];
    let mut widest = 0;
    let mut tallest = 0;
    for b in 0..blocks {
        let end = first[b + 1];
        let mut mine = Vec::new();
        let mut see = |x: usize| {
            if x >= end && seen[x] != b {
                seen[x] = b;
                mine.push(x);
            }
        };
        // The rows of its entries.
        for e in entry_at[b]..entry_at[b + 1] {
            see(place[rows[from[e]]]);
            see(column[e]);
        }
        // The rows that its children pass on.
        let mut c = kid_head[b];
        while c != NONE {
            for &x in &below[rows_at[c]..rows_at[c + 1]] {
                see(x);
            }
            c = kid_next[c];
        }
        // Sort them. The first one tells which block is the parent.
        mine.sort_unstable();
        below.extend_from_slice(&mine);
        rows_at.push(below.len());
        if let Some(&lowest) = mine.first() {
            let p = of[lowest];
            up[b] = p;
            kid_next[b] = kid_head[p];
            kid_head[p] = b;
        }
        // Room for its part of U and L.
        let (w, r) = (end - first[b], mine.len());
        u_at.push(u_at[b] + w * (w + r));
        l_at.push(l_at[b] + r * w);
        widest = widest.max(w);
        tallest = tallest.max(w + r);
    }

    // Places in the parent's front, children, and the places of the entries.
    let mut into = vec![0; below.len()];
    let mut kids_at = vec![0];
    let mut kids = Vec::new();
    let mut to = vec![0; rows.len()];
    let mut places = vec![0; n];
    let u_len = u_at[blocks];
    for b in 0..blocks {
        let (w, r) = (first[b + 1] - first[b], rows_at[b + 1] - rows_at[b]);
        // The place of each row in this front.
        for j in 0..w {
            places[first[b] + j] = j;
        }
        for i in 0..r {
            places[below[rows_at[b] + i]] = w + i;
        }
        // Where the rows of its children go.
        let mut c = kid_head[b];
        while c != NONE {
            for k in rows_at[c]..rows_at[c + 1] {
                into[k] = places[below[k]];
            }
            kids.push(c);
            c = kid_next[c];
        }
        kids_at.push(kids.len());
        // Where its entries go, in U or L.
        for e in entry_at[b]..entry_at[b + 1] {
            let (i, j) = (places[place[rows[from[e]]]], places[column[e]]);
            to[e] = if i < w { u_at[b] + i * (w + r) + j } else { u_len + l_at[b] + (i - w) * w + j };
        }
    }

    let sizes: Vec<usize> = rows_at.windows(2).map(|at| (at[1] - at[0]).pow(2)).collect();
    let (s_at, s_len) = scratch(&sizes, &kids_at, &kids);
    let full = rows.len() == n * n && rows.iter().enumerate().all(|(e, &row)| row == e % n) && blocks == 1 && perm.iter().copied().eq(0..n);
    SymbolicLu {
        n,
        entries: rows.len(),
        perm,
        blocks,
        first,
        rows_at,
        rows: below,
        into,
        kids_at,
        kids,
        u_at,
        l_at,
        s_at,
        s_len,
        entry_at,
        from,
        to,
        widest,
        tallest,
        full,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dissect::best_order;
    use crate::rng::Rng;

    /// The rule of `postorder`, column by column: each goes behind the children that are not larger.
    fn simple_postorder(n: usize, parent: &[usize], count: &[usize]) -> Vec<usize> {
        let mut children = vec![Vec::new(); n + 1];
        for i in 0..n {
            let list: &mut Vec<usize> = &mut children[if parent[i] == NONE { n } else { parent[i] }];
            let place = list.iter().take_while(|&&x| count[x] <= count[i]).count();
            list.insert(place, i);
        }
        fn walk(x: usize, children: &[Vec<usize>], out: &mut Vec<usize>) {
            for &child in &children[x] {
                walk(child, children, out);
                out.push(child);
            }
        }
        let mut out = Vec::new();
        walk(n, &children, &mut out);
        out
    }

    /// The rule of `scratch`, with a list of the parts in use: (begin, end, block).
    fn simple_scratch(sizes: &[usize], kids_at: &[usize], kids: &[usize]) -> (Vec<usize>, usize) {
        let mut live: Vec<(usize, usize, usize)> = Vec::new();
        let (mut places, mut len) = (Vec::new(), 0);
        for (b, &size) in sizes.iter().enumerate() {
            let (mut at, mut slot) = (0, 0);
            while slot < live.len() && live[slot].0 < at + size {
                at = live[slot].1;
                slot += 1;
            }
            places.push(at);
            len = len.max(at + size);
            if size > 0 {
                live.insert(slot, (at, at + size, b));
            }
            live.retain(|(_, _, block)| !kids[kids_at[b]..kids_at[b + 1]].contains(block));
        }
        (places, len)
    }

    /// The pattern with both entries of each pair, and the diagonal.
    fn pattern(n: usize, pairs: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut columns: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
        for &(i, j) in pairs {
            columns[i].push(j);
            columns[j].push(i);
        }
        let (mut starts, mut rows) = (vec![0], Vec::new());
        for column in &mut columns {
            column.sort_unstable();
            column.dedup();
            rows.extend_from_slice(column);
            starts.push(rows.len());
        }
        (starts, rows)
    }

    fn same_as_simple(n: usize, pairs: &[(usize, usize)], shuffled: &mut Rng) {
        let (starts, rows) = pattern(n, pairs);
        let mut any: Vec<usize> = (0..n).collect();
        shuffled.shuffle(&mut any);
        // A good order, and a bad one that fills the factors.
        for order in [best_order(n, &starts, &rows), any] {
            let a = upper(n, &starts, &rows, &inverse(&order));
            let parent = tree(n, &a);
            let count = counts(n, &a, &parent);
            assert_eq!(postorder(n, &parent, &count), simple_postorder(n, &parent, &count));

            let p = plan(n, &starts, &rows, &order);
            let sizes: Vec<usize> = (0..p.blocks).map(|b| p.block(b).2.len().pow(2)).collect();
            assert_eq!((p.s_at, p.s_len), simple_scratch(&sizes, &p.kids_at, &p.kids));
        }
    }

    #[test]
    fn order_and_scratch_memory_follow_the_simple_rules() {
        let (n, side) = (400, 20);
        let mut rng = Rng { state: 1 };
        let chain: Vec<_> = (1..n).map(|i| (i - 1, i)).collect();
        let ring = (0..n / 2).flat_map(|i| [(i, (i + 1) % 200), (200 + i, 200 + (i + 1) % 200), (i, 200 + i)]).collect();
        let grid = (0..n).flat_map(|i| [(i, if i % side + 1 < side { i + 1 } else { i }), (i, if i + side < n { i + side } else { i })]).collect();
        let hub: Vec<_> = (1..n).flat_map(|i| [(0, i), (i - 1, i)]).collect();
        let cells = (10..n).flat_map(|i| (0..10).map(move |shared| (shared, i))).collect();
        let full = (0..60).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
        let network = (0..3 * n).map(|_| (rng.below(n), rng.below(n))).collect();
        for (n, pairs) in [(n, chain), (n, ring), (n, grid), (n, hub), (n, cells), (60, full), (n, network)] {
            same_as_simple(n, &pairs, &mut rng);
        }
        // Random ones, from empty to nearly full. Some columns have many more entries than others.
        for _ in 0..300 {
            let n = 1 + rng.below(80);
            let pairs: Vec<_> = (0..rng.below(4 * n))
                .map(|_| {
                    let most = 1 + rng.below(n);
                    (rng.below(n), rng.below(most))
                })
                .collect();
            same_as_simple(n, &pairs, &mut rng);
        }
    }
}
