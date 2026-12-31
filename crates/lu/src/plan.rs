//! The part of a sparse LU that depends only on where the entries are, not on their values.
//!
//! Multifrontal method: I. S. Duff and J. K. Reid, ACM Transactions on Mathematical Software 9 (1983), 302.
//! Columns with the same rows below them form a block. Each block is eliminated in a small dense
//! matrix, its front, and what is left of the front is added to the front of its parent.

use super::TINY;

/// Stands for "no parent".
pub(crate) const NONE: usize = usize::MAX;

#[derive(Clone)]
pub struct Plan {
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

impl Plan {
    pub fn size(&self) -> usize {
        self.n
    }

    pub fn entries(&self) -> usize {
        self.entries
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
    let mut head = vec![NONE; n + 1];
    let mut next = vec![NONE; n];
    // Column n stands for the root of all trees. Children are taken from the front of the list.
    for i in 0..n {
        let p = if parent[i] == NONE { n } else { parent[i] };
        if head[p] != NONE && count[head[p]] <= count[i] {
            // Keep the largest child at the end.
            let mut x = head[p];
            while next[x] != NONE && count[next[x]] <= count[i] {
                x = next[x];
            }
            next[i] = next[x];
            next[x] = i;
        } else {
            next[i] = head[p];
            head[p] = i;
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

/// Plans the factorisation of an `n` by `n` matrix whose column `j` has the rows
/// `rows[starts[j]..starts[j + 1]]`. `order[k]` is the column to eliminate `k`-th.
pub fn plan(n: usize, starts: &[usize], rows: &[usize], order: &[usize]) -> Plan {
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

    // Blocks, as a stack.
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
    // Where each block starts, and which block each column is in.
    let blocks = stack.len();
    let mut first: Vec<usize> = stack.iter().map(|block| block.begin).collect();
    first.push(n);
    let mut of = vec![0; n];
    for b in 0..blocks {
        of[first[b]..first[b + 1]].fill(b);
    }

    // The entries by the block that takes them: the one that eliminates the smaller of row and column.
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

    // Scratch memory: a block's part is free again once its parent is done. Lowest gap that fits.
    let mut s_at = vec![0; blocks];
    let mut s_len = 0;
    // The parts in use, by place: (begin, end, block).
    let mut live: Vec<(usize, usize, usize)> = Vec::new();
    for b in 0..blocks {
        let r = rows_at[b + 1] - rows_at[b];
        // Find the first gap that is large enough.
        let mut at = 0;
        let mut slot = live.len();
        for (i, &(begin, end, _)) in live.iter().enumerate() {
            if begin >= at + r * r {
                slot = i;
                break;
            }
            at = end;
        }
        s_at[b] = at;
        s_len = s_len.max(at + r * r);
        // Add this block, and free the memory of its children.
        if r > 0 {
            live.insert(slot, (at, at + r * r, b));
        }
        live.retain(|&(_, _, block)| up[block] != b);
    }
    let full = rows.len() == n * n && rows.iter().enumerate().all(|(e, &row)| row == e % n) && blocks == 1 && perm.iter().copied().eq(0..n);
    Plan {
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
