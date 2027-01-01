//! An order of elimination that keeps the factors sparse: approximate minimum degree.
//! The next column to go is one with few neighbours, because that adds few new numbers to L and U.
//!
//! P. R. Amestoy, T. A. Davis and I. S. Duff, SIAM Journal on Matrix Analysis and Applications 17 (1996), 886.
//! Eliminating a column joins all its neighbours. Rather than store those joins, each eliminated column
//! becomes a "clique": a list of the columns it joined.

use crate::plan::NONE;

/// Columns that are not eliminated yet, in lists by their degree.
struct Queue {
    head: Vec<usize>,
    next: Vec<usize>,
    prev: Vec<usize>,
    lowest: usize,
}

impl Queue {
    fn add(&mut self, i: usize, degree: usize) {
        let first = self.head[degree];
        self.next[i] = first;
        self.prev[i] = NONE;
        if first != NONE {
            self.prev[first] = i;
        }
        self.head[degree] = i;
        self.lowest = self.lowest.min(degree);
    }

    fn remove(&mut self, i: usize, degree: usize) {
        let (a, b) = (self.prev[i], self.next[i]);
        if a != NONE {
            self.next[a] = b;
        } else {
            self.head[degree] = b;
        }
        if b != NONE {
            self.prev[b] = a;
        }
    }
}

/// Neighbours of each column in the graph of `A + A'`, without the column itself and without repeats.
pub(crate) fn neighbours(n: usize, starts: &[usize], rows: &[usize]) -> Vec<Vec<usize>> {
    let mut all = vec![Vec::new(); n];
    // Each entry makes its row and its column neighbours.
    for j in 0..n {
        for &i in &rows[starts[j]..starts[j + 1]] {
            if i != j {
                all[i].push(j);
                all[j].push(i);
            }
        }
    }
    // Sort the lists, and remove repeats.
    for list in &mut all {
        list.sort_unstable();
        list.dedup();
    }
    all
}

/// `order[k]` is the column to eliminate `k`-th. The matrix is given as for `plan`.
pub fn minimum_degree(n: usize, starts: &[usize], rows: &[usize]) -> Vec<usize> {
    assert_eq!(starts.len(), n + 1);
    eliminate_smallest(neighbours(n, starts, rows), vec![1; n])
}

/// Minimum degree on a graph where `i` stands for `size[i]` equal columns.
pub(crate) fn eliminate_smallest(mut near: Vec<Vec<usize>>, mut size: Vec<usize>) -> Vec<usize> {
    // For a column: `near` and `cliques` are the columns and the cliques it touches.
    // For a clique: `near` lists its columns.
    // `size[i]` becomes 0 once `i` is eliminated or joined to another.
    let n = near.len();
    let all: usize = size.iter().sum();
    let mut cliques: Vec<Vec<usize>> = vec![Vec::new(); n];
    // Columns of a clique that are still there; 0 for a clique that is part of another.
    let mut weight = vec![0; n];
    // The columns joined to `i`, as a list that starts at `i`.
    let mut after = vec![NONE; n];
    let mut last: Vec<usize> = (0..n).collect();
    let mut in_pivot = vec![NONE; n];
    let mut outside = vec![0; n];
    let mut stamp = vec![NONE; n];
    let mut compare = vec![NONE; n];
    let mut compared = 0;
    let mut hash_head = vec![NONE; n];
    let mut hash_next = vec![NONE; n];
    let mut hash = vec![0; n];
    let mut q = Queue { head: vec![NONE; all + 1], next: vec![NONE; n], prev: vec![NONE; n], lowest: all };
    let mut done = 0;
    let mut pivots = Vec::with_capacity(n);
    // The degree of a column: how many neighbours it has.
    let mut degree: Vec<usize> = near.iter().map(|list| list.iter().map(|&x| size[x]).sum()).collect();
    // Columns with very many neighbours go last, and are left out of the search.
    let many = 16.max((10.0 * (n as f64).sqrt()) as usize);
    let mut full = Vec::new();
    for i in 0..n {
        if near[i].len() > many {
            done += size[i];
            size[i] = 0;
            full.push(i);
        }
    }
    // All others wait in the queue.
    for i in 0..n {
        if size[i] > 0 {
            q.add(i, degree[i]);
        }
    }

    // Eliminate the column with the lowest degree, until none is left.
    while done < all {
        while q.head[q.lowest] == NONE {
            q.lowest += 1;
        }
        let p = q.head[q.lowest];
        q.remove(p, degree[p]);
        pivots.push(p);
        done += size[p];

        // The columns that `p` joins: its own neighbours and those of its cliques, which it replaces.
        let mut mine = Vec::new();
        in_pivot[p] = p;
        let mut join = |list: &[usize]| {
            for &x in list {
                if size[x] > 0 && in_pivot[x] != p {
                    in_pivot[x] = p;
                    mine.push(x);
                }
            }
        };
        join(&near[p]);
        for &c in &cliques[p] {
            if weight[c] > 0 {
                join(&near[c]);
                weight[c] = 0;
                near[c] = Vec::new();
            }
        }
        // `p` is done. Its neighbours leave the queue, as their degrees change.
        size[p] = 0;
        let mut total = 0;
        for &x in &mine {
            total += size[x];
            q.remove(x, degree[x]);
        }

        // For every clique next to those columns: how much of it lies outside of `mine`.
        for &x in &mine {
            for &c in &cliques[x] {
                if weight[c] == 0 {
                    continue;
                }
                if stamp[c] != p {
                    stamp[c] = p;
                    outside[c] = weight[c];
                }
                outside[c] -= size[x];
            }
        }

        // Update the lists and the degree of each of those columns.
        for &x in &mine {
            let mut mark = p;
            let mut sum = 0;
            // Its cliques: drop those that are used up, and add `p`.
            cliques[x].retain(|&c| {
                // A clique that lies inside of `mine` adds nothing.
                let keep = weight[c] > 0 && outside[c] > 0;
                if keep {
                    sum += outside[c];
                    mark += c;
                }
                keep
            });
            cliques[x].push(p);
            // Its neighbours: drop those that are gone or now in the clique of `p`.
            near[x].retain(|&y| {
                let keep = size[y] > 0 && in_pivot[y] != p;
                if keep {
                    sum += size[y];
                    mark += y;
                }
                keep
            });
            // A hash to find equal columns, and the new degree.
            hash[x] = mark % n;
            let others = total - size[x];
            degree[x] = (sum.min(degree[x]) + others).min(all - done - size[x]);
        }

        // Columns with the same neighbours are eliminated together from now on.
        for &x in &mine {
            if size[x] == 0 {
                continue;
            }
            if cliques[x].len() == 1 && near[x].is_empty() {
                // Nothing but `p` holds this column: eliminate it right after `p`.
                done += size[x];
                size[x] = 0;
                after[last[p]] = x;
                last[p] = last[x];
                continue;
            }
            // Look for an equal column among those with the same hash.
            let mut y = hash_head[hash[x]];
            compared += 1;
            let mut ready = false;
            while y != NONE {
                if cliques[y].len() == cliques[x].len() && near[y].len() == near[x].len() {
                    if !ready {
                        for &c in cliques[x].iter().chain(&near[x]) {
                            compare[c] = compared;
                        }
                        ready = true;
                    }
                    if cliques[y].iter().chain(&near[y]).all(|&c| compare[c] == compared) {
                        break;
                    }
                }
                y = hash_next[y];
            }
            // Join it to the equal column, or keep it to compare the next ones with.
            if y != NONE {
                size[y] += size[x];
                degree[y] = degree[y].saturating_sub(size[x]);
                size[x] = 0;
                after[last[y]] = x;
                last[y] = last[x];
            } else {
                hash_next[x] = hash_head[hash[x]];
                hash_head[hash[x]] = x;
            }
        }
        // The columns that are left go back into the queue, and form the clique of `p`.
        for &x in &mine {
            hash_head[hash[x]] = NONE;
        }
        mine.retain(|&x| size[x] > 0);
        for &x in &mine {
            weight[p] += size[x];
            degree[x] = degree[x].min(all - done - size[x]);
            q.add(x, degree[x]);
        }
        near[p] = mine;
    }

    // The order: each pivot, then the columns that were joined to it.
    let mut order = Vec::with_capacity(n);
    for p in pivots {
        let mut x = p;
        while x != NONE {
            order.push(x);
            x = after[x];
        }
    }
    order.extend(full);
    order
}
