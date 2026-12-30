# Dense-Input-Time Explicit Sparsification of Monadically Stable Relational Structures

[Qian Peng](mailto:qianpeng@student.unimelb.edu.au) (corresponding author) · [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
December 30, 2026 · [Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

## Result

For a fixed finite relational vocabulary of arity at most $a$, where $a\ge 2$,
one deterministic encoder takes only the input structure. On every monadically
stable class it runs in $(n+2)^{a+o(1)}$ time. In particular the binary bound
is $(n+2)^{2+o(1)}$. For dense bit tables of length $L\ge n^a$, this is at
most $(L+2)^{1+o(1)}$. Short adjacency lists fall outside this length bound.

The output consists of a marked simple graph, a map from the input elements
to distinct vertices, and decoding formulas. The graphs on each input class
lie in one nowhere dense class, have $(n+2)^{1+o(1)}$ total size and admit
one copying-free first-order decoder with a fixed finite palette. All exponent
bounds allow every positive slack. The encoder requires neither a supplied
slack nor class parameters.

Fixed-sentence model checking has the same time bound. For fixed first-order
queries the bound also suffices for preprocessing before constant-delay
enumeration in the RAM model, by the
[enumeration theorem of Schweikardt, Segoufin and Vigny](https://doi.org/10.1145/3517035).
For a single ordered relation that is empty or contains one tuple, a deterministic
exact algorithm can be forced to probe all $n^a$ bits even to decide nonemptiness.

## Guide to the proof

- Sections 2–3 build a counting index for assignments with pinned coordinates
  and at most one further coordinate in an interval of an external order.
- Sections 4–5 isolate feasible coordinates for all parameter assignments
  simultaneously. Formula (9) selects at most one tuple per point in each
  choice of marks. On an $m$-vertex nowhere dense input, Theorem 5 writes
  $M$ quotient points and $e$ ordered predicate pairs in
  $(m+M+e+1)(m+2)^{o(1)}$ time.
- Sections 6–7 give the description test, the marked graph construction and
  the arity induction. Each nonbinary extension makes one lower-arity call
  shared by all tests and by the quotient construction.
- Appendix I proves the sparse graph and locality bounds. Appendix II proves
  the structural description theorem, including joint sparsity, stability of
  the expansions and the bound on the number of points.

The [earlier sparsification paper](https://doi.org/10.5281/zenodo.25792318)
gives the comparison bound $O((n+2)^{a+1+\varepsilon})$. The manuscript
includes the structural argument needed for the present bound.

## Reproduce the checks

The checker uses the Python standard library and runs with Python 3.8 or
later. Keep assertions enabled. From this directory run

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

The first eight groups use shortest-path and direct formula oracles to check
elimination, local counts, simultaneous isolation, quotient joins, prefix
maps and time recurrences. The next twelve use a separate graph and formula
representation to test augmentation, isolation on overlapping covers,
recovery by unary tests, graph decoding, majority profiles, component
intersections and other finite implications.

| Selected comparisons | Count |
| --- | ---: |
| Pin and interval counts against direct evaluation | 20,360 |
| Nonempty fibers in the disjoint-core tests | 3,501 |
| Join batches in the first quotient suite | 53,224 |
| Unary tuple queries in the second suite | 733,057 |
| Explicit quotient hosts in the second suite | 24 |
| Component implications on finite graphs | 10,904 |

The checker uses exhaustive tables for some small-instance oracles and
specified finite descriptions for the prefix tests. It does not implement
the unbounded search over all descriptions. The compactness arguments,
uniform estimates and infinite-model claims are proved in the manuscript.

## Build and integrity

Check the distributed files before rebuilding. A new PDF build may change
timestamps and the checksum.

```sh
shasum -a 256 -c SHA256SUMS.txt
tectonic -X compile main.tex
```

The manifest covers the source, PDF, checker, citation file and this guide.
The [author metadata](CITATION.cff) includes the ORCIDs of
[Qian Peng](https://orcid.org/0009-0009-2486-2485) and
[Peiwei Wu](https://orcid.org/0009-0008-3096-1669).
