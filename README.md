# Dense-Input-Time Explicit Sparsification of Monadically Stable Relational Structures

[Qian Peng](mailto:qianpeng@student.unimelb.edu.au) (corresponding author) and Peiwei Wu  
December 30, 2026

[Manuscript](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [Deposit metadata](.zenodo.json) · [License](LICENSE)

## Result and input model

Fix a finite relational vocabulary of arity at most $a$, with $a\ge 2$.
For $n$ elements put $N=n+2$. One deterministic encoder takes the structure
alone and runs in $N^{a+o(1)}$ time on each monadically stable class.
This means an upper bound of $O(N^{a+\varepsilon})$ for each fixed
$\varepsilon>0$. The encoder takes neither the class nor the slack as input.

The encoder writes a marked simple graph, an injection of the elements
into its vertices and a first-order decoder. On each class the graphs
are nowhere dense and have $N^{1+o(1)}$ vertices, edges and mark incidences
in total. A single finite palette and copying-free decoder suffice for
that class. The algorithm returns the branch it used. Section 7 explains
how computable ladder bounds would also give a common decoder by proof search.

The paper distinguishes two representations.

- **Original structure.** Relations may be raw bit tables or arbitrary-order
  lists of distinct true tuples. When the table length satisfies $L\ge n^a$,
  the time is at most $(L+2)^{1+o(1)}$. This length bound does not cover
  short lists. Repeated coordinates, nullaries and empty universes are allowed.
- **Auxiliary graph.** Lemma 2, Theorem 3, Lemma 4 and Theorem 5 use an
  indexed $m$-vertex graph supplied by edge or adjacency lists, with unary
  marks in lists or arrays. Write $Z_m=m+2$. Equation (8) gives time
  $(m+M+e+1)Z_m^{o(1)}$ for $M$ quotient points and $e$ ordered predicate
  pairs. A raw adjacency bit table incurs a separate, one-time
  $O(Z_m^2\operatorname{polylog} Z_m)$ conversion cost. On the empty graph,
  distinguishing a single hidden edge requires probing all $\binom{m}{2}$
  unordered pairs. The encoder supplies its graph carriers in list form.

Fixed-sentence model checking and preprocessing for fixed first-order
queries take the same time as encoding. Corollary 7 proves constant delay
on a word RAM, including the first answer and the end signal.

## Guide to the proofs

The [earlier sparsification paper](https://doi.org/10.5281/zenodo.25792318)
gives the structural construction, the previous $a+1+\varepsilon$ exponent
and the two probe arguments. The present manuscript contains all proofs
needed for the improved exponent.

- Sections 2 and 3 build a counting index for any pins and an interval on
  one more coordinate in an external order. Bisection gives total listing time.
- Section 4 gives a direct isolation argument using disjoint cores, then
  constructs $O(\log^3 Z_m)$ marks deterministically. For every nonempty
  fiber of a fixed formula, some mark singles out one value.
- Section 5 uses these marks to list at most one presentation per point
  per choice. Equality joins identify occurrences of the same point, and
  predicate joins recover the ordered pairs.
- Sections 6 and 7 specify the certificates, the graph and the induction
  on arity. Each nonbinary extension shares one lower-arity call. A separate
  successor table handles negative membership tests in Corollary 7.
- Section 7 also proves the $n^a$ bit-probe bound and the full-entry
  lower bound for lists of every known intermediate length. Its counting
  argument rules out a prescribed subpolynomial size factor on all classes.
  The corresponding time lower bound concerns writing every new host in full.
- Appendix I proves the sparse graph and locality lemmas. Appendix II proves
  the structural description theorem. Corollary 22 assumes a stable class
  and a supplied sparse prefix carrier with the interpretation and map.

## Reproduce the finite checks

Use Python 3.8 or later with assertions enabled. The program uses only the
standard library, fixed seeds and data generated in memory. From this
directory run

```sh
python3 -I -B -W error verify.py
```

Success prints `All 25 finite test groups passed.` and returns exit status 0.
The two graph suites use different small-graph and formula representations.
The additional tests cover one-coordinate compilation, traversal of projected
queries, successors, balanced marks, binary maps and input transcripts.

| Selected finite comparisons | Count |
| --- | ---: |
| Pin and interval counts against direct evaluation | 20,360 |
| Nonempty fibers in the disjoint-core tests | 3,501 |
| Join batches in the first quotient suite | 53,224 |
| Compiled fibers compared with direct formula evaluation | 2,076 |
| Projected queries traversed to completion | 35 |
| Successor positions compared with direct scans | 282,125 |
| Deterministic marking trials on a four-element set system | 9,856 |
| Designated hits checked under binary maps | 34,440 |
| Proper sets of probed unordered graph pairs | 1,094 |
| Unread positions in equal-length tuple lists | 2,437 |

The graph tests use explicit distance oracles. Most quotient batches use
known class tables, with selected joins evaluated through the signed index.
The prefix tests use specified descriptions. The successor tests exhaust
all ordered triples of subsets on domains of size zero through four, then
check a long forbidden run. The trial and binary-map tests exercise the
two steps of the smaller-family proof separately. The program does not
implement the general search over descriptions, certify infinite-model
arguments, or measure asymptotic time or RAM delay.

## Source and license

All manuscript text, proofs, tables and references are in [main.tex](main.tex).
It uses standard LaTeX packages and requires no external bibliography, figures
or generated data. The paper and verification program are distributed under
[Creative Commons Attribution 4.0 International](LICENSE).
