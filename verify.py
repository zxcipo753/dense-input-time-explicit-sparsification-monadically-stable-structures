"""Finite checks for dense-input-time explicit sparsification.

Python 3.8 or later, standard library only. Two graph suites use different
representations and fixed random seeds. Separate tests check successors,
the balancing and separation steps, and the two input representations.
Exhaustive comparisons use full tables on small domains. These checks
do not establish asymptotic bounds or quantify over infinite models.
"""
import bisect
import itertools as it
import random
from collections import Counter, defaultdict, deque
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, gcd, prod
from random import Random


def small_subsets(values, limit):
    """Immutable keys of size at most limit, including the empty key."""
    items = sorted(values)
    for size in range(min(limit, len(items)) + 1):
        yield from map(frozenset, combinations(items, size))


class Successors:
    """Intersection lists and exclusion trees on finite named sets.

    Use Python dictionaries for the logical tables. No timing claim is
    inferred from the implementation of a dictionary lookup.
    """
    def __init__(self, vertices, sets, limit):
        self.sets = tuple(sets)
        self.limit = limit
        self.incident = {v: set() for v in vertices}
        for name, values in enumerate(sets):
            for v in values:
                self.incident[v].add(name)
        lists = defaultdict(list)
        for v in sorted(self.incident):
            for key in small_subsets(self.incident[v], limit):
                lists[key].append(v)
        self.lists = dict(lists)
        self.roots = {(key, i): self._build(key, i, frozenset())
                      for key, rows in self.lists.items() for i in range(len(rows))}

    def _count(self, key, excluded, a, b):
        total = 0
        for sub in small_subsets(excluded, len(excluded)):
            rows = self.lists.get(key | sub, ())
            size = bisect.bisect_right(rows, b) - bisect.bisect_left(rows, a)
            total += (-1 if len(sub) % 2 else 1) * size
        return total

    def _build(self, key, start, excluded):
        rows = self.lists[key]
        lo, hi = start, len(rows)
        while lo < hi:
            mid = (lo + hi) // 2
            count = self._count(key, excluded, rows[start], rows[mid])
            assert 0 <= count <= mid - start + 1
            if count:
                hi = mid
            else:
                lo = mid + 1
        children = {}
        if lo < len(rows) and len(key) + len(excluded) < self.limit:
            for name in self.incident[rows[lo]] - key - excluded:
                children[name] = self._build(key, start, excluded | {name})
        return lo, children

    def first(self, key, negative, start):
        assert key.isdisjoint(negative) and len(key | negative) <= self.limit
        rows = self.lists.get(key, ())
        if start >= len(rows):
            return len(rows)
        j, children = self.roots[key, start]
        depth = 0
        while j < len(rows):
            blocked = [name for name in negative if rows[j] in self.sets[name]]
            if not blocked:
                break
            j, children = children[min(blocked)]
            depth += 1
            assert depth <= len(negative)
        return j

    def answers(self, names, accepts):
        """Traverse disjoint truth cells and resume just after each hit."""
        for positive in small_subsets(names, len(names)):
            if accepts(positive):
                rows = self.lists.get(positive, ())
                negative = names - positive
                i = 0
                while i < len(rows):
                    j = self.first(positive, negative, i)
                    if j == len(rows):
                        break
                    yield rows[j]
                    i = j + 1


def successor_checks():
    # Include empty sets, equal sets with different names and unused names.
    tests = 0
    names = frozenset(range(3))
    for n in range(5):
        domain = frozenset(range(n))
        for sets in product(small_subsets(domain, n), repeat=3):
            index = Successors(domain, sets, 3)
            for positive in small_subsets(names, 3):
                rows = sorted(v for v in domain if all(v in sets[k] for k in positive))
                assert list(index.lists.get(positive, ())) == rows
                for negative in small_subsets(names - positive, 3):
                    assert index.first(positive, negative, len(rows)) == len(rows)
                    expected = len(rows)
                    for i in reversed(range(len(rows))):
                        if not any(rows[i] in sets[k] for k in negative):
                            expected = i
                        assert index.first(positive, negative, i) == expected
                        tests += 1
    assert tests == 282125
    # A long forbidden run with two successive blocking sets.
    runs = [frozenset(range(500)), frozenset(range(500, 999))]
    index = Successors(range(1000), runs, 2)
    assert list(index.answers(frozenset((0, 1)), lambda pos: not pos)) == [999]
    print("successor positions", tests)


def count_and_quotient_checks():
    """Weak reachability, local counts, core isolation and prefix transport."""
    stats = Counter()
    rng = random.Random(345101)
    INF = 10 ** 12


    def subsets(xs):
        xs = tuple(xs)
        return it.chain.from_iterable(it.combinations(xs, j) for j in range(len(xs) + 1))


    def graph(vertices, edges):
        a = {v: set() for v in sorted(vertices)}
        for x, y in edges:
            assert x != y
            a[x].add(y)
            a[y].add(x)
        return a


    def induce(a, vs):
        return {x: a[x].intersection(vs) for x in sorted(vs)}


    def all_graphs(n):
        for es in subsets(it.combinations(range(n), 2)):
            yield graph(range(n), es)


    def bfs(a, source, r=INF, allowed=None):
        d, prev = {source: 0}, {source: None}
        q = deque([source])
        while q:
            u = q.popleft()
            if d[u] == r:
                continue
            for v in sorted(a[u]):
                if v not in d and (allowed is None or v in allowed):
                    d[v] = d[u] + 1
                    prev[v] = u
                    q.append(v)
        return d, prev


    def floyd(a, internal):
        # Endpoints are unrestricted. Only pivot vertices may be interior.
        d = {u: {v: 0 if u == v else 1 if v in a[u] else INF for v in a}
             for u in a}
        for z in internal:
            for u in a:
                for v in a:
                    d[u][v] = min(d[u][v], d[u][z] + d[z][v])
        return d


    def paths(a, alive, start, length):
        # Independent listing of all short simple paths up to the first other live point.
        stack = [(start,)]
        while stack:
            p = stack.pop()
            for x in a[p[-1]].difference(p):
                if x in alive:
                    yield p + (x,)
                elif len(p) < length:
                    stack.append(p + (x,))


    def max_fan(ps):
        # Exact packing by the set of vertices used outside the common origin.
        dp = {frozenset(): ()}
        for p in ps:
            tail = frozenset(p[1:])
            for used, fam in list(dp.items()):
                if used.isdisjoint(tail) and len(dp.get(used | tail, ())) <= len(fam):
                    dp[used | tail] = fam + (p,)
        return max(dp.values(), key=len)


    def packing_check(a, alive, s):
        # Find a maximal short system, then trim independently optimized fans.
        U = set(alive)
        candidates = [p for v in U for p in paths(a, U, v, 2*s) if v < p[-1]]
        candidates.sort(key=lambda t: (-len(t), t))
        used, pairs = set(U), set()
        for p in candidates:
            pair = (p[0], p[-1])
            if pair not in pairs and used.isdisjoint(p[1:-1]):
                pairs.add(pair)
                used.update(p[1:-1])
        assert len(used) <= len(U) + (2*s-1)*len(pairs)
        fans, short = {}, []
        for v in U:
            ps = list(paths(a, U, v, s))
            fam = max_fan(ps)
            meet = set().union(*(p[1:] for p in fam))
            assert len(meet) <= s*len(fam)
            assert all(meet.intersection(p[1:]) for p in ps)
            fans[v] = len(fam)
            for p in fam:
                j = next(i for i in range(1, len(p)) if p[i] in used)
                short.append(p[:j+1])
        groups = defaultdict(list)
        endpoints = Counter()
        for p in short:
            endpoints[tuple(sorted((p[0], p[-1])))] += 1
            for z in p[1:-1]:
                assert z not in used
                groups[z].append(p[0])
        omega = max(len(L) for L in subsets(sorted(U))
                    if all(uv in pairs for uv in it.combinations(L, 2)))
        for origins in groups.values():
            assert len(origins) == len(set(origins)) <= omega
            assert all(uv in pairs for uv in it.combinations(sorted(origins), 2))
        assert all(v <= 2 for v in endpoints.values())
        selected, blocked = set(), set()
        for p in short:
            pair = tuple(sorted((p[0], p[-1])))
            if pair not in selected and blocked.isdisjoint(p[1:-1]):
                selected.add(pair)
                blocked.update(p[1:-1])
        assert sum(fans.values()) == len(short)
        assert len(short) <= (2+(s-1)*(omega-1))*len(selected)
        assert blocked.isdisjoint(used)
        stats["packing"] += 1
        return fans


    def thresholds(n, r, K):
        T = [0]
        for j in range(1, r + 1):
            T.append(min(n, K*(1+T[-1])**(j-1)))
        return T


    def order(a, R, audit=False, fans=None):
        # Fill algorithm, with sorted scans in place of balanced sets in small replays.
        # Simple paths suffice. Longer radii have the same live distances.
        n = len(a)
        r = max(1, min(R, n))
        K = 1
        work = 0
        while True:
            T = thresholds(n, r, K)
            adj = {v: {u: 1 for u in a[v]} for v in a}
            deg = {v: [0]+[len(a[v])]*r for v in a}
            good = set()
            removed = []

            def refresh(v):
                if all(d <= t for d, t in zip(deg[v], T)):
                    good.add(v)
                else:
                    good.discard(v)

            for v in adj:
                refresh(v)
            attempts = 0
            while adj:
                if audit:
                    d = floyd(a, removed)
                    for x in adj:
                        expect = {y: d[x][y] for y in adj if x != y and d[x][y] <= r}
                        assert adj[x] == expect
                        for j in range(1, r+1):
                            actual = sum(e <= j for e in expect.values())
                            assert actual == deg[x][j]
                            if fans is not None:
                                f = fans[frozenset(adj), j][x]
                                assert actual <= j*f*(1+T[j-1])**(j-1)
                        assert (x in good) == all(i <= t for i, t in zip(deg[x], T))
                    stats["fill_states"] += 1
                if not good:
                    if fans is not None:
                        av = max(Fraction(sum(fans[frozenset(adj), j].values()), len(adj))
                                 for j in range(1, r+1))
                        assert K <= av*sum(range(1, r+1))
                    stats["restarts"] += 1
                    break
                z = min(good)
                N = adj[z]
                good.remove(z)
                assert len(N) <= T[r]
                for u, v in it.combinations(N, 2):
                    attempts += 1
                    new = N[u]+N[v]
                    old = adj[u].get(v, r+1)
                    if new < old:
                        adj[u][v] = adj[v][u] = new
                        for j in range(new, old):
                            deg[u][j] += 1
                            deg[v][j] += 1
                for v, length in N.items():
                    del adj[v][z]
                    for j in range(length, r+1):
                        deg[v][j] -= 1
                    refresh(v)
                del adj[z]
                removed.append(z)
            work += attempts
            assert attempts <= len(removed)*comb(T[r], 2)
            if not adj:
                assert work <= K.bit_length()*n*comb(T[r], 2)
                assert K <= 2*max(n, 1)
                stats["orders"] += 1
                return list(reversed(removed)), T[-1]
            K *= 2
            assert K <= 2*max(1, n)


    class Cover:
        def __init__(self, a, b, audit=False):
            R = 3*b
            pi, t = order(a, R, audit)
            self.pi = pi
            idx = {x: i for i, x in enumerate(pi)}
            W = {x: {} for x in a}
            clusters, pred, cores = {}, {}, defaultdict(set)
            scanned = 0
            for i, c in enumerate(pi):
                allow = set(pi[i:])
                dist, pred[c] = bfs(a, c, R, allow)
                if audit:
                    truth = floyd(a, allow)
                    assert dist == {x: truth[x][c] for x in allow if truth[x][c] <= R}
                clusters[c] = set(dist)
                for x in dist:
                    W[x][c] = dist[x]
                    scanned += len(a[x])
            self.w = w = max(map(len, W.values()), default=0)
            assert scanned <= w*sum(map(len, a.values()))
            assert w <= (1+t)**min(R, max(1, len(a)))
            owner = {}
            for x in a:
                owner[x] = min((v for v, l in W[x].items() if l <= 2*b), key=idx.get)
                cores[owner[x]].add(x)
            assert sum(map(len, cores.values())) == len(a)
            assert sum(map(len, clusters.values())) <= len(a)*w
            self.groups = [(c, frozenset(cores[c]), frozenset(clusters[c]))
                           for c in sorted(cores)]
            self.pred = pred
            self.owner = owner
            for x in a:
                d = bfs(a, x, 2*b)[0]
                assert min(d, key=idx.get) == owner[x]
                ball = {y for y in d if d[y] <= b}
                assert ball <= clusters[owner[x]]
                assert {owner[y] for y in ball} <= set(W[x])
            stats["covers"] += 1
            stats["overlapping"] += sum(len(C) for _, _, C in self.groups) > len(a)

        def path(self, c, end):
            p = [end]
            while p[-1] != c:
                p.append(self.pred[c][p[-1]])
            return tuple(reversed(p))


    class Frame:
        """Per-node graph, deletion history, and independently computed distance oracle."""
        def __init__(self, a, b, history=(), taken=()):
            self.a = a
            self.V = frozenset(a)
            self.dist = {x: bfs(a, x)[0] for x in a}
            self.b = b
            self.cv = Cover(a, b)
            self.children = []
            for c, P, C in self.cv.groups:
                killed = {c}
                fresh = []
                for i, (prev, ctr) in enumerate(history):
                    path = prev.cv.path(ctr, c)
                    assert len(path) <= 3*b+1 and len(path) == len(set(path))
                    assert all(v in prev.a[u] for u, v in zip(path, path[1:]))
                    for j, prior in taken:
                        if j < i:
                            assert set(path).isdisjoint(prior)
                    killed.update(path)
                    fresh.append((len(history), path))
                S = frozenset(killed & C)
                assert c in S and len(S) <= 1+len(history)*(3*b+1)
                intact = induce(a, C)
                child = Frame(induce(a, C-S), b, history+((self, c),), taken+tuple(fresh))
                assert len(child.a) < len(a)
                old = {v: bfs(intact, v)[0] for v in S}
                self.children.append((P, C, S, child, old))
                stats["path_deletions"] += len(S) > 1
            self.mass = len(a) + sum(ch.mass for _, _, _, ch, _ in self.children)
            self.depth = max((1+ch.depth for _, _, _, ch, _ in self.children), default=0)
            self.width = max([self.cv.w] + [ch.width for _, _, _, ch, _ in self.children])
            assert self.mass <= len(a)*sum(self.width**j for j in range(self.depth+1))


    def check_order():
        for n in range(1, 5):
            for a in all_graphs(n):
                fs = {(frozenset(U), s): packing_check(a, U, s)
                      for U in subsets(a) if U for s in range(1, min(3, n)+1)}
                order(a, 3, True, fs)
                # Test the shorter-radius suffix estimate with the actual
                # preceding maximum for every elimination history, even bad ones.
                for pi in it.permutations(a):
                    earlier = [0]*4
                    for j, pivot in enumerate(pi):
                        U = frozenset(pi[j:])
                        dist = floyd(a, pi[:j])
                        for k in range(1, min(3, n)+1):
                            limit = (1+earlier[k-1])**(k-1)
                            for x in pi[:j]:
                                assert sum(dist[x][y] < k for y in U) <= limit
                            for v in U:
                                count = sum(dist[v][y] <= k for y in U if v != y)
                                assert count <= k*fs[U, k][v]*limit
                                stats["suffix_bounds"] += 1
                        for k in range(1, min(3, n)+1):
                            earlier[k] = max(earlier[k], sum(dist[pivot][y] <= k
                                                             for y in U if pivot != y))
                Cover(a, 1, True)
                Cover(a, 2, True)
        for a in all_graphs(5):
            Cover(a, 1, True)
        for n in range(5, 9):
            for _ in range(12):
                a = graph(range(n), [uv for uv in it.combinations(range(n), 2)
                                     if rng.random() < 0.35])
                for s in (2, 3, 4):
                    U = rng.sample(list(a), rng.randint(1, n))
                    packing_check(a, U, s)
                Cover(a, 2, True)
        # A poorly ordered star, and a clique that forces trial restarts.
        for n in (4, 7, 17):
            a = graph(range(n), [(0, v) for v in range(1, n)])
            cv = Cover(a, 1, True)
            assert cv.pi[0] in a and cv.w <= 3
            order(graph(range(n), it.combinations(range(n), 2)), 3, True)
        assert stats["restarts"] and stats["overlapping"]


    # A small relational language. Vertices are nonnegative integers. Variable
    # names are strings. Marks are actual immutable sets of vertex identities.
    def D(x, y, t=0):
        if x == y:
            return True
        return ("d", min(x, y), max(x, y), t)


    def M(x, S):
        S = frozenset(S)
        return ("m", x, S) if S else False


    def E(x, y):
        return And(D(x, y, 1), Not(D(x, y)))


    def Not(f):
        if isinstance(f, bool):
            return not f
        return f[1] if f[0] == "n" else ("n", f)


    def combine(op, fs):
        vals = []
        zero = op == "or"
        seen = set()
        for f in fs:
            if isinstance(f, bool):
                if f == zero:
                    return zero
                continue
            for g in f[1:] if f[0] == op else [f]:
                if Not(g) in seen:
                    return zero
                if g not in seen:
                    seen.add(g)
                    vals.append(g)
        if not vals:
            return not zero
        return vals[0] if len(vals) == 1 else (op, *vals)


    def And(*fs):
        return combine("and", fs)


    def Or(*fs):
        return combine("or", fs)


    def Ex(z, f):
        return ("ex", z, f) if f is not False else False


    @lru_cache(None)
    def free(f):
        if isinstance(f, bool):
            return frozenset()
        if f[0] in ("bit", "n"):
            return free(f[1])
        if f[0] == "d":
            return frozenset(f[1:3])
        if f[0] == "m":
            return frozenset([f[1]])
        if f[0] == "ex":
            return free(f[2]) - {f[1]}
        return frozenset().union(*(free(g) for g in f[1:]))


    def holds(g, f, arg):
        # Direct FO semantics on the full current graph, independent of all plans.
        if isinstance(f, bool):
            return f
        op = f[0]
        if op == "d":
            return g.dist[arg[f[1]]].get(arg[f[2]], INF) <= f[3]
        if op == "m":
            return arg[f[1]] in f[2]
        if op == "ex":
            return any(holds(g, f[2], {**arg, f[1]: v}) for v in g.a)
        if op == "and":
            return all(holds(g, t, arg) for t in f[1:])
        if op == "or":
            return any(holds(g, t, arg) for t in f[1:])
        if op == "n":
            return not holds(g, f[1], arg)
        assert op == "bit"
        return holds(g, f[1], arg)


    def translate(f, child, old, fixed):
        # Marks in old are distances from precisely the deleted vertices of the
        # intact cluster. Variables missing from fixed lie in the child.
        if isinstance(f, bool):
            return f
        op = f[0]
        if op == "m":
            _, x, S = f
            return (fixed[x] in S) if x in fixed else M(x, S & child.V)
        if op == "d":
            _, x, y, t = f

            def near(u, s, h):
                if u in fixed:
                    return old[s].get(fixed[u], INF) <= h
                return M(u, (v for v in child.a if old[s].get(v, INF) <= h))

            if x in fixed:
                return near(y, fixed[x], t)
            if y in fixed:
                return near(x, fixed[y], t)
            through = [And(near(x, s, h), near(y, s, t-h))
                       for s in old for h in range(t+1)]
            return Or(D(x, y, t), *through)
        if op == "ex":
            _, z, h = f
            assert z not in fixed
            return Or(Ex(z, translate(h, child, old, fixed)),
                      *(translate(h, child, old, {**fixed, z: v}) for v in old))
        assert op in ("and", "or", "n")
        fn = {"and": And, "or": Or, "n": Not}[op]
        return fn(*(translate(h, child, old, fixed) for h in f[1:]))


    def bit(f, d):
        if isinstance(f, bool):
            return f
        if f[0] == "d":
            assert f[3] <= d
        elif len(free(f)) > 1:
            f = And(f, *(D(x, y, d) for x, y in it.combinations(sorted(free(f)), 2)))
        return ("bit", f) if not isinstance(f, bool) else f


    def leaves(f):
        if isinstance(f, bool):
            return set()
        if f[0] == "bit":
            return {f[1]}
        return set().union(*(leaves(t) for t in f[1:]))


    def replace(f, rule):
        if isinstance(f, bool):
            return f
        if f[0] == "bit":
            return rule(f[1])
        return {"and": And, "or": Or, "n": Not}[f[0]](*(replace(t, rule) for t in f[1:]))


    def dnf(f, truth=True):
        if isinstance(f, bool):
            return [()] if f == truth else []
        if f[0] == "bit":
            return [((f[1], truth),)]
        if f[0] == "n":
            return dnf(f[1], not truth)
        pieces = [dnf(t, truth) for t in f[1:]]
        if (f[0] == "and") == truth:
            return [sum(parts, ()) for parts in it.product(*pieces)]
        return list(it.chain.from_iterable(pieces))


    def pick(g, U, radius, count):
        chosen = []
        for v in sorted(U):
            if all(g.dist[v].get(c, INF) > radius for c in chosen):
                chosen.append(v)
                if len(chosen) == count:
                    break
        assert len(chosen) == count or all(any(g.dist[v].get(c, INF) <= radius
                                               for c in chosen) for v in U)
        return chosen


    def ball(g, v, radius):
        return frozenset(x for x, l in g.dist[v].items() if l <= radius)


    def sign(f, val):
        return f if val else Not(f)


    @lru_cache(None)
    def local_array(g, f, z, budget):
        # f is local at this point. Obtain its unary array from child plans.
        ans = set()
        for P, C, S, ch, old in g.children:
            if P-S:
                h = translate(f, ch, old, {})
                test = plan(ch, h, ((z, ch.V),), budget)
                ans.update(v for v in P-S if test.query({z: v}, None))
            for v in S & P:
                h = translate(f, ch, old, {z: v})
                if plan(ch, h, (), budget).total:
                    ans.add(v)
        assert ans == {v for v in g.a if holds(g, f, {z: v})}
        stats["local_arrays"] += 1
        return frozenset(ans)


    @lru_cache(None)
    def localize(g, f, budget, j=0):
        d0 = 8**(budget-j)
        assert budget >= j
        if isinstance(f, bool):
            return f
        if f[0] in ("d", "m"):
            return bit(f, d0)
        if f[0] in ("and", "or", "n"):
            return {"and": And, "or": Or, "n": Not}[f[0]](
                *(localize(g, t, budget, j) for t in f[1:]))
        _, z, sub = f
        assert f[0] == "ex"
        d = d0//8
        child = localize(g, sub, budget, j+1)
        disjunction = []
        for clause in dnf(child):
            keep = And(*(sign(("bit", h), val) for h, val in clause if z not in free(h)))
            use = [(h, val) for h, val in clause if z in free(h)]
            names = sorted(set().union(*(free(h) for h, _ in use)) - {z})
            cases = []
            for anchor in names:
                for retained in subsets(names):
                    J = set(retained)
                    if anchor not in J:
                        continue
                    if any(val and not free(h) <= J | {z} for h, val in use):
                        continue
                    tests = And(*(sign(h, val) for h, val in use if free(h) <= J | {z}))
                    inside = And(*(D(anchor, x, 2*d) for x in J),
                                 Ex(z, And(D(anchor, z, d), tests)))
                    outside = And(*(Not(bit(D(anchor, x, 2*d), d0)) for x in names if x not in J))
                    cases.append(And(outside, bit(inside, d0)))
                    stats["near_cases"] += 1
            if not any(val and free(h) != {z} for h, val in use):
                unary = And(*(sign(h, val) for h, val in use if free(h) == {z}))
                U = local_array(g, unary, z, budget)
                chosen = pick(g, U, 2*d, len(names)+1)
                if len(chosen) > len(names):
                    cases.append(True)
                    stats["far_scattered"] += 1
                else:
                    for c in chosen:
                        V = ball(g, c, 3*d)
                        B = U & ball(g, c, 2*d)
                        for subset in subsets(names):
                            J = set(subset)
                            outside = And(*(Not(bit(M(x, V), d0)) for x in names if x not in J))
                            inside = And(*(M(x, V) for x in J),
                                         Ex(z, And(M(z, B), *(Not(D(z, x, d)) for x in J))))
                            cases.append(And(outside, bit(inside, d0) if J else bool(B)))
                            stats["far_covered"] += 1
            disjunction.append(And(keep, Or(*cases)))
        return Or(*disjunction)


    # Signed multilinear expansion. The scalar key is the empty monomial.
    UNIT = frozenset()


    def times(P, Q):
        out = Counter()
        for a, x in P.items():
            for b, y in Q.items():
                out[a | b] += x*y
        return {a: x for a, x in out.items() if x}


    def complement(P):
        out = {a: -x for a, x in P.items()}
        out[UNIT] = 1+out.get(UNIT, 0)
        return {a: x for a, x in out.items() if x}


    @lru_cache(None)
    def polynomial(f):
        if isinstance(f, bool):
            return {UNIT: 1} if f else {}
        if f[0] == "bit":
            return {frozenset([f[1]]): 1}
        if f[0] == "n":
            return complement(polynomial(f[1]))
        P = {UNIT: 1}
        for sub in f[1:]:
            Q = polynomial(sub)
            P = times(P, Q if f[0] == "and" else complement(Q))
        return P if f[0] == "and" else complement(P)


    def prod(values):
        v = 1
        for x in values:
            v *= x
        return v


    class Gate:
        """Signed sums, products, singleton/allowed sets and marginal prefix arrays."""
        def __init__(self, kind, names, terms=(), data=None):
            self.kind = kind
            self.X = frozenset(names)
            self.terms = tuple(terms)
            self.index = defaultdict(list)
            self.arr = {}
            values = {x: Counter() for x in self.X}
            if kind == "constant":
                self.total = int(data)
                assert not self.X or not data
            elif kind == "set":
                x, = self.X
                values[x].update(data)
                self.total = len(data)
            elif kind == "product":
                self.total = prod(c.total for c in self.terms)
                assert sum(len(c.X) for c in self.terms) == len(self.X)
                assert self.X == frozenset().union(*(c.X for c in self.terms))
                for j, sub in enumerate(self.terms):
                    scale = prod(c.total for i, c in enumerate(self.terms) if i != j)
                    for x in sub.X:
                        for v, t in sub.points(x):
                            values[x][v] = scale*t
            else:
                assert kind in ("sum", "clusters")
                self.total = 0
                for j, (coeff, sub, cluster) in enumerate(self.terms):
                    assert sub.X == self.X
                    self.total += coeff*sub.total
                    if cluster is not None:
                        for v in cluster:
                            self.index[v].append(j)
                    for x in sub.X:
                        for v, t in sub.points(x):
                            assert cluster is None or v in cluster
                            values[x][v] += coeff*t
            for x, co in values.items():
                vs = sorted(co)
                sums = [0]
                for v in vs:
                    sums.append(sums[-1]+co[v])
                assert sums[-1] == self.total
                self.arr[x] = vs, sums
            stats["gates"] += 1

        def points(self, x):
            vs, sums = self.arr[x]
            for j, v in enumerate(vs):
                yield v, sums[j+1]-sums[j]

        def query(self, pins, interval):
            assert set(pins) <= self.X
            assert interval is None or interval[0] in self.X-set(pins)
            if not pins:
                if interval is None:
                    return self.total
                x, lo, hi = interval
                vs, sums = self.arr[x]
                return sums[bisect.bisect_left(vs, hi)]-sums[bisect.bisect_left(vs, lo)]
            # A missing entry means structural absence, even for signed sums.
            for name, value in pins.items():
                keys = self.arr[name][0]
                pos = bisect.bisect_left(keys, value)
                if pos == len(keys) or keys[pos] != value:
                    return 0
            if len(pins) == 1 and interval is None:
                (x, v), = pins.items()
                return self.query({}, (x, v, v+1))
            if self.kind == "constant":
                return self.total
            if self.kind == "product":
                return prod(c.query({x: v for x, v in pins.items() if x in c.X},
                                    interval if interval and interval[0] in c.X else None)
                            for c in self.terms)
            if self.kind == "clusters":
                ids = self.index.get(next(iter(pins.values())), ())
                stats["skipped_clusters"] += len(self.terms) - len(ids)
            else:
                ids = range(len(self.terms))
            return sum(self.terms[i][0]*self.terms[i][1].query(pins, interval) for i in ids)

        def enumerate(self, names, n):
            assert set(names) == self.X
            out = []
            probes = 0

            def visit(j, lo, hi, pins):
                nonlocal probes
                if j == len(names):
                    out.append(tuple(pins[x] for x in names))
                    return
                x = names[j]
                value = self.query(pins, (x, lo, hi))
                probes += 1
                assert value >= 0
                if not value:
                    return
                if hi-lo == 1:
                    visit(j+1, 0, n, {**pins, x: lo})
                else:
                    mid = (hi+lo)//2
                    visit(j, lo, mid, pins)
                    visit(j, mid, hi, pins)

            if self.total:
                visit(0, 0, n, {})
            assert len(out) == self.total
            assert probes <= 1+len(names)*self.total*(1+2*max(n-1, 0).bit_length())
            return out


    def components(names, monomial):
        todo = set(names)
        while todo:
            current = {min(todo)}
            while True:
                reached = current.union(*(free(f) for f in monomial if free(f) & current))
                if reached == current:
                    break
                current = reached
            yield sorted(current), sorted((h for h in monomial if free(h) & current), key=repr)
            todo -= current


    def connected(g, tests, domains, budget):
        X = sorted(domains)
        anchor = X[0]
        if not tests:
            assert len(X) == 1
            return Gate("set", X, data=domains[anchor])
        h = And(*tests)
        sums = []
        for P, C, S, ch, old in g.children:
            allowed = {x: domains[x] & (P if x == anchor else C) for x in X}
            if not all(allowed.values()):
                continue
            pieces = []
            options = [list(sorted(allowed[x] & S)) + ([None] if allowed[x]-S else [])
                       for x in X]
            for split in it.product(*options):
                fixed = {x: v for x, v in zip(X, split) if v is not None}
                keep = tuple((x, allowed[x]-S) for x in X if x not in fixed)
                tr = translate(h, ch, old, fixed)
                below = plan(ch, tr, keep, budget)
                factors = [Gate("set", (x,), data=[v]) for x, v in fixed.items()]
                if len(fixed) != len(set(fixed.values())):
                    stats["coincident_deleted"] += 1
                pieces.append((1, Gate("product", X, [below]+factors), None))
            sums.append((1, Gate("sum", X, pieces), C))
        result = Gate("clusters", X, sums)
        assert all(len(ids) <= g.cv.w for ids in result.index.values())
        return result


    @lru_cache(None)
    def plan(g, f, restrictions, budget):
        dom = dict(restrictions)
        assert free(f) <= dom.keys()
        if not all(dom.values()):
            return Gate("constant", dom, data=0)
        localized = localize(g, f, budget)
        if not dom:
            assert isinstance(localized, bool)
            return Gate("constant", (), data=int(localized))
        terms = []
        for monomial, c in polynomial(localized).items():
            if c < 0:
                stats["negative"] += 1
            factors = [connected(g, hs, {x: dom[x] for x in xs}, budget)
                       for xs, hs in components(dom, monomial)]
            terms.append((c, Gate("product", dom, factors), None))
        return Gate("sum", dom, terms)


    def clear():
        for f in (localize, polynomial, local_array, plan, free, isolate):
            f.cache_clear()


    def check_formula(g, f, names, q, intervals=True, masks=None):
        # Independent exhaustive tuple oracle, with a second localization comparison.
        masks = masks or {}
        dom = tuple((x, masks.get(x, g.V)) for x in names)
        localized = localize(g, f, q)
        matches = []
        for row in it.product(*(sorted(vals) for _, vals in dom)):
            arg = dict(zip(names, row))
            actual = holds(g, f, arg)
            assert actual == holds(g, localized, arg)
            polyvalue = sum(c*int(all(holds(g, t, arg) for t in mon))
                            for mon, c in polynomial(localized).items())
            assert polyvalue == actual
            if actual:
                matches.append(row)
            stats["semantic_rows"] += 1
        tree = plan(g, f, dom, q)
        n = max(g.a, default=-1)+1
        assert tree.total == len(matches)
        assert tree.enumerate(names, n) == matches
        if intervals:
            for pinned in subsets(range(len(names))):
                for row in it.product(g.a, repeat=len(pinned)):
                    pins = {names[i]: v for i, v in zip(pinned, row)}
                    sub = [t for t in matches if all(t[i] == v for i, v in zip(pinned, row))]
                    assert tree.query(pins, None) == len(sub)
                    for j, name in enumerate(names):
                        if j not in pinned:
                            for lo in range(n+1):
                                for hi in range(lo, n+1):
                                    expect = sum(lo <= t[j] < hi for t in sub)
                                    assert tree.query(pins, (name, lo, hi)) == expect
                                    stats["range_tests"] += 1
        stats["queries"] += 1
        return matches


    def check_translation():
        class Raw:
            def __init__(self, a):
                self.a = a
                self.V = frozenset(a)
                self.dist = floyd(a, a)

        for a in all_graphs(4):
            g = Raw(a)
            for U in subsets(a):
                S = g.V - set(U)
                old = {s: g.dist[s] for s in S}
                ch = Raw(induce(a, set(U)))
                for t in range(4):
                    for x, y in it.product(a, repeat=2):
                        f = D("x", "y", t)
                        arg = {"x": x, "y": y}
                        h = translate(f, ch, old, {k: v for k, v in arg.items() if v in S})
                        assert holds(g, f, arg) == holds(ch, h, arg)
                        if x in U and y in U and ch.dist[x][y] > t >= g.dist[x][y]:
                            stats["lost_paths"] += 1
                        stats["distance_checks"] += 1
                f = Ex("z", And(E("x", "z"), M("z", {0, 2}), Not(D("y", "z"))))
                for x, y in it.product(a, repeat=2):
                    arg = {"x": x, "y": y}
                    h = translate(f, ch, old, {k: v for k, v in arg.items() if v in S})
                    assert holds(g, f, arg) == holds(ch, h, arg)
        assert stats["lost_paths"]


    def radius(q, p):
        d = 8**q
        r = sum(8**i for i in range(q+1))
        return max(2*d, r+max(1, p)*d)


    def check_counts():
        x, y, z, w = "x", "y", "z", "w"
        red = {0, 2, 4}
        base = [E(x, y), Not(E(x, y)), Or(M(x, red), D(x, y)),
                And(E(x, y), Not(D(x, z)), Or(E(y, z), M(z, red))),
                Or(Not(E(y, z)), And(E(x, z), M(y, red))), And(D(x, y), D(y, z)),
                Or(D(x, z), E(y, z), M(x, red)), True, False]
        quant = [Ex(z, And(E(x, z), E(y, z), M(z, red))),
                 Ex(z, And(Not(D(z, x, 1)), Not(D(z, y, 1)), M(z, red))),
                 Not(Ex(z, And(E(x, z), Not(M(z, red))))),
                 Ex(z, Or(E(x, z), D(z, y))), Ex(z, M(z, red)),
                 Ex(z, And(Not(D(z, x)), E(z, y), Not(M(x, red))))]
        for n in range(5):
            for i, a in enumerate(all_graphs(n)):
                g = Frame(a, radius(0, 3))
                for j, f in enumerate(base):
                    if n == 4 and i > 7 and j != i % len(base):
                        continue
                    X = tuple(sorted(free(f))) or (x,)
                    if j == 0:
                        X = (z, x, y)
                    check_formula(g, f, X, 0, i < 2, {y: g.V-{1}} if j == 4 else {})
                if i < 7 or i % 11 == 0:
                    g = Frame(a, radius(1, 2))
                    for f in quant:
                        check_formula(g, f, tuple(sorted(free(f))), 1, i < 1)
                    if i < 4:
                        h = Frame(a, radius(2, 2))
                        for f in (Ex(z, And(E(x, z), Not(Ex(w, And(E(z, w), M(w, red)))))),
                                  Not(Ex(z, Not(Ex(w, E(z, w)))))):
                            check_formula(h, f, tuple(sorted(free(f))), 2)
                clear()
        # A connected long path and a highly overlapping collection of tiny stars.
        for a in [graph(range(13), [(i, i+1) for i in range(12)]),
                  graph(range(15), [(i-i%3, i) for i in range(15) if i%3])]:
            g = Frame(a, radius(0, 3))
            for f in [And(E(x, y), E(y, z), Not(D(x, z))),
                      And(Not(E(x, y)), Or(M(x, red), M(y, red))),
                      Or(And(E(x, y), M(z, red)), And(E(x, z), E(y, z)))]:
                check_formula(g, f, tuple(sorted(free(f))), 0, False)
            clear()
        assert all(stats[s] for s in ("negative", "near_cases", "far_scattered",
                                      "far_covered", "skipped_clusters", "coincident_deleted"))


    # Construct selectors without iterating over parameter tuples. Enumeration
    # of the tuples occurs only in check_family, the separate oracle below.
    def Hbound(n, s):
        return 4*(1+s*(n+1).bit_length())


    def set_order(S):
        return len(S), tuple(sorted(S))


    def slot_union(lists, s):
        n = len(lists)
        if not n:
            return set()
        width = max(map(len, lists))
        result = set()
        # Larger moduli only repeat empty and singleton index classes.
        for t in range(1, min(n, Hbound(n, s))+1):
            for j in range(width):
                buckets = defaultdict(set)
                for i, choices in enumerate(lists):
                    if j < len(choices):
                        assert buckets[i % t].isdisjoint(choices[j])
                        buckets[i % t].update(choices[j])
                result.update(frozenset(U) for U in buckets.values() if U)
        H = Hbound(n, s)
        assert len(result) <= width*H*(H+1)//2
        return result


    @lru_cache(None)
    def isolate(g, f, y, params, q):
        assert free(f) <= set(params) | {y}
        if not g.a or f is False:
            return ()
        lf = localize(g, f, q)
        k = len(params)
        others = sorted((h for h in leaves(lf) if y not in free(h)), key=repr)
        output = set()
        cases = []
        for bits in it.product([False, True], repeat=len(others)):
            values = dict(zip(others, bits))
            unary = replace(lf, lambda h: values[h] if y not in free(h)
                            else h if free(h) == {y} else False)
            U = local_array(g, unary, y, q)
            centers = pick(g, U, 2*8**q, k+1)
            output.update(frozenset([c]) for c in centers)
            if len(centers) <= k:
                cases.append(values)
            else:
                stats["singleton_branches"] += 1
        if not cases:
            return tuple(sorted(output, key=set_order))
        local = []
        for P, C, S, ch, old in g.children:
            pool = {frozenset([v]) for v in P & S}
            if P-S:
                for values in cases:
                    for J in subsets(params):
                        keep = set(J) | {y}
                        parent = replace(lf, lambda h: values[h] if y not in free(h)
                                         else h if free(h) <= keep else False)
                        if parent is False:
                            continue
                        for vals in it.product([None]+sorted(S), repeat=len(J)):
                            fixed = {x: u for x, u in zip(J, vals) if u is not None}
                            h = And(translate(parent, ch, old, fixed), M(y, P-S))
                            surviving = tuple(x for x in J if x not in fixed and x in free(h))
                            sub = isolate(ch, h, y, surviving, q)
                            pool.update(Z & P for Z in sub if Z & P)
                            stats["selector_descents"] += 1
            assert all(L <= P for L in pool)
            local.append(tuple(sorted(pool, key=set_order)))
        s = max(1, 2*k*g.cv.w)
        output.update(slot_union(local, s))
        assert all(L <= g.V for L in output)
        return tuple(sorted(output, key=set_order))


    def check_family(g, f, y, params, q):
        sets = isolate(g, f, y, params, q)
        d = 8**q
        lf = localize(g, f, q)
        for row in it.product(g.a, repeat=len(params)):
            a = dict(zip(params, row))
            F = {v for v in g.a if holds(g, f, {**a, y: v})}
            assert F == {v for v in g.a if holds(g, lf, {**a, y: v})}
            far = replace(lf, lambda h: holds(g, h, a) if y not in free(h)
                          else h if free(h) == {y} else False)
            U = {v for v in g.a if holds(g, far, {y: v})}
            chosen = pick(g, U, 2*d, len(params)+1)
            if len(chosen) > len(params):
                assert any(v in F for v in chosen)
            else:
                cover = set().union(*(ball(g, v, d) for v in row),
                                    *(ball(g, v, 2*d) for v in chosen))
                assert F <= cover
                occ = {g.cv.owner[v] for v in F}
                assert len(occ) <= 2*len(params)*g.cv.w
                stats["multicore_fibers"] += len(occ) >= 2
            if F:
                assert any(len(F & Z) == 1 for Z in sets), (g.a, f, a, F, sets)
                stats["hit_fibers"] += 1
                stats["multiple"] += len(F) > 1
            else:
                stats["empty_fibers"] += 1
        return sets


    def check_residues():
        for n in list(range(1, 50))+[113, 501, 10007, 10**6]:
            for s in (1, 2, 3, 5, 10):
                H = Hbound(n, s)
                lcm = 1
                for j in range(1, H+1):
                    lcm = lcm*j // gcd(lcm, j)
                assert all(lcm % comb(H, j) == 0 for j in range(H+1))
                assert lcm*(H+1) >= 2**H > (H+1)*(n+2)**(s-1)
                stats["lcm"] += 1
        for A in subsets(range(12)):
            for c in A:
                assert any(all(v == c or (v-c) % t for v in A)
                           for t in range(1, Hbound(12, len(A))+1))
                stats["residue_targets"] += 1
        # No singleton slots in this test at all. Isolation comes from combining
        # separate core lists, with independent permutations and unequal lengths.
        n = 307
        lists = []
        occupied = [5, 24, 62, 79]
        for i in range(n):
            pool = [frozenset([3*i, 3*i+1]), frozenset([3*i+1, 3*i+2])]
            if i % 3:
                pool.append(frozenset([3*i, 3*i+2]))
            rng.shuffle(pool)
            lists.append(pool)
        family = slot_union(lists, 4)
        for choices in it.product(range(3), repeat=4):
            F = {3*i+j for i, missing in zip(occupied, choices) for j in range(3) if j != missing}
            assert not any(len(Z) < 2 for Z in family)
            for i in occupied:
                assert any(len(Z & F) == 1 and next(iter(Z & F))//3 == i for Z in family)
                stats["slot_targets"] += 1


    def check_selectors():
        y, x, t, z = "y", "x", "t", "z"
        # For every parameter there is a successful singleton. No singleton
        # succeeds for every parameter, even though all points are far apart.
        g = Frame(graph(range(4), []), radius(0, 2))
        fam = check_family(g, Not(D(x, y)), y, (x,), 0)
        fibers = [g.V-{i} for i in g.a]
        assert all(any(len(F & L) == 1 for L in fam) for F in fibers)
        assert not any(all(len(F & L) == 1 for F in fibers) for L in fam)
        assert not set.intersection(*(set(F) for F in fibers))
        clear()
        red = {0, 1, 4, 6}
        fs = [E(y, x), Not(E(y, x)), Or(D(y, x), M(y, red)),
              And(M(y, red), Not(D(y, x)), Not(D(y, t))),
              Or(And(E(x, y), E(t, y)), And(M(x, red), D(y, t))),
              And(Not(E(y, x)), Not(E(y, t)), E(x, t)), M(y, red)]
        for n in range(5):
            for i, a in enumerate(all_graphs(n)):
                g = Frame(a, radius(0, 3))
                for f in fs if i < 7 else [fs[i % len(fs)]]:
                    check_family(g, f, y, tuple(sorted(free(f)-{y})), 0)
                if i < 5 or i % 13 == 0:
                    h = Frame(a, radius(1, 2))
                    for f in [Ex(z, And(E(z, x), E(z, y))),
                              Ex(z, And(Not(D(z, x, 1)), Not(D(z, y, 1)), M(z, red)))]:
                        check_family(h, f, y, (x,), 1)
                clear()
        a = graph(range(24), [(i, i+1) for i in range(0, 24, 2)])
        g = Frame(a, radius(0, 3))
        for f in [Or(D(x, y), D(t, y)), And(E(x, y), Not(D(y, t))),
                  Or(E(x, y), E(t, y)), And(Not(E(y, x)), M(y, red))]:
            check_family(g, f, y, (x, t), 0)
        clear()
        g = Frame(graph(range(13), [(i, i+1) for i in range(12)]), radius(0, 3))
        assert len(g.cv.groups) > 1 and sum(len(C) for _, _, C in g.cv.groups) > len(g.a)
        for f in [E(y, x), Or(E(y, x), E(y, t)), And(Not(E(y, x)), D(t, y, 1))]:
            check_family(g, f, y, tuple(sorted(free(f)-{y})), 0)
        clear()
        assert stats["multicore_fibers"] and stats["selector_descents"]


    # Exhaustive equivalence-class reference model. Domain omissions are allowed.
    def partial_partitions(rows):
        def generate(i, mapping, r):
            if i == len(rows):
                yield mapping
                return
            yield from generate(i+1, mapping, r)
            for c in range(r+1):
                other = dict(mapping)
                other[rows[i]] = c
                yield from generate(i+1, other, max(r, c+1))
        yield from generate(0, {}, 0)


    def materialize(mapping, marks, unary, relation, expected_charts=None):
        width = len(marks)
        classes = set(mapping.values())
        assert all(len(t) == width for t in mapping)
        feasible = defaultdict(set)
        for t, c in mapping.items():
            for j in range(width):
                feasible[c, t[:j]].add(t[j])
        for frag, opts in feasible.items():
            assert any(len(S & opts) == 1 for S in marks[len(frag[1])])
        # (9) is checked as a tuple filter, not by choosing one element per class.
        chunks = []
        for family in it.product(*marks):
            X = [t for t, c in mapping.items()
                 if all(feasible[c, t[:j]] & family[j] == {t[j]} for j in range(width))]
            if expected_charts is not None:
                assert sorted(X) == sorted(expected_charts[family])
            assert len(X) == len({mapping[t] for t in X})
            if X:
                chunks.append(X)
        occ = [(i, t) for i, chunk in enumerate(chunks) for t in chunk]
        links = {o: set() for o in occ}
        marked, pairs = set(), set()
        for i, left in enumerate(chunks):
            for x in left:
                if mapping[x] in unary:
                    marked.add((i, x))
            for j, right in enumerate(chunks):
                same, true = [], []
                for x, y in it.product(left, right):
                    if mapping[x] == mapping[y]:
                        same.append(((i, x), (j, y)))
                    if (mapping[x], mapping[y]) in relation:
                        true.append(((i, x), (j, y)))
                assert len(same) <= len(classes) and len(true) <= len(relation)
                for p, q in same:
                    links[p].add(q)
                    links[q].add(p)
                pairs.update(true)
                stats["join_batches"] += 1
        comp = {}
        for o in occ:
            if o in comp:
                continue
            active = [o]
            while active:
                x = active.pop()
                if x in comp:
                    assert comp[x] == o
                    continue
                comp[x] = o
                active.extend(links[x])
        reps = sorted(set(comp.values()))
        index = {r: mapping[r[1]] for r in reps}
        assert len(reps) == len(classes) and set(index.values()) == classes
        assert all(index[comp[o]] == mapping[o[1]] for o in occ)
        assert {index[comp[x]] for x in marked} == unary
        assert {(index[comp[x]], index[comp[y]]) for x, y in pairs} == relation
        stats["merged_occurrences"] += len(occ)-len(classes)
        stats["quotients"] += 1


    def check_quotients():
        masks = tuple(frozenset(S) for S in subsets(range(2)) if S)
        for mapping in partial_partitions(list(it.product(range(2), repeat=2))):
            cls = set(mapping.values())
            B = {(x, y) for x, y in it.product(cls, repeat=2) if x == y or y == x+1}
            materialize(mapping, (masks, masks), cls & {0, 2}, B)
        assert stats["quotients"] == 52
        # Every 8-tuple presents the same point. One singleton mark in each
        # coordinate leaves exactly one selected tuple among 3**8 possibilities.
        materialize(dict.fromkeys(it.product(range(3), repeat=8), 0),
                    ((frozenset([1]),),)*8, {0}, {(0, 0)})
        for w in (3, 4):
            marks = (frozenset({0}), frozenset({1}), frozenset({2}), frozenset({1, 2}))
            for _ in range(3):
                mapping = {t: rng.randrange(4) for t in it.product(range(3), repeat=w)
                           if rng.randrange(4)}
                cls = set(mapping.values())
                B = {(x, y) for x, y in it.product(cls, repeat=2) if rng.randrange(2)}
                materialize(mapping, (marks,)*w, cls & {1, 3}, B)
        # Actual FO queries. Points are closed-neighborhood pairs modulo the
        # first entry. At any extendible prefix F1 is z=x and F2 is dist(z,x)<=1.
        a = graph(range(3), [(0, 1), (1, 2)])
        g = Frame(a, radius(1, 4))
        x, y, z, u, v = "x", "y", "z", "u", "v"
        L1 = check_family(g, D(z, x), z, (x,), 1)
        L2 = check_family(g, D(z, x, 1), z, (x,), 1)
        L1 = tuple(dict.fromkeys((g.V,)+L1))
        L2 = tuple(dict.fromkeys((frozenset([0, 1]), frozenset([0, 2]), g.V)+L2))
        mapping = {(i, j): i for i, j in it.product(g.a, repeat=2) if i == j or j in a[i]}
        charts = {}
        for B in L2:
            # First mark is a static filter on x because its feasible fiber
            # has size one. Evaluate the second mark's uniqueness by a quantifier.
            h = And(M(y, B), D(x, y, 1), Not(Ex(z, And(M(z, B), D(x, z, 1), Not(D(z, y))))))
            rows = check_formula(g, h, (x, y), 1, False)
            for A in L1:
                charts[A, B] = [(i, j) for i, j in rows if i in A]
        rel = {(i, j) for i, j in it.product(g.a, repeat=2) if i == j or i == 0 and j in a[i]}
        materialize(mapping, (L1, L2), {0}, rel, charts)
        # For singleton second marks the uniqueness quantifier simplifies away.
        # Run the actual signed counter on both equality and directed pair joins.
        def simple(i, j, v0):
            return And(D(i, j, 1), M(j, {v0}))
        for i, j in [(0, 1), (2, 0)]:
            base = And(simple(x, y, i), simple(u, v, j))
            for test in (D(x, u), Or(D(x, u), And(M(x, {0}), E(x, u)))):
                rows = check_formula(g, And(base, test), (x, y, u, v), 0, False)
                expected = {(s, t, a1, b1) for s, t in charts[g.V, frozenset([i])]
                            for a1, b1 in charts[g.V, frozenset([j])]
                            if (s == a1 if test == D(x, u) else (s, a1) in rel)}
                assert set(rows) == expected
        clear()


    class TestHost:
        """A finite test encoder for the interpretation and graph conversion.
        For h>2 it uses one tuple point per true tuple. This is deliberately
        confined to finite tests. The theorem uses the passing descriptions.
        """
        def __init__(self, n, tables, branch):
            self.branch = branch
            self.arities = {name: h for name, (h, rows) in tables.items()}
            self.marks = defaultdict(set)
            self.a = {}
            self.universe = n

            def new():
                v = len(self.a)
                self.a[v] = set()
                return v

            def join(u, v):
                assert u != v and v not in self.a[u]
                self.a[u].add(v)
                self.a[v].add(u)

            self.marker = new()
            self.marks["index", branch].add(self.marker)
            self.real = list(reversed([new() for _ in range(n)]))
            self.marks["real"] = set(self.real)
            assert len(self.marks["real"]) == n

            def store(symbol, left, right, pairs):
                L = {u: new() for u in left}
                R = {v: new() for v in right}
                self.marks["L", symbol] = set(L.values())
                self.marks["R", symbol] = set(R.values())
                for u, l in L.items():
                    join(u, l)
                for v, r in R.items():
                    join(v, r)
                for u, v in pairs:
                    join(L[u], R[v])

            for name, (h, facts) in tables.items():
                rows = [tuple(self.real[i] for i in row) for row in sorted(facts)]
                if h == 0:
                    if rows:
                        self.marks["bit", name].add(self.marker)
                elif h == 1:
                    self.marks["unary", name] = {t[0] for t in rows}
                elif h == 2:
                    store(name, self.real, self.real, [t[::-1] if branch else t for t in rows])
                else:
                    points = [new() for row in rows]
                    self.marks["tuple", name] = set(points)
                    for j in range(h):
                        store((name, j), points, self.real, [(p, t[j]) for p, t in zip(points, rows)])
            assert self.a[self.marker] == set()
            assert all(u != v and u in self.a[v] for u in self.a for v in self.a[u])
            stats["hosts"] += 1

        def get(self, name, row, carrier=None):
            """Decode by role walks. If a carrier is supplied use its recovered
            colors and edges instead of consulting the original adjacency."""
            assert len(row) == self.arities[name]
            def marked(U, v):
                if carrier is None:
                    return v in self.marks.get(U, set())
                return carrier.get(("color", U), (v,))

            def edge(u, v):
                if carrier is None:
                    return v in self.a[u]
                return carrier.get("edge", (u, v))

            def take(U):
                if carrier is None:
                    return self.marks.get(U, set())
                return (v for v in range(carrier.universe) if marked(U, v))

            def stored(k, u, v):
                return any(edge(u, l) and any(edge(l, r) and edge(r, v)
                                              for r in take(("R", k))) for l in take(("L", k)))

            target = tuple(self.real[i] for i in row)
            if not target:
                return marked(("bit", name), self.marker)
            if len(target) == 1:
                return marked(("unary", name), target[0])
            if len(target) == 2:
                back = marked(("index", 1), self.marker)
                return stored(name, *(target[::-1] if back else target))
            return any(all(stored((name, i), p, v) for i, v in enumerate(target))
                       for p in take(("tuple", name)))


    def prefix_test(n, tables, lower=False):
        arity = max(2, max(h for h, rows in tables.values()))
        old = TestHost(0, {k: (h, F if not h else set()) for k, (h, F) in tables.items()}, 0)
        for e in range(n):
            carrier_size = len(old.a)+1
            inverse = dict(zip(old.real, range(e)))
            combined = {"edge": (2, {(u, v) for u in old.a for v in old.a[u]}),
                        "extra": (1, {(carrier_size-1,)})}
            for U, color in old.marks.items():
                combined["color", U] = (1, {(u,) for u in color})
            for key, (h, F) in tables.items():
                combined.setdefault(("color", ("bit", key)), (1, set()))
                for J in subsets(range(h)):
                    if not J:
                        continue
                    facts = set()
                    for items in it.product(old.real, repeat=h-len(J)):
                        it0 = iter(items)
                        row = tuple(e if i in J else inverse[next(it0)] for i in range(h))
                        if row in F:
                            facts.add(items)
                    combined[key, J] = h-len(J), facts
                    stats["slices"] += 1
            combined.setdefault(("color", ("index", 1)), (1, set()))
            assert all(h <= max(2, arity-1) for h, F in combined.values())
            Jhost = None
            if lower:
                assert arity > 2
                Jhost = TestHost(carrier_size, combined, e % 2)
                stats["lower_hosts"] += 1
                assert Jhost.get("extra", (carrier_size-1,))
            current = {}
            for key, (h, F) in tables.items():
                actual = set()
                for row in it.product(range(e+1), repeat=h):
                    J = tuple(j for j, v in enumerate(row) if v == e)
                    if not J:
                        value = old.get(key, row, Jhost)
                    else:
                        args = tuple(old.real[v] for v in row if v != e)
                        value = (Jhost.get((key, J), args) if Jhost is not None
                                 else args in combined[key, J][1])
                    assert value == (row in F)
                    if value:
                        actual.add(row)
                    stats["prefix_tuples"] += 1
                    stats["repetitions"] += len(set(row)) < h
                current[key] = h, actual
            # A finite list with a genuine FO branch change on matching prefixes.
            # Branch zero checks that every vertex has an outgoing R edge.
            direct = all(any((u, v) in current["R"][1] for v in range(e+1)) for u in range(e+1))
            branch = 0 if direct else 1
            stats["switches"] += branch != old.branch
            old = TestHost(e+1, current, branch)
        for key, (h, F) in tables.items():
            for row in it.product(range(n), repeat=h):
                assert old.get(key, row) == (row in F)
            # Model checking of the existential closure of each symbol.
            assert any(old.get(key, row) for row in it.product(range(n), repeat=h)) == bool(F)
        stats["inputs"] += 1


    def check_hosts():
        for n in range(4):
            for R in subsets(it.product(range(n), repeat=2)):
                tables = {"R": (2, set(R)), "S": (2, {(v, u) for u, v in R if v != 0}),
                          "U": (1, {(u,) for u in range(n) if u % 2 == 0}),
                          "b": (0, {()} if len(R) % 2 else set())}
                prefix_test(n, tables)
        before = stats["switches"]
        prefix_test(12, {"R": (2, {(v, v ^ 1) for v in range(12)})})
        assert stats["switches"] == before + 12
        for arity in range(3, 7):
            n = 3 if arity <= 4 else 2
            full = list(it.product(range(n), repeat=arity))
            for F in [set(), set(full), {t for t in full if rng.randrange(2)}]:
                tables = {"R": (2, {(0, 1), (1, 1)}), "q": (0, {()}), "false": (0, set()),
                          "U": (1, {(1,)}), "high": (arity, F)}
                before = stats["lower_hosts"]
                prefix_test(n, tables, True)
                assert stats["lower_hosts"] == before+n


    def check_costs():
        # Exact polynomial expansion in a slack variable z, no timing fits.
        def mul(a, b):
            out = [0]*(len(a)+len(b)-1)
            for i, u in enumerate(a):
                for j, v in enumerate(b):
                    out[i+j] += u*v
            return out

        def add(a, b):
            return [x+y for x, y in it.zip_longest(a, b, fillvalue=0)]

        # Check a conservative polynomial bound on local overhead.
        for R in [1, 2, 3, 7, 17, 91]:
            exponent = 0
            for j in range(1, R+1):
                exponent = 1+(j-1)*exponent
            # Degree in K of the elimination thresholds before capping.
            import math
            assert Fraction(exponent, math.factorial(R-1)) == sum(
                Fraction(1, math.factorial(i)) for i in range(R))
            assert R*exponent >= exponent
        for depth in range(1, 10):
            # Track powers of Z by explicit polynomial operations in the
            # univariate recurrences, discarding constant factors only.
            mass, lists, visits = [1], [1], [1]
            for _ in range(depth):
                mass = add([1], mul([0, 1], mass))
                visits = add([1], mul([0, 1], visits))
                lists = add([1], mul([0, 0, 0, 0, 1], lists))
            assert len(mass)-1 == len(visits)-1 == depth
            assert len(lists)-1 == 4*depth
            for width in [1, 2, 3, 11, 37]:
                batches = [1]
                for _ in range(2*width):
                    batches = mul(batches, lists)
                assert len(batches)-1 == 8*depth*width
                overhead = 8*depth*width+5*depth+20
                assert (len(batches)-1)+(len(lists)-1)+(len(mass)-1)+12 < overhead
                # For a lower recursive call at size N^(1+z), p(z)
                # becomes (1+z)p(z), then one power for the prefix loop.
                p = [2, overhead]
                for a in range(2, 13):
                    assert p[0] == a and all(x >= 0 for x in p)
                    assert p[1] >= overhead
                    for eta in (Fraction(1, 2), Fraction(1, 100), Fraction(1, 10**8)):
                        z = eta/(1+sum(p[1:]))
                        assert sum(c*z**j for j, c in enumerate(p)) < a+eta
                        stats["slack_checks"] += 1
                    nxt = add([1], mul([1, 1], p))
                    assert nxt[0] == max(a+1, 1+max(2, a), 1+p[0])
                    p = nxt
        # Full replacement of consecutive hosts, and each of the old charges.
        for n in (0, 1, 2, 3, 31, 51, 1024):
            assert sum(2*i+1 for i in range(n)) == n*n
            assert sum(i*i for i in range(1, n+1)) == n*(n+1)*(2*n+1)//6
            for a in range(2, 10):
                cost = 0
                for i in range(n):
                    ext = sum(comb(a, j)*i**(a-j) for j in range(1, a+1))
                    assert ext == (i+1)**a-i**a
                    cost += ext
                assert cost == n**a
        # The tuple-list probe model admits a complete read. Replay both completions
        # of the diagonal adversary, including tuples with repeated entries.
        for n in range(2, 5):
            for a in range(2, 5):
                tuples = sorted(it.product(range(n), repeat=a), key=lambda t: (len(set(t)) > 1, t))
                diag = {t for t in tuples if len(set(t)) == 1}
                assert len(tuples) == n**a and len(diag) == n
                for m in range(1, len(tuples)):
                    common = set(tuples[1:m])
                    A = common | {tuples[0]}
                    B = common | {tuples[-1]}
                    assert len(A) == len(B) == m and A & B == common
                    assert A <= diag or diag <= A
                    assert not (B <= diag or diag <= B)
                    stats["list_lengths"] += 1


    def compile_next(root, formula, y, budget):
        """Compile a small FO projection before seeing any prefix values."""
        library = {}
        domain = root.V

        def named(vertices):
            values = frozenset(vertices)
            assert values <= domain
            return ("bit", library.setdefault(values, len(library)))

        @lru_cache(None)
        def build(g, f):
            if not g.V and free(f):
                # Such a survivor branch cannot be entered with a legal value.
                return (lambda arg: False), 0
            expr = localize(g, f, budget)
            plans, bound = {}, 0
            for test in sorted(leaves(expr), key=repr):
                supplied = sorted(free(test) - {y})
                if not supplied:
                    assert free(test) == {y}
                    atom = named(local_array(g, test, y, budget))
                    plans[test] = lambda arg, atom=atom: atom
                    bound += 1
                else:
                    plans[test], cost = anchored(g, test, supplied)
                    bound += cost

            def evaluate(arg):
                return replace(expr, lambda h: plans[h](arg))

            return evaluate, bound

        def anchored(g, test, supplied):
            branches = {}
            worst = 0
            is_open = y in free(test)
            for (c, _, _), (_, cluster, deleted, child, old) in zip(g.cv.groups, g.children):
                cases = {}
                values = tuple(sorted(deleted)) + (None,)
                for split in product(values, repeat=len(supplied)):
                    fixed = {x: v for x, v in zip(supplied, split) if v is not None}
                    if not child.V and len(fixed) < len(supplied):
                        continue
                    tr = translate(test, child, old, fixed)
                    survive, cost = build(child, tr)
                    if not is_open:
                        cases[split] = (survive, None, ())
                    else:
                        pieces = []
                        cost += 2  # Intact cluster and survivor domain.
                        for v in sorted(deleted):
                            tr = translate(test, child, old, {**fixed, y: v})
                            closed, extra = build(child, tr)
                            pieces.append((named([v]), closed))
                            cost += 1 + extra
                        cases[split] = (survive, named(child.V), pieces)
                    worst = max(worst, cost)
                guard = named(cluster) if is_open else None
                branches[c] = cluster, deleted, guard, cases

            def evaluate(arg):
                c = g.cv.owner[arg[supplied[0]]]
                cluster, deleted, guard, cases = branches[c]
                if any(arg[x] not in cluster for x in supplied):
                    return False
                split = tuple(arg[x] if arg[x] in deleted else None for x in supplied)
                survive, live, pieces = cases[split]
                answer = survive(arg)
                if not is_open:
                    assert isinstance(answer, bool)
                    return answer
                parts = [And(live, answer)]
                for singleton, closed in pieces:
                    bit_value = closed(arg)
                    assert isinstance(bit_value, bool)
                    parts.append(And(singleton, bit_value))
                return And(guard, Or(*parts))

            return evaluate, worst

        get, limit = build(root, formula)
        build.cache_clear()
        sets = tuple(library)
        table = Successors(domain, sets, max(1, limit))

        def next_values(arg):
            expr = get(arg)
            names = frozenset(leaves(expr))
            assert len(names) <= limit
            return table.answers(names, lambda pos: replace(expr, lambda i: i in pos))

        return next_values


    def check_compiled_queries():
        x, y, z = "x", "y", "z"
        for n in range(5):
            for edges in all_graphs(n):
                g = Frame(edges, radius(1, 2))
                for f in (E(x, y), Not(E(x, y)), True, False,
                          Or(D(x, y), M(y, {0, 2})),
                          Ex(z, And(E(x, z), E(z, y))),
                          Not(Ex(z, And(E(x, z), Not(D(y, z)))))):
                    get = compile_next(g, f, y, 1)
                    for v in g.a:
                        results = list(get({x: v}))
                        expected = [u for u in sorted(g.a) if holds(g, f, {x: v, y: u})]
                        assert sorted(results) == expected
                        stats["compiled_fibers"] += 1
                    clear()

        def check_dfs(g, f, order, budget):
            # Compile every projection first. Test all prefixes visited by DFS.
            plans = []
            projection = f
            for var in reversed(order):
                plans.append(compile_next(g, projection, var, budget))
                projection = Ex(var, projection)
            plans.reverse()

            def walk(prefix):
                h = len(prefix)
                if h == len(order):
                    yield prefix
                    return
                for value in plans[h](dict(zip(order, prefix))):
                    yield from walk(prefix + (value,))

            rows = list(walk(()))
            direct = [row for row in product(sorted(g.a), repeat=len(order))
                      if holds(g, f, dict(zip(order, row)))]
            assert sorted(rows) == direct
            stats["projected_queries"] += 1
            clear()

        for n in range(5):
            path = graph(range(n), [(v, v+1) for v in range(n-1)])
            if n <= 3:
                g = Frame(path, radius(2, 3))
                for f in (And(D(x, y), D(y, z)), E(x, y), Or(M(y, {1}), D(x, z)),
                          True, False):
                    check_dfs(g, f, (z, x, y), 2)
            g = Frame(path, radius(1, 2))
            for f in (E(x, y), Not(E(x, y)), And(M(x, {1}), D(x, y))):
                check_dfs(g, f, (x, y), 1)
        # Exercise distinct owners and arguments outside an anchored cluster.
        g = Frame(graph(range(9), [(v, v+1) for v in range(4)]), radius(0, 3))
        assert len(g.cv.groups) > 1
        f = Or(And(E(x, y), Not(E(y, z))), And(D(x, z), M(y, {2, 7})))
        get = compile_next(g, f, y, 0)
        for u, v in product(g.a, repeat=2):
            result = list(get({x: u, z: v}))
            assert sorted(result) == [w for w in sorted(g.a)
                                     if holds(g, f, {x: u, z: v, y: w})]
            stats["compiled_fibers"] += 1


    def main():
        groups = [
            ("path packing, elimination, weak reach, covers", check_order),
            ("distance and deletion identities", check_translation),
            ("localization, signed counts, pins, intervals", check_counts),
            ("integer separation and merged slots", check_residues),
            ("simultaneous unary fiber isolation", check_selectors),
            ("coordinate isolation, equivalence joins and decoding tables", check_quotients),
            ("prefix carriers, explicit role graphs, slices and model checking", check_hosts),
            ("cost recurrences, full replacement and probe adversaries", check_costs),
            ("one open coordinate and projected enumeration", check_compiled_queries),
        ]
        for label, fn in groups:
            fn()
            clear()
            print("PASS", label, flush=True)
        for k in sorted(stats):
            print(k, stats[k])


    main()


def structure_and_graph_checks():
    """Augmentation, overlapping covers, quotient graphs and structural tests."""
    stats = Counter()
    rng = Random(345)
    F = frozenset


    def subsets(xs):
        xs = tuple(xs)
        for i in range(len(xs) + 1):
            yield from map(F, combinations(xs, i))


    def limit(t, m):
        return 2 * (1 + comb(t, 2) * (m + 1).bit_length())


    def injective(a, h):
        return len({x % h for x in a}) == len(a)


    def arithmetic():
        multiple = 1
        for s in range(1, 201):
            for value in (2*s-1, 2*s):
                multiple = multiple // gcd(multiple, value) * value
            assert multiple % comb(2*s, s) == 0
            assert comb(2*s, s) >= 2**s
        for n in range(1, 14):
            for a in subsets(range(n)):
                bound = limit(len(a), n)
                assert prod(y-x for x, y in combinations(sorted(a), 2)) < 2**(bound//2)
                assert any(injective(a, h) for h in range(1, bound+1))
                stats['label sets'] += 1
        for s in range(1, 1025):
            den = 2**s.bit_length()
            assert 4*s*(den-1)**(s-1) >= den**s
        # Exact density-reduction estimates, including witness multiplicity.
        for t in range(3, 19):
            for d in range(2*t, 101):
                assert 16*comb(d, 2)*(d-1)**(d-2) >= d**d
                assert comb(d, t)*comb(t, 2) == comb(d, 2)*comb(d-2, t-2)
                gamma = Fraction(1, 32*t*t*comb(t, 2))
                for a, b in ((d, d), (d+2, 3*d)):
                    assert 2*gamma*b - gamma*a >= gamma*b > gamma*b/2
        for c in range(1, 30):
            for eps in (Fraction(1), Fraction(1, 9), Fraction(1, 99)):
                delta = eps/(3*(c+1))
                assert (1+delta)*(c+delta) <= c+eps
        T = 2
        for a in range(3, 101):
            T = max(a, 2, 1+T)
            assert T == a
        for q in range(10):
            d = r = 1
            for _ in range(q):
                e, f = d, r
                d, r = 8*e, r+8*e
                assert 6*e <= d and max(d, 5*e, e+f) <= r
            for k in range(1, 40):
                assert (2*k-1)*12*d + 2*d + r <= 24*(k+1)*d+r
                assert 12*d-2*d > 8*d


    class Graph:
        """Immutable finite graph. The oracle uses a separate Floyd-Warshall table."""
        def __init__(self, verts, edges):
            self.v = F(verts)
            self.e = F((min(u,v), max(u,v)) for u,v in edges)
            self.ad = {x: set() for x in self.v}
            for u, v in self.e:
                assert u != v
                self.ad[u].add(v)
                self.ad[v].add(u)
            self._sub = {}
            self._cov = {}
            self._dist = None

        def sub(self, s):
            s = F(s)
            assert s <= self.v
            if s == self.v:
                return self
            if s not in self._sub:
                self._sub[s] = Graph(s, [(u,v) for u,v in self.e if {u,v} <= s])
            return self._sub[s]

        def dist(self, u, v):
            if self._dist is None:
                d = {(x,y): 0 if x == y else 1 if y in self.ad[x] else float('inf')
                     for x in self.v for y in self.v}
                for z in self.v:
                    for x in self.v:
                        for y in self.v:
                            d[x,y] = min(d[x,y], d[x,z]+d[z,y])
                self._dist = d
            return self._dist[u,v]

        def paths(self, start, r, allowed=None):
            seen = {start: (start,)}
            todo = deque([start])
            while todo:
                v = todo.popleft()
                if len(seen[v]) > r:
                    continue
                for y in sorted(self.ad[v]):
                    if y not in seen and (allowed is None or y in allowed):
                        seen[y] = seen[v] + (y,)
                        todo.append(y)
            return seen

        def ball(self, x, r):
            return F(self.paths(x, r))

        def cover(self, b):
            # On a finite graph simple paths use at most |V|-1 steps.
            b = min(b, max(1, len(self.v)))
            if b not in self._cov:
                D, _ = augment(self, 2*b)
                order, _ = orient(self.v, [(x,y) for x in D for y in D[x]])
                pos = dict(zip(reversed(order), range(len(order))))
                self._cov[b] = make_cover(self, b, pos)
            return self._cov[b]


    def all_graphs(n):
        for edges in subsets(combinations(range(n), 2)):
            yield Graph(range(n), edges)


    def orient(vertices, edges):
        ad = {x:set() for x in vertices}
        for x,y in edges:
            ad[x].add(y)
            ad[y].add(x)
        order, D = [], {}
        while ad:
            x = min(ad, key=lambda y: (len(ad[y]), y))
            order.append(x)
            D[x] = ad.pop(x)
            for y in D[x]:
                ad[y].remove(x)
        return order, D


    def step(D):
        Q = {tuple(sorted(p)) for v in D for p in combinations(D[v], 2)}
        _, B = orient(D, Q)
        E = {u: (D[u] | B[u] | {w for v in D[u] for w in D[v]}) - {u} for u in D}
        return E, Q


    def augment(G, rounds):
        _, D = orient(G.v, G.e)
        for i in range(rounds):
            E, _ = step(D)
            if E == D:
                break
            D = E
        return D, rounds


    def make_cover(G, b, pos):
        centers, who = {}, {}
        for w in sorted(G.v, key=pos.get):
            allowed = {v for v in G.v if pos[v] >= pos[w]}
            paths = G.paths(w, 2*b, allowed)
            centers[w] = paths
            for x, p in paths.items():
                if len(p) <= b+1:
                    who.setdefault(x, w)
        return centers, who


    def simple_paths(G, v, r, p=()):
        p = p+(v,)
        yield p
        if r > 0:
            for y in G.ad[v] - set(p):
                yield from simple_paths(G, y, r-1, p)


    def reach(D, k):
        ans = {v:{v} for v in D}
        for _ in range(k):
            ans = {v: ans[v] | {z for u in ans[v] for z in D[u]} for v in D}
        return ans


    def split(p, L):
        for j in range(1, len(p)):
            if all(p[0] in L[v] for v in p[:j]) and all(p[-1] in L[v] for v in p[j:]):
                return j
        return 0


    def check_augment(G):
        paths = {v:list(simple_paths(G, v, len(G.v))) for v in G.v}
        _, D = orient(G.v, G.e)
        for i in range(1, 5):
            E, Q = step(D)
            L = reach(D, i)
            for u in E:
                for v in E[u]:
                    assert any(p[-1] == v and len(p) <= 2**i+1 and split(p,L)
                               for p in paths[u])
            for v in G.v:
                for p in paths[v]:
                    if len(p)-1 <= i:
                        assert set(p) & (E[v] | {v}) & (E[p[-1]] | {p[-1]})
            if len(G.v) <= 4 and Q:
                # Count precisely the successful assignments for the augmentation bound for every root set.
                for U in subsets(G.v):
                    choices = [sorted(L[x] & U) or [None] for x in sorted(G.v)]
                    total = prod(map(len, choices))
                    success = 0
                    edges = [(x,y) for x,y in Q if {x,y} <= U]
                    if not edges:
                        continue
                    testpaths = [next(p for p in paths[x] if p[-1] == y and
                                      len(p) <= 2**i+1 and split(p,L)) for x,y in edges]
                    for assignment in product(*choices):
                        f = dict(zip(sorted(G.v), assignment))
                        for p in testpaths:
                            j = split(p,L)
                            if all(f[x] == p[0] for x in p[:j]) and all(
                                    f[x] == p[-1] for x in p[j:]):
                                success += 1
                                assert f[p[0]] == p[0] and f[p[-1]] == p[-1]
                                assert p[j] in G.ad[p[j-1]]
                    assert success*max(map(len,L.values()))**(2**i+1) >= total*len(edges)
                    stats['minor assignments'] += total
            D = E
        for b in (1,2):
            cov, who = G.cover(b)
            D, _ = augment(G, 2*b)
            delta = max(map(len, D.values()), default=0)
            order, _ = orient(G.v, [(x,y) for x in D for y in D[x]])
            pos = dict(zip(reversed(order), range(len(order))))
            for x in G.v:
                ball = {v for v in G.v if G.dist(x,v) <= b}
                assert who[x] == min(ball, key=pos.get)
                assert ball <= set(cov[who[x]])
                expected = {p[-1] for p in paths[x] if len(p)-1 <= 2*b and
                            min(p,key=pos.get) == p[-1]}
                assert {w for w in cov if x in cov[w]} == expected
                assert len(expected) <= (delta+1)*(2*delta+1)
                for v,p in cov[x].items():
                    assert p[0] == x and p[-1] == v and len(p)-1 <= 2*b
                    assert set(p) <= set(cov[x])
            stats['covers'] += 1


    def deletion(G, paths, history):
        center = next(iter(paths))
        removed = {center}
        for old in history:
            assert center in old
            removed.update(old[center])
        cluster = G.sub(paths)
        removed = F(removed & cluster.v)
        assert center in removed
        return cluster, removed, cluster.sub(cluster.v-removed), history+(paths,)


    def runs(G, history=(), past=()):
        if not G.v:
            return
        for paths in G.cover(1)[0].values():
            C, Z, R, H = deletion(G,paths,history)
            center = next(iter(paths))
            new = tuple(F(old[center]) for old in history)
            assert len(Z) <= 1+len(history)*3
            assert len(R.v) < len(G.v)
            for i,p in enumerate(new):
                assert all(p.isdisjoint(q) for group in past[:i] for q in group)
            stats['deletions'] += 1
            runs(R, H, past+(new,))


    def graph_tests():
        for n in range(6):
            for G in all_graphs(n):
                check_augment(G)
                runs(G)
        # Every orientation with possible two-way arcs on four vertices.
        for choices in product(range(4),repeat=6):
            D = {v:set() for v in range(4)}
            for (x,y),mask in zip(combinations(range(4),2), choices):
                if mask & 1:
                    D[x].add(y)
                if mask & 2:
                    D[y].add(x)
            U = Graph(range(4),[(u,v) for u in D for v in D[u]])
            T,_ = step(D)
            for v in D:
                assert D[v] <= T[v]
                for u in D[v]:
                    assert D[u]-{v} <= T[v]
                    for w in D[v]-{u}:
                        assert u in T[w] or w in T[u]
            L = reach(D,1)
            for u in T:
                for v in T[u]:
                    assert any(p[-1]==v and split(p,L) for p in simple_paths(U,u,2))
            stats['orientations'] += 1

    # FO syntax. Variable names are distinct across nested binders. Local atoms
    # package possibly quantified tests. All distances in the oracle use Floyd.
    def neg(a):
        if isinstance(a, bool):
            return not a
        return a[1] if a[0]=='!' else ('!',a)


    def combine(tag, args):
        unit = (tag=='&')
        parts = []
        for a in args:
            if a is unit:
                continue
            if a is (not unit):
                return not unit
            if a[0] == tag:
                parts.extend(a[1:])
            else:
                parts.append(a)
        parts = tuple(dict.fromkeys(parts))
        if any(neg(a) in parts for a in parts):
            return not unit
        return (tag,)+parts if len(parts)>1 else parts[0] if parts else unit


    def both(*args):
        return combine('&',args)


    def either(*args):
        return combine('|',args)


    def mark(x, s):
        return ('P',x,F(s))


    def dist(x,y,h=1):
        return ('D', x,y,h) if x != y else True


    def adj(x,y):
        return both(dist(x,y),neg(dist(x,y,0)))


    def exists(x, p):
        return False if p is False else ('?',x,p)


    @lru_cache(maxsize=30000)
    def free(a):
        if isinstance(a,bool):
            return F()
        t = a[0]
        if t in ('!', 'local'):
            return free(a[1])
        if t == 'P':
            return F([a[1]])
        if t == 'D':
            return F(a[1:3])
        if t == '?':
            return free(a[2]) - {a[1]}
        assert t in ('|','&')
        return F().union(*(free(x) for x in a[1:]))


    def truth(G, a, env):
        if isinstance(a,bool):
            return a
        t = a[0]
        if t == 'P':
            return env[a[1]] in a[2]
        if t == 'D':
            return G.dist(env[a[1]],env[a[2]]) <= a[3]
        if t == 'local':
            return truth(G,a[1],env)
        if t == '!':
            return not truth(G,a[1],env)
        if t == '&':
            return all(truth(G,z,env) for z in a[1:])
        if t == '|':
            return any(truth(G,z,env) for z in a[1:])
        assert t == '?'
        return any(truth(G,a[2],{**env,a[1]:x}) for x in G.v)


    def assign(G, names):
        ns = sorted(names)
        for vs in product(sorted(G.v),repeat=len(ns)):
            yield dict(zip(ns,vs))


    def translate(C, Z, a, fixed):
        """Remove a set of vertices in the actual graph, specializing free entries."""
        def restricted(x, S):
            U = C.v-Z
            B = U & S
            if not B or B==U:
                return bool(B)
            return mark(x,B)

        if isinstance(a,bool):
            return a
        t, x = a[:2]
        if t == '!':
            return neg(translate(C,Z,x,fixed))
        if t in ('&','|'):
            return combine(t,[translate(C,Z,b,fixed) for b in a[1:]])
        if t == '?':
            assert x not in fixed
            return either(exists(x,translate(C,Z,a[2],fixed)),
                          *(translate(C,Z,a[2],{**fixed,x:v}) for v in Z))
        if t == 'P':
            return fixed[x] in a[2] if x in fixed else restricted(x,a[2])
        assert t == 'D'
        _, x,y,h = a
        if x in fixed and y in fixed:
            return fixed[y] in C.ball(fixed[x],h)
        if x in fixed:
            return restricted(y,C.ball(fixed[x],h))
        if y in fixed:
            return restricted(x,C.ball(fixed[y],h))
        return either(a,*(both(restricted(x,C.ball(v,i)),restricted(y,C.ball(v,h-i)))
                          for v in Z for i in range(h+1)))


    def atom(a):
        return a if isinstance(a,bool) else ('local',a)


    def atoms(e):
        if isinstance(e,bool):
            return F()
        if e[0]=='local':
            return F([e[1]])
        return F().union(*(atoms(a) for a in e[1:]))


    def dnf(e, positive=True):
        if isinstance(e,bool):
            return [()] if e==positive else []
        if e[0]=='local':
            return [((e[1],positive),)]
        if e[0]=='!':
            return dnf(e[1],not positive)
        parts = [dnf(a,positive) for a in e[1:]]
        if (e[0]=='&') == positive:
            return [sum(z,()) for z in product(*parts)]
        return [z for group in parts for z in group]


    def centers(G, P, e, k):
        P = set(P)
        out = []
        while P and len(out) <= k:
            v = min(P)
            out.append(v)
            P -= G.ball(v,2*e)
        return out


    def radius(q):
        return 1 + sum(8**i for i in range(1,q+1))


    def signed(f, b):
        return f if b else neg(f)


    def localize(G,a,q,history=(),level=0):
        if isinstance(a,bool):
            return a
        tag = a[0]
        if tag in ('P','D'):
            if tag=='D':
                assert a[3] <= 8**(q-level)
            return atom(a)
        if tag == '!':
            return neg(localize(G,a[1],q,history,level))
        if tag in ('|','&'):
            return combine(tag,[localize(G,p,q,history,level) for p in a[1:]])
        assert tag == '?' and q > level
        z = a[1]
        e = 8**(q-level-1)
        inner = localize(G,a[2],q,history,level+1)
        clauses = []
        for row in dnf(inner):
            outer = [signed(atom(f),b) for f,b in row if z not in free(f)]
            tests = [(f,b) for f,b in row if z in free(f)]
            names = F().union(*(free(f) for f,b in tests)) - {z}
            case = []
            for x in sorted(names):
                for J in subsets(names-{x}):
                    J = J | {x}
                    branch = [signed(atom(dist(x,t,2*e)),t in J) for t in sorted(names-{x})]
                    live = [signed(f if free(f) <= J|{z} else False,b) for f,b in tests]
                    local = both(*(dist(x,t,2*e) for t in sorted(J)),
                                 exists(z,both(dist(x,z,e),*live)))
                    case.append(both(*branch,atom(local)))
            P = G.v
            for f,b in tests:
                if free(f) == {z}:
                    hit = local_unary(G,f,z,q,history)
                    P = P & hit if b else P-hit
                elif b:
                    P = F()
            cs = centers(G,P,e,len(names))
            if len(cs)>len(names):
                case.append(True)
            else:
                for v in cs:
                    B, C = P & G.ball(v,2*e), G.ball(v,3*e)
                    for J in subsets(names):
                        branch = [signed(atom(mark(x,C)), x in J) for x in sorted(names)]
                        local = both(*(mark(x,C) for x in sorted(J)),
                                     exists(z,both(mark(z,B),*(neg(dist(z,x,e)) for x in sorted(J)))))
                        case.append(both(*branch,atom(local) if J else bool(B)))
            clauses.append(both(*outer,either(*case)))
        return either(*clauses)


    def substitute(e, table):
        if isinstance(e,bool):
            return e
        if e[0]=='local':
            return table.get(e[1],e[1])
        if e[0]=='!':
            return neg(substitute(e[1],table))
        return combine(e[0],[substitute(a,table) for a in e[1:]])


    def local_unary(G, f, z, q, history):
        # Only calls on smaller graphs occur inside the cluster computation.
        if not G.v:
            return F()
        if f[0] == 'P':
            return G.v & f[2]
        cov, who = G.cover(radius(q))
        hit = set()
        for w in sorted(set(who.values())):
            C, Z, R, H = deletion(G,cov[w],history)
            keep = {u for u in who if who[u]==w}
            remain = solve(R,translate(C,Z,f,{}),q,z,H)
            hit.update(remain & keep)
            for u in keep & Z:
                if solve(R,translate(C,Z,f,{z:u}),q,None,H):
                    hit.add(u)
        return F(hit)


    def solve(G, f, q, x=None, history=()):
        assert free(f) <= ({x} if x else set())
        if len(G.v)<=1:
            return truth(G,f,{}) if x is None else F(v for v in G.v if truth(G,f,{x:v}))
        e = localize(G,f,q,history)
        if x is None:
            assert isinstance(e,bool)
            return e
        vals = {a:local_unary(G,a,x,q,history) for a in atoms(e)}
        return F(u for u in G.v if substitute(e,{a:u in s for a,s in vals.items()}))


    def logic_tests():
        for n in range(5):
            for G in all_graphs(n):
                for Z in subsets(G.v):
                    R = G.sub(G.v-Z)
                    for h in range(4):
                        f = dist('x','y',h)
                        for env in assign(G,free(f)):
                            fixed = {t:v for t,v in env.items() if v in Z}
                            assert truth(R,translate(G,Z,f,fixed),env) == truth(G,f,env)
                            stats['distance identities'] += 1
                if n == 4:
                    marks = [F(), F([0,2]), G.v]
                else:
                    marks = list(subsets(G.v))
                for P in marks:
                    p = mark('z',P)
                    edge = adj('x','z')
                    uni = [exists('z',both(p,edge)),
                           exists('z',both(p,neg(dist('z','x')))),
                           neg(exists('z',both(p,neg(edge)))),
                           exists('y',both(adj('x','y'),exists('z',both(p,adj('y','z'),
                                                                       neg(dist('x','z'))))))]
                    for j,a in enumerate(uni):
                        if j==3 and n>=3 and G.e != {(0,1),(1,2)}:
                            continue
                        q = 1+(j==3)
                        gold = F(u for u in G.v if truth(G,a,{'x':u}))
                        assert solve(G,a,q,'x') == gold
                        stats['unary arrays'] += 1
                        if j < 3 and (n <= 2 or j==0):
                            assert solve(G,exists('x',a),q+1) == bool(gold)
                            stats['sentences'] += 1
                    for s,t in product((False, True),repeat=2):
                        f = exists('z',both(p,signed(dist('x','z'),s),signed(dist('y','z'),t)))
                        expr = localize(G,f,1)
                        for env in assign(G,free(f)):
                            assert truth(G,f,env) == truth(G,expr,env)
                            stats['localizations'] += 1
                            for a in atoms(expr):
                                if truth(G,a,env):
                                    assert all(G.dist(env[u],env[v]) <= 8 for u,v in
                                               combinations(free(a),2))
                                ball = F().union(*(G.ball(env[u],radius(1)) for u in free(a)))
                                assert truth(G.sub(ball),a,env) == truth(G,a,env)

    # Compute the whole selector family without a list of fibres. For small models
    # we coalesce identical sets. Only the separate check_family oracle iterates
    # through parameter tuples.
    def order_sets(A):
        return sorted(set(A)-{F()},key=lambda s:(len(s),tuple(sorted(s))))


    def glue(universe, local, big, small, k):
        # Map cluster names to consecutive labels, even in induced subgraphs.
        m = len(universe)
        keys = sorted(big)
        A = {v:[i for i,w in enumerate(keys) if v in big[w]] for v in universe}
        B = {v:[i for i,w in enumerate(sorted(small)) if v in small[w]] for v in universe}
        T = max(len(s) for table in (A,B) for s in table.values())
        J = max(map(len,local.values()),default=0)
        large_masks = set()
        # Moduli >= m are identical as partitions and empty residues do no work.
        for h in range(1,min(m,limit(T,m))+1):
            for u in range(h):
                selected = {}
                for v in universe:
                    names = [keys[i] for i in A[v] if i%h == u]
                    if len(names)==1:
                        selected[v] = local[names[0]]
                for j in range(J):
                    large_masks.add(F(v for v,sets in selected.items()
                                      if j<len(sets) and v in sets[j]))
        allowed = {universe}
        for g in range(1,min(m,limit(T+2*k,m))+1):
            banned = [F(v for v in universe if any(i%g == r for i in B[v])) for r in range(g)]
            for size in range(1,min(g,2*k)+1):
                for forbidden in combinations(banned,size):
                    allowed.add(universe.difference(*forbidden))
        return order_sets([a & b for a in large_masks for b in allowed])


    def isolate(G,f,k_bound,q,history=()):
        y = 'y'
        if not G.v:
            return []
        names = free(f) - {y}
        k = len(names)
        assert k <= k_bound
        if k==0:
            S = solve(G,f,q,y)
            return [F([min(S)])] if S else []
        d = 8**q
        expr = localize(G,f,q,history)
        plain = sorted((a for a in atoms(expr) if y not in free(a)),key=repr)
        mixed = sorted((a for a in atoms(expr) if y in free(a) and len(free(a))>1),key=repr)
        small,_ = G.cover(2*d)
        big,_ = G.cover(24*(k_bound+1)*d+radius(q))
        options = {w:set() for w in big}
        out = []
        cache = set()
        for bits in product((False,True),repeat=len(plain)):
            guess = dict(zip(plain,bits))
            P = solve(G,substitute(expr,{**guess,**{a:False for a in mixed}}),q,y)
            cs = centers(G,P,d,k)
            out.extend(F([c]) for c in cs)
            if len(cs)>k:
                stats['far packings'] += 1
                continue
            guards = {x:dist(y,x,d) for x in sorted(names)}
            guards.update({c:mark(y,G.ball(c,2*d)) for c in cs})
            for I in subsets(guards):
                if not I:
                    continue
                tests = {a:False for a in mixed if free(a)-{y}-I}
                formula = both(either(*(guards[x] for x in guards if x in I)),
                               substitute(expr,{**guess,**tests}))
                if formula is False:
                    continue
                for w,paths in big.items():
                    C,Z,R,H = deletion(G,paths,history)
                    options[w].update(F([v]) for v in Z)
                    if not R.v:
                        continue
                    live = free(formula)-{y}
                    for values in product([None]+sorted(Z),repeat=len(live)):
                        fixed = {t:v for t,v in zip(sorted(live),values) if v is not None}
                        child = translate(C,Z,formula,fixed)
                        if child is False or (w,child) in cache:
                            continue
                        cache.add((w,child))
                        stats['selector descents'] += 1
                        options[w].update(isolate(R,child,k_bound,q,H))
        local = {w:order_sets(ss) for w,ss in options.items()}
        return order_sets(out+glue(G.v,local,big,small,k))


    def check_family(G,f,q):
        names = free(f)-{'y'}
        sets = isolate(G,f,len(names),q)
        assert all(s <= G.v for s in sets)
        for env in assign(G,names):
            Y = F(y for y in G.v if truth(G,f,{**env,'y':y}))
            if Y:
                assert any(len(Y & S)==1 for S in sets),(G.e,env,f,Y,sets)
                stats['nonempty fibres'] += 1
        return sets


    def selector_tests():
        # All sixteen Boolean functions of two incidences on every graph up to
        # three vertices, with diagonals, missing parameters and disconnected pieces.
        a, b = adj('u','y'), adj('v','y')
        for n in range(4):
            for G in all_graphs(n):
                for mask in range(16):
                    f = either(*(both(signed(a,i&1),signed(b,i&2))
                                 for i in range(4) if mask>>i&1))
                    check_family(G,f,0)
        more = [Graph(range(5),[(0,1),(1,2),(2,3),(3,4)]),
                Graph(range(6),[(0,1),(0,2),(3,4),(3,5)]),
                Graph(range(5),[(0,1),(0,2),(0,3),(0,4)])]
        for G in more:
            for f in (both(either(a,b),neg(dist('u','v',0))),
                      either(both(mark('y',[0,3]),neg(b)),both(a,mark('v',[1,3]))),
                      both(neg(a), neg(dist('u','y',0))),
                      either(a, mark('y',[0,1,2,3]))):
                check_family(G,f,0)
        G = Graph(range(4),[(0,1),(2,3)])
        for f in (exists('z',both(adj('z','u'),adj('z','y'))),
                  exists('z',both(mark('z',[0,2]),neg(dist('z','u')),neg(dist('y','z'))))):
            check_family(G,f,1)
        # Check the combining rule separately on arbitrary, adversarial overlaps.
        # X is the intended local part. Every incorrect external witness belongs
        # to at least one cover bucket disjoint from the isolated point.
        for _ in range(180):
            V = F(range(rng.randint(3,8)))
            t = rng.randint(0,len(V)-1)
            X = F([t]) | F(z for z in V if rng.randrange(2))
            big = {i:F([i]) | F(z for z in V if rng.randrange(2)) for i in V}
            small = {i:F([i]) | F(z for z in V if rng.randrange(2)) for i in V}
            big[0] |= X
            bad = [i for i in V if t not in small[i]][:4]
            Y = X | F().union(*(small[i] for i in bad))
            local = {i:[(big[i]-X)|{t} if i==0 else big[i]] for i in V}
            sets = glue(V,local,big,small,2)
            assert any((S & Y)=={t} for S in sets)
            stats['overlap instances'] += 1

        # Different components on the same connected host, with anchors at the
        # grouping threshold, just outside it, and beyond the large cover radius.
        G = Graph(range(170),[(i,i+1) for i in range(169)])
        small,sw = G.cover(2)
        big,bw = G.cover(73)
        for params in [(0,12),(1,14),(30,30),(80,96),(15,168)]:
            for more_points in [(), (3,), (24,36), (132,164)]:
                anchors = params+more_points
                balls = [G.ball(x,1+(i>=2)) for i,x in enumerate(anchors)]
                for j,x in enumerate(anchors):
                    I = {j}
                    while True:
                        larger = I|{i for i,y in enumerate(anchors) if
                                    any(abs(anchors[t]-y)<=12 for t in I)}
                        if I==larger:
                            break
                        I = larger
                    C = F(big[bw[x]])
                    W = F().union(*(balls[t] for t in I))
                    assert all(G.ball(y,1)<=C for y in W)
                    for i,y in enumerate(anchors):
                        if i not in I:
                            assert balls[i]<=F(small[sw[y]]) and W.isdisjoint(small[sw[y]])
                    stats['anchor groups'] += 1

    # A finite unary-query oracle for sparse tuple recovery. The oracle sees the true tuples,
    # while list_tuples sees only unary answer sets and the width.
    class UnaryOracle:
        def __init__(self, n, width, tuples):
            self.n, self.width = n,width
            self.rows = F(tuples)
            assert all(len(t)==width and set(t)<=set(range(n)) for t in self.rows)

        def collision(self, U, bucket):
            stats['collision queries'] += 1
            hit = set()
            for v in U:
                K = {v}
                for t in self.rows:
                    if v in t and set(t)<=U:
                        K.update(t)
                if len(K & bucket)>1:
                    hit.add(v)
            return hit

        def unary(self,U,marks,j=None,bit=None):
            stats['tuple queries'] += 1
            hit = set()
            for t in self.rows:
                if set(t)<=U and all(x in M for x,M in zip(t,marks)):
                    if j is None or t[j] in bit:
                        hit.update(t)
            return hit


    def list_tuples(oracle):
        n,w = oracle.n,oracle.width
        V = F(range(n))
        U = V
        out = []
        digits = [F(v for v in V if (v>>i)&1) for i in range(max(1,(n-1).bit_length()))]
        while U:
            S = set()
            for h in range(1,n+1):
                buckets = [F(v for v in V if v%h == u) for u in range(h)]
                bad = set().union(*(oracle.collision(U,B) for B in buckets))
                fresh = U - bad - S
                S.update(fresh)
                if fresh:
                    for marks in product(buckets, repeat=w):
                        yes = oracle.unary(U,marks) & fresh
                        if not yes:
                            continue
                        answers = {v:[0]*w for v in yes}
                        for j in range(w):
                            for i,digit in enumerate(digits):
                                for v in oracle.unary(U,marks,j,digit) & yes:
                                    answers[v][j] |= 1<<i
                        for v, values in answers.items():
                            assert v in values
                            out.append(tuple(values))
                if 2*len(S)>=len(U):
                    break
            assert S and 2*len(S)>=len(U)
            U = U-S
            stats['peel batches'] += 1
        return F(out)


    def listed(n,w,rows):
        oracle = UnaryOracle(n,w,rows)
        got = list_tuples(oracle)
        assert got==oracle.rows
        stats['listed relations'] += 1
        return got


    def listing_tests():
        for n,w in [(0,3),(4,1),(3,2),(2,3)]:
            for rows in subsets(product(range(n),repeat=w)):
                listed(n,w,rows)
        for n,w in [(5,2),(6,3),(5,4),(3,5),(2,6)]:
            for _ in range(12):
                rows = [tuple(rng.choices(range(n),k=w)) for _ in range(rng.randrange(12))]
                listed(n,w,rows)
        for n in [9,16,29]:
            listed(n,3,[(0,i,i) for i in range(n)]+[(i,0,i) for i in range(n)])
            listed(n,2,[(i,j) for i in range(n) for j in range(n) if (i-j)%n in (1,2)])


    def partitions(xs):
        if not xs:
            yield ()
            return
        z = xs[0]
        for p in partitions(xs[1:]):
            yield (F([z]),)+p
            for i in range(len(p)):
                yield p[:i]+(p[i]|{z},)+p[i+1:]


    def next_sets(classes, i):
        return {F(z[i] for z in C if z[:i]==x[:i]) for C in classes for x in C}


    def oracle_isolation(n,fibres):
        # For testing the interface independently of the fiber algorithm, allow only sets
        # chosen by greedy coverage of the explicit family of nonempty fibres.
        pool = list(subsets(range(n)))
        out = []
        while fibres:
            hit = max(pool, key=lambda S:sum(len(S&Y)==1 for Y in fibres))
            assert hit
            out.append(hit)
            fibres = {Y for Y in fibres if len(Y & hit)!=1}
        return out


    def quotient(n,w,classes,edges,marks,families=None):
        owner = {x:i for i,C in enumerate(classes) for x in C}
        assert len(owner)==sum(map(len,classes))
        if families is None:
            families = [oracle_isolation(n,next_sets(classes,i)) for i in range(w)]
        for i, masks in enumerate(families):
            assert all(any(len(S & Y)==1 for S in masks) for Y in next_sets(classes,i))
        rows = []
        labels,links,stored = set(),set(),set()
        for vec in product(*families):
            def selected(x):
                return all(x[i] in S and all(z[i]==x[i] for z in classes[owner[x]]
                           if z[:i]==x[:i] and z[i] in S) for i,S in enumerate(vec))
            row = listed(n,w,[x for x in owner if selected(x)])
            assert len({owner[x] for x in row}) == len(row)
            if row and row not in rows:
                rows.append(row)
        records = {(i,x) for i,R in enumerate(rows) for x in R}
        assert {owner[x] for _,x in records} == set(range(len(classes)))
        for i,A in enumerate(rows):
            labels.update((i,x) for x in listed(n,w,[x for x in A if owner[x] in marks]))
            for j,B in enumerate(rows):
                for test,target in ((lambda x,y: owner[x]==owner[y],links),
                                    (lambda x,y: (owner[x],owner[y]) in edges,stored)):
                    ts = listed(n,2*w,[x+y for x in A for y in B if test(x,y)])
                    target.update(((i,t[:w]),(j,t[w:])) for t in ts)
        # Equality components, entirely independent of the class indices in owner.
        canonical = {r:r for r in records}
        for a,b in links:
            p,q = sorted([canonical[a],canonical[b]])
            if p!=q:
                canonical = {r:p if v==q else v for r,v in canonical.items()}
        actual = sorted(set(canonical.values()))
        number = {r:actual.index(canonical[r]) for r in records}
        assert all((number[a]==number[b]) == (owner[a[1]]==owner[b[1]])
                   for a,b in product(records,repeat=2))
        rel = {(number[a],number[b]) for a,b in stored}
        colors = {number[x] for x in labels}
        mp = {owner[x]:number[i,x] for i,x in records}
        assert rel=={(mp[a],mp[b]) for a,b in edges}
        assert colors=={mp[a] for a in marks}
        stats['quotients'] += 1
        stats['selected records'] += len(records)
        return mp,rel,colors


    def quotient_tests():
        for dom in subsets(product(range(2),repeat=2)):
            for classes in partitions(sorted(dom)):
                ids = range(len(classes))
                edges = {(i,j) for i,j in product(ids,repeat=2) if i<=j}
                marks = {i for i in ids if i%2}
                quotient(2,2,classes,edges,marks)
        for w in (2,3):
            for _ in range(8):
                classes = defaultdict(set)
                for x in product(range(3),repeat=w):
                    classes[rng.randrange(4)].add(x)
                ids = range(len(classes))
                quotient(3,w,list(classes.values()),{(i,i) for i in ids},set(ids))

    class Host:
        """Actual simple graph, role tags and base labels. Reads use only these data."""
        def __init__(self,nbase,nreal,specs,marks,bit):
            E = set()
            self.real = F(range(nreal))
            self.base = F(range(nbase))
            self.colors = {'real':self.real, **marks}
            fresh = nbase
            for name,(X,Y,B) in specs.items():
                L = dict(zip(sorted(X),range(fresh,fresh+len(X))))
                fresh += len(X)
                R = dict(zip(sorted(Y),range(fresh,fresh+len(Y))))
                fresh += len(Y)
                self.colors[name,'L'] = F(L.values())
                self.colors[name,'R'] = F(R.values())
                E.update(L.items())
                E.update(R.items())
                E.update((L[u],R[v]) for u,v in B)
            self.colors['index'] = F([fresh])
            self.colors['bit'] = F([fresh]) if bit else F()
            self.graph = Graph(range(fresh+1),E)
            assert not self.graph.ad[fresh]

        def read(self,name,u,v):
            L,R = self.colors[name,'L'],self.colors[name,'R']
            return any(r in self.graph.ad[l] for l in self.graph.ad[u]&L
                       for r in self.graph.ad[v]&R)

        def nullary(self):
            return bool(self.colors['index'] & self.colors['bit'])


    def host_tests():
        # The input is an arbitrary equivalence relation presented by stars.
        # A point is represented by any two ordered leaves of its block. Both
        # coordinates can be repeated. The quotient is an allowed unary image.
        for n in range(5):
            V = F(range(n))
            for blocks in partitions(sorted(V)):
                groups = range(len(blocks))
                G = Graph(range(n+len(blocks)),[(u,n+i) for i,C in enumerate(blocks) for u in C])
                f = both(mark('y',V),dist('x','y',2))
                family = check_family(G,f,1)
                classes = [F(product(C,repeat=2)) for C in blocks]
                owner = {v:i for i,C in enumerate(blocks) for v in C}
                E = {(i,j) for i,j in product(groups,repeat=2) if (i+1)%3==j%3 or i==j}
                U = {i for i in groups if i%2}
                mp,rel,colors = quotient(n,2,classes,E,U,[family,family])
                # Real-to-quotient links also come from a batch of true tuples.
                links = set()
                for i,C in enumerate(blocks):
                    z = next(t for t in classes[i] if all(any((S&C)=={v} for S in family) for v in t))
                    rows = listed(n,3,[(v,)+z for v in C])
                    links.update((v,n+mp[i]) for v,_,_ in rows)
                Q = F(range(n,n+len(blocks)))
                specs = {'group':(V,Q,links), 'order':(Q,Q,{(n+i,n+j) for i,j in rel})}
                H = Host(n+len(blocks),n,specs,{'hot':F(n+i for i in colors)},n%2)
                assert H.nullary()==bool(n%2)
                for name,(X,Y,B) in specs.items():
                    assert B=={(x,y) for x,y in product(X,Y) if H.read(name,x,y)}
                def block(u):
                    choices = [x for x in Q if H.read('group',u,x)]
                    assert len(choices)==1
                    return choices[0]
                for u in V:
                    assert (block(u) in H.colors['hot']) == (owner[u] in U)
                    for v in V:
                        assert (block(u)==block(v)) == (owner[u]==owner[v])
                        assert H.read('order',block(u),block(v))==((owner[u],owner[v]) in E)
                        stats['decoded block pairs'] += 1
                stats['explicit quotient hosts'] += 1


    def product_host(n,k,table,bit):
        # The terminating, full-product candidate for a particular finite input.
        V = F(range(n))
        layers = [{(v,):v for v in V}]
        specs = {}
        fresh = n
        for w in range(2,k+1):
            layer = dict(zip(product(V,repeat=w),range(fresh,fresh+n**w)))
            fresh += len(layer)
            X,Y = F(layer.values()),F(layers[-1].values())
            specs[w,0] = (X,Y,{(v,layers[-1][t[:-1]]) for t,v in layer.items()})
            specs[w,1] = (X,V,{(v,t[-1]) for t,v in layer.items()})
            layers.append(layer)
        marks = {'truth':F(layers[-1][t] for t in table)}
        for j,L in enumerate(layers,1):
            marks['layer',j] = F(L.values())
        return Host(fresh,n,specs,marks,bit)


    def decode_table(H,k):
        names = {u:(u,) for u in H.real}
        for w in range(2,k+1):
            more = {}
            for z in H.colors['layer',w]:
                first = [x for x in H.colors['layer',w-1] if H.read((w,0),z,x)]
                last = [x for x in H.real if H.read((w,1),z,x)]
                assert len(first)==len(last)==1
                more[z] = names[first[0]] + (last[0],)
            names = more
        assert len(set(names.values()))==len(H.real)**k
        return F(names[v] for v in H.colors['truth'])


    def grow(old, k, e, table):
        assert old.real==F(range(e))
        domain = old.graph.v
        slots = range(k)
        real = old.real
        slices = {}
        for J in subsets(slots):
            if not J:
                continue
            rows = set()
            for sub in product(real, repeat=k-len(J)):
                it = iter(sub)
                tup = tuple(e if i in J else next(it) for i in slots)
                if tup in table:
                    rows.add(sub)
            slices[J] = rows
            assert all(all(x in real for x in row) for row in rows)
            if k==2:
                assert k-len(J)<=1
        assert len(slices)==2**k-1
        for z in domain-real:
            for J in slices:
                assert all(z not in row for row in slices[J])
        old_rows = decode_table(old,k)
        result = set()
        # Distinguish the fresh element from any auxiliary old vertex with
        # the same integer label. Also transport through a nontrivial renaming.
        extra = len(domain)
        shuffled = list(range(extra+1))
        rng.shuffle(shuffled)
        lift = dict(enumerate(shuffled))
        image = {J:{tuple(lift[u] for u in z) for z in rel} for J,rel in slices.items()}
        for t in product(range(e+1),repeat=k):
            p = tuple(lift[extra if x==e else x] for x in t)
            J = F(i for i in slots if p[i]==lift[extra])
            v = tuple(p[i] for i in slots if i not in J)
            bit = (v in image[J]) if J else (t in old_rows)
            assert bit == (t in table)
            if bit:
                result.add(t)
            stats['slice lookups'] += 1
        return product_host(e+1,k,result,old.nullary())


    def prefix_tests():
        for n,k in [(0,2),(2,1),(2,2),(2,3),(2,4),(3,3),(3,4),(2,5)]:
            universe = list(product(range(n),repeat=k))
            if len(universe)<=8:
                tables = subsets(universe)
            else:
                tables = [F(),F(universe)]+[F(rng.sample(universe,rng.randint(0,len(universe))))
                                            for _ in range(7)]
            for table in tables:
                bit = bool((len(table)+n)%2)
                H = product_host(0,k,[],bit)
                for e in range(n):
                    H = grow(H,k,e,table)
                    assert H.nullary()==bit
                    assert decode_table(H,k)=={z for z in table if max(z)<=e}
                assert decode_table(H,k)==table
                stats['prefix inputs'] += 1
        # The dense lower bound includes diagonals, arbitrary tuple position
        # orders, and all possible nonempty missed sets on these tiny tables.
        for n,k in ((1,4),(2,3),(3,2)):
            positions = F(product(range(n),repeat=k))
            for read in subsets(positions):
                if read != positions:
                    t = min(positions-read)
                    assert [p in {t} for p in read]==[False]*len(read)
                    assert bool({t}) != bool(set())
                    stats['probe transcripts'] += 1

    def rank(rows):
        W = F(rows)
        if not W:
            return -1
        columns = F(F(r for r in W if r[j]) for j in range(len(rows[0])))
        @lru_cache(None)
        def realizes(S, depth):
            if depth==0:
                return bool(S)
            for col in columns:
                A = S & col
                if min(len(A),len(S)-len(A)) < 2**(depth-1):
                    continue
                if realizes(A,depth-1) and realizes(S-A,depth-1):
                    return True
            return False
        ans = 0
        while realizes(W,ans+1):
            ans += 1
        return ans


    def transpose(rows):
        return tuple(zip(*rows))


    def maj(v):
        return int(2*sum(v)>len(v))


    def profile_tests():
        # Exhaust all row-admissible 5 by 5 matrices at L=1, filtering columns.
        admissible = [r for r in product((0,1),repeat=5) if sum(r) in (0,1,4,5)]
        for mat in product(admissible,repeat=5):
            tr = transpose(mat)
            if any(sum(c) in (2,3) for c in tr):
                continue
            R, C = tuple(map(maj,mat)),tuple(map(maj,tr))
            assert maj(R)==maj(C) and R in admissible and C in admissible
            for bit in (0,1):
                a,b = R.count(bit), C.count(1-bit)
                assert a*b<=a+b
            if len(set(mat))==5 and rank(mat)<=1:
                assert rank([C])==0
                assert rank([r+(maj(r),) for r in mat])<=1
            stats['majority matrices'] += 1
        for L in range(1,8):
            for d in range(1,7):
                k = max(2*(L*L+L),2**(d+1)*L)+1
                assert k%2 and k>=2*(2*L+1)-1
                assert k-d*L>=2 and k-2**(d+1)*L>=1
                b = (k+1)//2
                assert (L+1)*b > L*(L+1+b)
                for a in range(k+1):
                    if a*b<=L*(a+b):
                        assert a<=L
        # Explicit three-role family. The actually computed rank and all seven
        # nonempty promotions are compared to their expected values.
        axis = list(product(range(2),range(17)))
        def bit(x,y,z):
            return int(x[0]==y[0]==z[0] and (x[1]+y[1]+z[1])%17!=0)
        M = [tuple(bit(x,y,z) for y,z in product(axis,repeat=2)) for x in axis]
        assert len(set(M))==34 and rank(M)==2
        for order in permutations(range(3)):
            table = {xyz:bit(*xyz) for xyz in product(axis,repeat=3)}
            for i in order:
                groups = defaultdict(list)
                for key,v in table.items():
                    new = list(key)
                    new[i] = (key[i][0],None)
                    groups[tuple(new)].append(v)
                table = {}
                for key,vals in groups.items():
                    assert len(vals)==17 and vals.count(1-maj(vals))<=2
                    table[key] = maj(vals)
                    assert table[key]==int(len({x[0] for x in key})==1)
                    stats['promoted entries'] += 1


    def structural_checks():
        # All labelled comparisons of the six distinct-index permutations.
        orders = list(permutations(range(3)))
        for values in product((0,1),repeat=6):
            m = dict(zip(orders,values))
            split_found = False
            for r in orders:
                for i in (0,1):
                    other = r[:i]+(r[i+1],r[i])+r[i+2:]
                    if m[r]!=m[other]:
                        split_found = True
                        assert (r[-1] if i==0 else r[0]) == (other[-1] if i==0 else other[0])
            assert split_found == (len(set(values))>1)
        # Product marginal cases in the finite-mark argument.
        for s in range(1,8):
            for x,y in product(range(s),repeat=2):
                witnesses = []
                for i,j in product(range(s),repeat=2):
                    pattern = (int(x==i),int(y==j))
                    bit = {(1,1):1,(0,1):0,(1,0):0,(0,0):0}[pattern]
                    if bit and i<=j:
                        witnesses.append((i,j))
                assert bool(witnesses)==(x<=y)
        # Determine which component can be common to all determining sublists.
        for k in range(1,9):
            for P in partitions(list(range(k))):
                labels = {x:i for i,C in enumerate(P) for x in C}
                for t in range(1,(k+1)//2+1):
                    mandatory = set.intersection(*({labels[i] for i in J}
                                                   for J in combinations(range(k),t)))
                    assert mandatory == {i for i,C in enumerate(P) if k-len(C)<t}
                    assert len(mandatory)<=1
                    if mandatory:
                        assert len(P[next(iter(mandatory))])>=t
                    stats['support partitions'] += 1
        for t in range(2,10):
            assert all(min(J)<t-1<=max(J) for J in combinations(range(2*t-2),t))
        # A fixed pair of coordinate positions never needs two witnesses from
        # one functional source. Test the subdivision construction directly.
        for n in range(2,9):
            for w in range(2,7):
                rows = [tuple(rng.choices(range(n),k=w)) for _ in range(20)]
                for a,b in combinations(range(w),2):
                    seen = {}
                    for i,row in enumerate(rows):
                        if row[a]!=row[b]:
                            seen.setdefault(tuple(sorted((row[a],row[b]))),n+i)
                    assert len(set(seen.values()))==len(seen)
                    for (x,y),root in seen.items():
                        assert root>=n and {x,y}=={rows[root-n][a],rows[root-n][b]}
                    stats['subdivision lifts'] += 1
        # Check the 2-by-2 matching count and finite pigeonhole step.
        # A cyclic binary matrix M(i,j) = f(i-j) is invariant under joint
        # translations. These examples do not test the compactness argument.
        for links in subsets(product(range(2), repeat=2)):
            if len({x for x, y in links}) == len({y for x, y in links}) == len(links):
                assert len(links) < 4
        for r in range(1, 5):
            for f in product((0, 1), repeat=r):
                matrix = [[f[(i-j) % r] for j in range(r)] for i in range(r)]
                for i, j, k in product(range(r), repeat=3):
                    assert matrix[i][j] == matrix[(i+k) % r][(j+k) % r]
                for seq in product(range(r), repeat=r+1):
                    # The translates of row 0 repeat. One row then takes
                    # the bit at (0,0) on at least two translated tests.
                    assert any(sum(row[j] == matrix[0][0] for j in seq) >= 2
                               for row in matrix)
                    stats['orbit lists'] += 1
        # A cone over many leaves with two contacts in different swappable
        # components would give a subdivision. Check the resulting minor model.
        for b in range(2,8):
            for length in (2,3,5):
                branch = [set([i,b+i]) for i in range(b)]
                edges = []
                for i,j in product(range(b),repeat=2):
                    inner = [2*b+(i*b+j)*(length-1)+a for a in range(length-1)]
                    path = [i]+inner+[b+j]
                    edges.extend(zip(path,path[1:]))
                    branch[i].update(inner)
                G = Graph(range(2*b+b*b*(length-1)),edges)
                for i in range(b):
                    assert G.sub(branch[i]).ball(i,length)==branch[i]
                    for j in range(i):
                        assert not (branch[i] & branch[j])
                        assert any(G.ad[v]&branch[j] for v in branch[i])
                stats['contact minor models'] += 1


    def component_checks():
        # Check the implications about intersections for linked components with no model theory
        # assumed. A possible copy may be any component with the same boundary.
        # This is more permissive than requiring a swap by an automorphism.
        def outside(G, M):
            unseen = G.v - M
            ans = {}
            R = G.sub(unseen)
            while unseen:
                C = R.ball(min(unseen),len(G.v))
                unseen = unseen - C
                ans[C] = F(v for x in C for v in G.ad[x] if v in M)
            return ans

        for n in range(1,5):
            for G in all_graphs(n):
                data = {M:outside(G,M) for M in subsets(G.v)}
                for M,N in product(data,repeat=2):
                    A, B = data[M], data[N]
                    for U,V in product(A,B):
                        if not U & N or not V & M:
                            continue
                        linked = bool(A[U]&V)
                        assert linked==bool(B[V]&U)
                        for W in B:
                            if B[W]!=B[V]:
                                continue
                            if not linked:
                                for Z in A:
                                    if A[Z]==A[U] and Z&W:
                                        assert Z==W
                            else:
                                assert B[W]&U
                                if not W&M:
                                    assert W<=U
                                else:
                                    for Z in A:
                                        if not Z&W:
                                            continue
                                        assert A[Z]&W
                                        for H in A:
                                            if H==U or A[Z]!=A[H]:
                                                continue
                                            if H&N:
                                                # Contact with two components.
                                                assert B[W]&H and B[W]&U and not H&U
                                            else:
                                                # Any second-stream component
                                                # containing H must be W itself.
                                                assert H<=W
                            stats['component implications'] += 1


    def worked_example():
        links = {(0,4),(1,4),(2,5),(3,5)}
        H = Host(6,4,{'g':(range(4),[4,5],links)},{'class':F([4,5])},True)
        assert H.graph.v==F(range(13))
        assert H.graph.e=={(0,6),(1,7),(2,8),(3,9),(4,10),(5,11),(6,10),
                           (7,10),(8,11),(9,11)}
        assert H.colors['index']=={12} and H.nullary()
        assert all(any(H.read('g',x,z) and H.read('g',y,z) for z in H.colors['class'])
                   == (x//2==y//2) for x,y in product(range(4),repeat=2))
        # The unfiltered union would give two witnesses. A colliding outsider
        # in the small list must not veto the intended one for every modulus.
        V = F(range(4))
        A = {0:F([0,1,2]),1:F([1,2,3])}
        B = {0:F([0,1]),1:F([2,3])}
        local = {0:[F([0,2])],1:[F([1,3])]}
        assert len((local[0][0]|local[1][0]) & F([0,1]))==2
        assert F([0]) in glue(V,local,A,B,1)
        # Keeping a whole long tuple domain would give only one quotient point.
        for n in range(1,10):
            assert len(list(product(range(n),repeat=4)))==n**4
            assert sum(i*i for i in range(n))==(n-1)*n*(2*n-1)//6
        stats['worked examples'] += 1


    def main():
        for check in [arithmetic,graph_tests,logic_tests,selector_tests,listing_tests,
                      quotient_tests,host_tests,prefix_tests,profile_tests,
                      structural_checks,component_checks,worked_example]:
            check()
            print("PASS",check.__name__,flush=True)
        for k,v in sorted(stats.items()):
            print(f"{k:<28} {v:>10}")


    main()


def balancing_checks():
    """Check the weights with integers, including complete small trial schedules."""
    def bounds(kind, u, v, d, c):
        # The conditional count is u + Binomial(v, 1/d). Return the
        # numerator of the majorant under denominator 128*(c+1)*d^2.
        mean = u*d + v
        if kind == "one":
            quadratic = 2*d*mean - mean*mean - v*(d-1)
            return 65*(c+1)*(2*d*d - quadratic)
        if kind == "large":
            return 128*(c*d*d + d*mean)
        assert kind == "small"
        return 128*c*(d*d + d*mean)

    def actual(kind, u, c):
        if kind == "one":
            return 65*(c+1)*(1 if u == 1 else 2)
        bad = u > c if kind == "large" else u > 0
        return 128*c*(2 if bad else 1)

    assert Fraction(1, 65) - Fraction(1, 512) > Fraction(1, 128)
    for t in range(1, 256):
        for size in range(t, 4*t+1):
            # mu - mu^2 >= 7/64 at every intermediate size.
            assert size*(8*t-size) >= 7*t*t
    for k in (1, 2, 4):
        c = 512*(k + 2**k)
        for t in (1, 8, 256, 2*c):
            d = 8*t
            unit = 128*(c+1)*d*d
            for kind, sizes in (("one", (t, 4*t)), ("large", (1, 4*t)),
                                ("small", (0, (4*t-1)//c))):
                for size in sizes:
                    assert bounds(kind, 0, size, d, c) <= unit
                for u in (0, 1, 2, 3, c-1, c, c+1, 4*t):
                    assert actual(kind, u, c)*d*d <= bounds(kind, u, 0, d, c)
                    for v in (1, 2, t):
                        left = (d-1)*bounds(kind, u, v-1, d, c)
                        right = bounds(kind, u+1, v-1, d, c)
                        assert left + right == d*bounds(kind, u, v, d, c)

    def residuals(domain, sets, k, c):
        roots = set()
        for key in small_subsets(range(len(sets)), k):
            roots.add(domain.intersection(*(sets[i] for i in key)))
        roots.discard(frozenset())
        seen = roots
        for _ in range(k):
            seen = seen | {T-A for T in seen for A in sets
                           if len(T & A)*c >= len(T) and T-A}
        return seen

    # Check the small-intersection case, including the strict threshold.
    for k in (1, 2, 3):
        c = 512*(k + 2**k)
        domain = frozenset(range(2*c+1))
        sets = (frozenset(range(c)), frozenset({c}), frozenset({c, c+1}))
        stored = residuals(domain, sets, k, c)
        for pos in small_subsets(range(3), k):
            root = domain.intersection(*(sets[i] for i in pos))
            for neg in small_subsets(set(range(3))-pos, k-len(pos)):
                cell = root.difference(*(sets[i] for i in neg))
                if not cell:
                    continue
                T = root
                while True:
                    heavy = [i for i in sorted(neg) if c*len(sets[i] & T) >= len(T)]
                    if not heavy:
                        break
                    T = T - sets[heavy[0]]
                assert T in stored and cell <= T and c*len(cell) >= (c-k)*len(T)
                assert all(c*len(T & sets[i]) < len(T) for i in neg)

    # Run the specified number of trials on a small overlapping set system.
    # Scanning all conditions here is an oracle for the incidence updates.
    domain = frozenset(range(4))
    sets = (frozenset([0, 1, 2]), frozenset([1, 2, 3]))
    k = 2
    B = k + 2**k
    c = 512*B
    stored = sorted(residuals(domain, sets, k, c), key=lambda T: tuple(sorted(T)))
    marks = set()
    total_trials = 0
    for t in (1, 2, 4):
        d = 8*t
        conditions = []
        for T in stored:
            if len(T) <= 4*t:
                if t <= len(T):
                    conditions.append(("one", T))
                conditions.append(("large", T))
                conditions.extend(("small", T & A) for A in sets
                                  if 0 < c*len(T & A) < len(T))
        H = len(conditions)
        r = 128*(B+1)*H.bit_length()
        total_trials += r
        unit = 128*(c+1)
        weights = [1]*H
        counts = [0]*H
        for _ in range(r):
            marked = set()
            remaining = set(domain)
            upper = sum(weights)*unit*d*d
            for x in sorted(domain):
                remaining.remove(x)
                candidates = []
                for bit in (0, 1):
                    score = 0
                    for w, (kind, T) in zip(weights, conditions):
                        u = len(T & marked) + bit*(x in T)
                        score += w*bounds(kind, u, len(T & remaining), d, c)
                    candidates.append(score)
                assert (d-1)*candidates[0] + candidates[1] <= d*upper
                upper = min(candidates)
                if candidates[1] < candidates[0]:
                    marked.add(x)
            for i, (kind, T) in enumerate(conditions):
                u = len(T & marked)
                event = {"one": u == 1, "large": u > c, "small": u > 0}[kind]
                counts[i] += int(event)
                weights[i] *= actual(kind, u, c)
            assert sum(weights)*d*d <= upper
            marks.add(frozenset(marked))
        assert sum(weights) <= H*unit**r
        good = [x for x, (kind, _) in zip(counts, conditions) if kind == "one"]
        bad = [x for x, (kind, _) in zip(counts, conditions) if kind != "one"]
        assert min(good) > B*max(bad)
    # All Boolean functions of the two named sets, including multi-cell fibers.
    for mask in range(16):
        fiber = {x for x in domain if mask & (1 << sum(1 << j for j, A in enumerate(sets)
                                                        if x in A))}
        assert not fiber or any(1 <= len(fiber & mark) <= c*2**k for mark in marks)
    print("deterministic balancing trials", total_trials)


def separation_checks():
    """Construct small binary maps by fixing every matrix entry exactly."""
    def parity(n):
        return bin(n).count("1") % 2

    examples = 0
    for ell in (2, 3, 4):
        full = (1 << ell) - 1
        for s in (1, 2, 3, 5):
            b = (4*s-1).bit_length()
            h = 4*s*(ell+1)
            killed = [0]*(full+1)
            maps = []
            for _ in range(h):
                rows = [0]*b
                left = [full]*b

                def score():
                    # 2^b times the expected increase of the potential.
                    value = 0
                    for v in range(1, full+1):
                        q = 1
                        for mask, free in zip(rows, left):
                            if not v & free:
                                q *= 2*(1-parity(v & mask))
                        value += q << killed[v]
                    return value

                old = sum(1 << c for c in killed[1:])
                current = score()
                assert current == old
                for i, j in product(range(b), range(ell)):
                    left[i] ^= 1 << j
                    zero = score()
                    rows[i] |= 1 << j
                    one = score()
                    assert zero + one == 2*current
                    if zero <= one:
                        rows[i] ^= 1 << j
                    current = min(zero, one)
                images = [sum(parity(v & row) << i for i, row in enumerate(rows))
                          for v in range(full+1)]
                maps.append(images)
                for v in range(1, full+1):
                    killed[v] += images[v] == 0
                new = sum(1 << c for c in killed[1:])
                assert (new-old)*(1 << b) == current <= old
            assert sum(1 << c for c in killed[1:]) < 1 << (h//s)
            for hits in small_subsets(range(full+1), s):
                for target in hits:
                    assert any(all(row[target] != row[x] for x in hits - {target})
                               for row in maps)
                    examples += 1
    print("designated hits separated", examples)


def representation_checks():
    """Raw graph transcripts, star fibers and the arbitrary-order list promise."""
    transcripts = 0
    for n in range(2, 6):
        pairs = frozenset(combinations(range(n), 2))
        for read in small_subsets(pairs, len(pairs)-1):
            edge = min(pairs-read)
            assert all(pair != edge for pair in read)
            # A single true edge changes both the count and the universal quotient.
            def measures(edges):
                domain = set(range(n)) if edges else set()
                return len(domain), int(bool(domain))

            assert measures(set()) == (0, 0) and measures({edge}) == (n, 1)
            transcripts += 1
    # Every ordered pair of proposed marks on a four-element set of
    # untouched neighbors leaves a nonempty star fiber after pruning.
    neighbors = frozenset(range(1, 5))
    for marks in product(small_subsets(neighbors, 4), repeat=2):
        alive = neighbors
        while any(len(alive & mark) == 1 for mark in marks):
            mark = next(S for S in marks if len(alive & S) == 1)
            alive = alive - mark
        assert len(alive) >= len(neighbors) - len(marks)
        assert all(len(alive & A) != 1 for A in marks)

    cuts = 0
    for n, a in ((2, 2), (2, 3), (3, 2), (3, 3), (4, 3)):
        tuples = sorted(product(range(n), repeat=a), key=lambda x: (len(set(x)) > 1, x))
        for m in range(1, n**a):
            cut = tuples[m-1]
            low = [set(range(c)) for c in cut]
            same = [{c} for c in cut]

            def prefix(row):
                diagonal = len(set(row)) == 1
                if diagonal != (len(set(cut)) == 1):
                    return diagonal
                for x, L, E in zip(row, low, same):
                    if x not in E:
                        return x in L
                return True

            before = {x for x in tuples if prefix(x)}
            assert before == set(tuples[:m])
            after = (before - {tuples[0]}) | {tuples[-1]}
            assert len(after) == m and len(before & after) == m-1
            for unseen in range(m):
                common = tuples[1:m]
                one = common[:unseen] + [tuples[0]] + common[unseen:]
                other = common[:unseen] + [tuples[-1]] + common[unseen:]
                assert before == set(one) and after == set(other)
                assert [i for i in range(m) if one[i] != other[i]] == [unseen]
                cuts += 1
    # Check exponent comparisons in the counting argument on a subsequence.
    # At n=2^(12*k^2), the powers n^(1/(2k)), n^(1/(3k)) are integral.
    for k in range(3, 16):
        n = 1 << (12*k*k)
        s = n << (4*k)
        edges = n << (6*k)
        assert (n-1)*(1 << (6*k-1)) - k*(1 << (6*k*k)) >= edges//4
        assert s > n*(1 << (3*k))
        assert s*(1 << (2*k)) == edges
    print("proper raw graph read sets", transcripts)
    print("unread tuple positions", cuts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    count_and_quotient_checks()
    structure_and_graph_checks()
    for test in (successor_checks, balancing_checks, separation_checks, representation_checks):
        test()
        print("PASS", test.__name__, flush=True)
    print("All 25 finite test groups passed.")
