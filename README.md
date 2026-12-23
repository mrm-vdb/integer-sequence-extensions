# Minimal edge covers of square grids

How many ways can you choose edges of an n by n grid so that every vertex is touched, but deleting any chosen edge leaves a vertex untouched? This is [OEIS A288027](https://oeis.org/A288027), contributed by Andrew Howroyd. Rotations and reflections are counted separately when they give different edge sets. Minimal means that no edge can be deleted, not that the cover uses the fewest possible edges.

The OEIS entry lists n through 9. Two counts for the next three sizes give:

| Grid | Minimal edge covers |
|---|---:|
| 10 by 10 | 145937044570339679147782926 |
| 11 by 11 | 110740872419155899579045292640846 |
| 12 by 12 | 327165887484234663032783376491983240978 |

## Two ways to count

Every selected edge needs an endpoint of degree one; otherwise it can be removed. This means each component is a star.

- **profile.c** labels each vertex of a star as a centre or a leaf and advances one vertex at a time. For a star consisting of a single edge, the earlier endpoint is the centre, so the two possible labellings are not counted twice. The program combines counts modulo six primes. For n=10 to 12 the product exceeds the number of all edge subsets: even the 12 by 12 grid has only 264 edges.
- **rows.c** does not label centres. It decides which horizontal and downward edges to take, one row at a time. For each column it records whether an edge crosses the cut and, if so, whether the endpoint above has degree one. This tests the same minimality condition directly. Counts use 384-bit integer arithmetic.

## Reproduce

Build with GCC (or Clang with 128-bit integer support):

    gcc -O3 -std=c11 profile.c -o profile
    gcc -O3 -std=c11 rows.c -o rows

Start with the 3 by 3 grid. Enumerating its edge subsets directly and using either counting method should give 38:

    ./rows 3 brute
    ./rows 3 rows
    ./profile 3

For the three numbers above, run both programs for each size. For instance:

    ./profile 12
    ./rows 12 rows

The row calculation at 12 is considerably slower than the profile calculation. Both programs accept an optional OpenMP build with GCC's -fopenmp. counts.csv contains the values as decimal integers.
