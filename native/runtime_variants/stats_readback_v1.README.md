# Stats readback v1

Explicit Python-only candidate using authentic installed stock native step. No
native kernel/build changes, lost inputs, skipped BA or modified numeric reductions.
The original finite checks and both original statistics expressions remain.
Candidate packs their four scalar results into one FP32 CPU readback before any
additional Python-tail commit. The original native call has already updated theta
in place; failure does not roll back that update. Last stats remain immediate
Python floats; unknown/observed behavior and exception message stay unchanged.

`make_adapter(dynamics_module, provider, packed=False/True)` returns an explicit
subclass in both arms. `verify(class._fit)` checks exact stock AST except native
import binding and the candidate allowlisted tail transformation. Class receipt
`__experimental_fit_receipt__` records stock/adapted/helper source hashes. Base
class and authentic stock method objects remain intact. Candidate computes the
theta finite predicate and statistics even if u is invalid, but these are read-only
operations and invalid state fails before uncertainties/observed/counter/stats
commit. The finite-check barrier is preserved; savings are measured, never inferred
from fewer `.item()` calls.

CPU contracts:

```bash
$PYTHON -B test_stats_readback.py      # the variant's contract test (development repository)
```

Parent-only isolated GPU gate:

```bash
$PYTHON -B gate_stats.py --cuda --captures /ABS/captures --stock-manifest /ABS/build/manifest.json --output /ABS/NEW_GATE
```

The five captures are pre-step; each is passed through exactly one SHA-verified
stock step outside timing. Both tails subsequently read identical post-step data.
Timing covers synchronous Python-float returns, all reductions/checks, packed
transfer and allocation; no clone/native time is included. At least five batches
alternate A/B ordering. Require >=10% median improvement on four of five shapes
and no >5% regression. Any exception creates a failure receipt and exits2.
A failed local gate stops this candidate before replay. Default stock unchanged.
