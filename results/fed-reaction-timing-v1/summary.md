# Initial reaction and subsequent returns describe different intervals

Completed, owner Nicole, source `3dd46087a826c6f7c01ca05c4c85142353df369f`.
This is D06's descriptive timing check on the original171/149 documents of
`FED-PXTX-ALL-REL5-v2`, without fitting or forecast selection.

Metadata-only rules retain168/147 documents,164/137 release instants and163/123
dates in train/validation. Three train and two validation rows are excluded
because the reaction or preceding bar is outside the actual session. Exclusions
were fixed before inspecting reactions; none uses realized magnitude.

| Split | Initial5m mean absolute return | Subsequent20m | Subsequent30m |
|---|---:|---:|---:|
| Train | 15.344980bp | 22.119612bp | 23.752923bp |
| Validation | 11.465339bp | 16.048694bp | 20.403259bp |

Durations differ: these cumulative absolute returns are not directly comparable
rates or causal event effects. Initial median absolute returns are7.543135/6.032608bp.
Signed initial/subsequent correlations are−0.0292/+0.0685(train20m/30m) and
+0.0203/−0.0781(validation). These pooled linear descriptions do not establish
that information is already priced, that a nonlinear relation is absent, or
that text cannot forecast the subsequent target. No ordinary-time matched
reference or economic-surprise series is included.

![Absolute returns over initial5minute and subsequent20/30minute intervals; durations differ.](reaction-timing.png)

The inferred ET bar-start convention defines the reaction as
10000log(Close[market]/Close[market−5min]); market+5min is the decision.
Both exact bar timestamps must exist and lie in one XNYS session. Subsequent
20/30minute targets start at that decision Close. Shared Close observations can
create mechanical/measurement effects in correlations. This is a five-minute
response, not an instantaneous announcement surprise.

All and every event-type group are retained in [metrics](metrics.json), with
total weight1 per release instant. The code accepted no test inputs and did not
convert later OHLC beyond the previously reviewed validation-target boundary.
Validation IDs and targets match the earlier forecast cache event by event
within1e-11bp. Saved aggregate/type statistics were independently recomputed
exactly. Four clock, early-close and instant-weight tests passed. No training,
trading evaluation, causal analysis or independent final confirmation is claimed.

[Protocol](../../experiments/fed-reaction-timing-v1/README.md) and
[provenance](provenance.json) retain the frozen metadata audit, exact source/input
hashes, environment and recovered pre-statistics operator failure. Per-event
outcomes, contexts and excluded-ID metadata remain private.
