"""Capability adapters over the generic external-tool contract.

One module per external application, each a THIN, TYPED layer on
`factory.dcc.adapter`: it builds the plan the generic contract runs
(`plan_spec` -> `adapter.prepare`), pins what it asked for beside the
plan, and judges what came back AFTER `adapter.verify` has proven the
sealed return is the very bytes the invocation produced.

None of these modules may run a process, take the Blender writer lease,
or open or write a `.blend`. The generic contract launches; the attempt
is the only place a tool writes; the canonical importer runs elsewhere
under the capacity-one lease. A capability adapter that started
anything itself would be a second launcher outside the receipt, and the
receipt is the whole point.

A verified return is an input to the next stage, not a verdict on
anything: no adapter here can approve, promote, publish or request a
headset test, and a topology statistic is not a visual approval.
"""
