# Explicit proximity CPU selector v2

This bounded variant copies proximity_cpu_v1 and adds exactly one fast path:
`if ix.numel() == 0: return es` before reading/copying d, ii or jj. It returns the
original mandatory-edge object, including duplicates/order. The original final
edge construction and its empty-list exceptions remain at the caller. No other
fast path, sort, threshold, NMS, graph policy or native arithmetic is changed.
V1 source/receipts remain intact, including negative local performance evidence.
The generated compile label and source/provenance receipts name v2 explicitly.

Runtime AST qualification, hooks and parent-source provenance follow v1. This is
an additive unpromoted experiment, not a default-source/ABI change or a native
rebuild. Original maintained fork source and license notices remain unchanged.
