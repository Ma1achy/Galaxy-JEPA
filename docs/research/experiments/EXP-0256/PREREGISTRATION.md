# EXP-0256 preregistration

Test conservative AABB pruning of consecutive eight-record blocks within existing coarse gas cell linked lists. Require at least 16 records and sample extent above 0.30 h_R before building blocks. Otherwise use exact complete traversal. Preserve original order, coordinates, force, material, mTime and physical cutoff. Prune only where an AABB lower bound exceeds the original squared radius plus 1e-12. Reference traverses all same-order eligible pairs. Added pairs relative to stock remain a distinct physical change requiring separate gates.

Require exact ordered pairs and byte-identical stepping and final state at Antennae 628 and 101, Mice 628 and Minor 628, epochs 1, 10 and 24. Check independent all-pair enumeration on reference probe steps. Take six alternating timed pairs at separate seeds. Report performance as this CPU workload only.
