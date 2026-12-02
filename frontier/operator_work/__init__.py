"""Operator work counts: the physical counts that say how much one operator call has to do.

Each count has one definition here. The trained predictors and the roofline
timing mode read the same counts, from a batch at run time and from a profiling
row at training time.
"""
