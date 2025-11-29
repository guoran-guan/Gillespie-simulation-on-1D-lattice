#!/usr/bin/env python
# coding: utf-8

# import

# In[ ]:


import numpy as np


# initialization

# In[ ]:


def initialize_lattice(N, fill_fraction, seed=None):
    rng = np.random.default_rng(seed)
    lattice = np.zeros(N, dtype=int)
    if fill_fraction > 0:
        occupied = rng.choice(N, size=int(fill_fraction*N), replace=False)
        lattice[occupied] = 1
    return lattice, rng

