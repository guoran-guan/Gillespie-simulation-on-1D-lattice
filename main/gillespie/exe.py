#!/usr/bin/env python
# coding: utf-8
# import
# In[ ]:


import numpy as np


# event choose

# In[ ]:


def choose_event(events, rates, sites, rng):
    R = rates.sum()
    if R == 0:
        return None, None, None, np.inf

    dt = rng.exponential(1.0 / R)
    chosen_idx = np.searchsorted(np.cumsum(rates), rng.random() * R)
    return events[chosen_idx], sites[chosen_idx], chosen_idx, dt


# execution

# In[ ]:


def execute_event(lattice, event, site):
    N = len(lattice)
    if event == "inject":
        if lattice[site] == 0:
            lattice[site] = 1
    elif event == "extract":
        if lattice[site] == 1:
            lattice[site] = 0
    elif event == "hop_r":
        if site+1 < N and lattice[site] == 1 and lattice[site+1] == 0:
            lattice[site], lattice[site+1] = 0, 1
    elif event == "hop_l":
        if site-1 >= 0 and lattice[site] == 1 and lattice[site-1] == 0:
            lattice[site], lattice[site-1] = 0, 1
    elif event == "attach":
        if lattice[site] == 0:
            lattice[site] = 1
    elif event == "detach":
        if lattice[site] == 1:
            lattice[site] = 0

    return lattice

