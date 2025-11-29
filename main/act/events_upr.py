#!/usr/bin/env python
# coding: utf-8

# import

# In[ ]:


import numpy as np


# event list

# In[ ]:


def generate_event_list(lattice, p, q, omega_a, omega_d, omega_j, alpha, beta, omega_l, omega_r):

    N = len(lattice)
    events, rates, sites = [], [], []

    # left end
    if lattice[0] == 0 and alpha > 0:
        events.append("inject")
        rates.append(alpha)
        sites.append(0)

    # right end
    if lattice[-1] == 1 and beta > 0:
        events.append("extract")
        rates.append(beta)
        sites.append(N - 1)

    for i in range(N):
        # right jump
        if i < N - 1 and lattice[i] == 1 and lattice[i + 1] == 0:
            events.append("hop_r")
            rates.append(p)
            sites.append(i)

        # left jump
        if i > 0 and lattice[i] == 1 and lattice[i - 1] == 0:
            events.append("hop_l")
            rates.append(q)
            sites.append(i)

        # attach (with or without cooperation)
        if i > 0 and i < N - 1:
            if lattice[i] == 0 and lattice[i-1] == 0 and lattice[i+1] == 0:
                events.append("attach")
                rates.append(omega_a)
                sites.append(i)
            elif lattice[i] == 0 and lattice[i-1] == 1:
                events.append("attach")
                rates.append(omega_j)
                sites.append(i)
            elif lattice[i] == 0:
                events.append("attach")
                rates.append(omega_a)
                sites.append(i)

        if i == 0:
            if lattice[i] == 0:
                events.append("attach")
                rates.append(omega_a)
                sites.append(i)

        if i == N-1:
            if lattice[i] == 0 and lattice[i-1] == 1:
                events.append("attach")
                rates.append(omega_j)
                sites.append(i)
            elif lattice[i] == 0:
                events.append("attach")
                rates.append(omega_a)
                sites.append(i)

        # detach
        if lattice[i] == 1:
            events.append("detach")
            rates.append(omega_d)
            sites.append(i)

    return events, np.array(rates, dtype=float), np.array(sites, dtype=int)

