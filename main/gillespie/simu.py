#!/usr/bin/env python
# coding: utf-8

# import

# In[ ]:


import sys
sys.path.append('./act')
sys.path.append('./gillespie')
from initialization import *
from exe import *


# In[ ]:


import csv
import numpy as np
from tqdm import tqdm


# single simulation

# In[ ]:


def run_single_simulation(
    N, p, q, omega_a, omega_d, omega_j, alpha, beta, omega_l, omega_r,
    T_max, fill_fraction,
    generate_event_list_func,
    output_file="traj_output.csv",
    save_every_event=True, seed=None
):
    lattice, rng = initialize_lattice(N, fill_fraction, seed)
    t = 0.0

    # open output file
    f = open(output_file, "w", newline="")
    writer = csv.writer(f)

    # write header
    header = ["time"] + [f"site_{i}" for i in range(N)]
    writer.writerow(header)

    # write initial state
    writer.writerow([t] + lattice.tolist())

    # process bar
    pbar = tqdm(total=T_max, desc="Simulating", unit="time")

    while t < T_max:
        events, rates, sites = generate_event_list_func(
            lattice, p, q, omega_a, omega_d, omega_j, alpha, beta, omega_l, omega_r,
        )
        event, site, _, dt = choose_event(events, rates, sites, rng)
        if event is None:
            break

        t += dt
        lattice = execute_event(lattice, event, site)

        # update bar
        pbar.update(min(dt, T_max - t))

        if save_every_event:
            writer.writerow([t] + lattice.tolist())

    # end bar
    pbar.n = T_max
    pbar.refresh()
    pbar.close()

    return output_file

