#!/usr/bin/env python
# coding: utf-8

# In[1]:


from astropy.table import Table
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

table = Table.read(
    "/mnt/c/Users/Ethan/Downloads/ASTR362Final Project/166726fd-eec3-11f1-983c-bc97e148b76b-O-result.vot/166726fd-eec3-11f1-983c-bc97e148b76b-O-result.vot",
    format="votable"
)

df = table.to_pandas()

print(f"Stars loaded: {len(df):,}")


# In[2]:


df["distance_pc"] = 1000 / df["parallax"]

df["bp_rp"] = (
    df["phot_bp_mean_mag"]
    - df["phot_rp_mean_mag"]
)

df["M_G"] = (
    df["phot_g_mean_mag"]
    - 5*np.log10(df["distance_pc"])
    + 5
)

df[["distance_pc","bp_rp","M_G"]].head()


# In[3]:


print("Color Index Statistics")
print(df["bp_rp"].describe())

print("\nAbsolute Magnitude Statistics")
print(df["M_G"].describe())


# In[4]:


fig, ax = plt.subplots(figsize=(10,8))

ax.scatter(
    df["bp_rp"],
    df["M_G"],
    s=1,
    alpha=0.25,
    color="black"
)

ax.invert_yaxis()

ax.set_xlabel("BP − RP Color Index")
ax.set_ylabel(r"Absolute Magnitude ($M_G$)")
ax.set_title("Gaia DR3 Hertzsprung-Russell Diagram")

ax.grid(alpha=0.25)

plt.show()


# In[5]:


fig, ax = plt.subplots(figsize=(10,8))

hist = ax.hist2d(
    df["bp_rp"],
    df["M_G"],
    bins=250,
    cmap="plasma"
)

ax.invert_yaxis()

cbar = plt.colorbar(hist[3], ax=ax)
cbar.set_label("Number of Stars")

ax.set_xlabel("BP − RP Color Index")
ax.set_ylabel(r"Absolute Magnitude ($M_G$)")
ax.set_title("Gaia DR3 Hertzsprung-Russell Diagram")

plt.tight_layout()
plt.show()


# In[ ]:




